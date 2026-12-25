"""Measure repeated and new instruction openings in a persistent browser session."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
from pathlib import Path
import sys
import time
from urllib.parse import urlsplit

sys.dont_write_bytecode = True
ROOT = Path(os.environ.get("SGLIVE_ROOT", Path.cwd())).resolve()
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

import httpx
from playwright.async_api import async_playwright
from gateway import config

# Manually assigned normalized leads keep groups independent of the policy under test.
SEQUENCE = (
    ("Tab", "Press the Tab key now.", "press"),
    ("Escape", "Hit the Escape key now.", "hit"),
    ("Home", "Please press the Home key now.", "press"),
    ("End", "Tap the End key now.", "tap"),
    ("Tab", "Please press the Tab key now.", "press"),
    ("Escape", "Hit the Escape key now.", "hit"),
    ("Home", "Please hit the Home key now.", "hit"),
    ("End", "Tap the End key now.", "tap"),
)


def opening_group(index):
    # Session history persists across rounds. Group by expected input history,
    # so a model error cannot change the comparison cohort across versions.
    if index < 2:
        return "warmup"
    lead = SEQUENCE[index % len(SEQUENCE)][2]
    previous = (SEQUENCE[i % len(SEQUENCE)][2] for i in range(index - 2, index))
    return "repeat" if lead in previous else "novel"


PAGE_KEYS = """
<script>
window.keys = [];
window.allClicks = [];
document.addEventListener('click', e => window.allClicks.push(e.target.closest('button')?.textContent || '[outside]'), true);
document.addEventListener('keydown', e => window.keys.push(e.key));
</script>
"""


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--mode", choices=("off", "speculate", "adaptive"), required=True
    )
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=60)
    args = parser.parse_args()
    endpoint = args.base_url.rstrip("/")
    u = urlsplit(endpoint)
    if (
        u.scheme not in {"http", "https"}
        or u.hostname not in {"127.0.0.1", "localhost", "::1"}
        or u.username is not None
        or u.password is not None
        or u.query
        or u.fragment
        or args.model.startswith("claude-")
    ):
        parser.error(
            "expected a loopback OpenAI-compatible endpoint, e.g. http://127.0.0.1:30000/v1"
        )
    if args.rounds < 1 or not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("rounds and timeout must be positive")
    config.settings = config.Settings(
        executor_base_url=endpoint,
        vision_base_url=endpoint,
        executor_model=args.model,
        vision_model=args.model,
        max_steps=3,
        speculate=args.mode != "off",
        **({"adaptive_speculation": args.mode == "adaptive"} if "adaptive_speculation" in config.Settings.model_fields else {}),
        draft_steps=False,
    )
    import shared_run
    from gateway.session import routing
    from gateway.executor.tabs import Tabs

    if shared_run.server.DESKTOP or shared_run.speech.LISTEN_AHEAD:
        parser.error("requires browser mode without LISTEN_AHEAD")
    if routing.EXECUTOR_URL != endpoint or routing.VISION_URL != endpoint:
        parser.error("model endpoint mismatch")

    assert getattr(routing, "ADAPTIVE_SPECULATION", False) == (args.mode == "adaptive")
    assert routing.SPECULATE == (args.mode != "off")

    class Recorder(shared_run.Session):
        def __init__(self):
            super().__init__()
            self.http.event_hooks["response"].append(self.record_response)

        async def record_response(self, response):
            request = response.request
            if not response.is_success:
                self.row.setdefault("http_errors",[]).append(response.status_code)
            elif request.url.path.endswith("/loads"):
                await response.aread()
                self.row["queue_waiting"]=[r.get("num_waiting_reqs") for r in response.json()["loads"]]
                self.row["queue_done_ms"]=round(1000*(time.perf_counter()-self.submitted),2)
            elif request.url.path.endswith("/chat/completions") and b"data:image/" not in request.content:
                await response.aread()
                reply=response.json()["choices"][0]
                message=reply["message"]
                self.row["router_finish"]=reply.get("finish_reason")
                self.row["router_tools"]=[c["function"] for c in message.get("tool_calls") or []]
                self.row["router_content"]=(message.get("content") or "")[:400]
                self.row["router_input"]=json.loads(request.content)["messages"][-1]["content"]

        async def count_request(self, request: httpx.Request) -> None:
            if (
                request.url == httpx.URL(endpoint + "/loads")
                and request.method == "GET"
            ):
                kind = "load"
            elif (
                request.url == httpx.URL(endpoint + "/chat/completions")
                and request.method == "POST"
            ):
                kind = "vision" if b"data:image/" in request.content else "router"
            else:
                raise ValueError("unexpected model request")
            row = self.row
            row[kind + "_attempts"] += 1

            # HTTPX fires request hooks before sending. Count only complete body writes as sent.
            async def trace(name, info):
                if name.endswith(".send_request_body.complete"):
                    row[kind + "_http"] += 1
                    row[kind + "_body_bytes"] = row.get(kind + "_body_bytes",0)+len(request.content)
                    if kind == "vision":
                        row.setdefault("vision_reask",[]).append(b"Your last reply had no valid command line" in request.content)
                        now = round(1000 * (time.perf_counter() - self.submitted), 2)
                        row["vision_sent_ms"].append(now)
                        if not self.samples["route_ms"]:
                            row["early_vision_http"] += 1

            request.extensions["trace"] = trace

        async def broadcast(self, event):
            if event["type"] == "error":
                self.row["error"] = str(event.get("message", "error"))[:240]
            if event["type"] == "done":
                self.row["final_message"] = str(event.get("answer", ""))[:160]
            if event["type"] == "action":
                self.row["actions"].append(event.get("status"))
            await super().broadcast(event)

        async def turn(self, page, rnd, index):
            target, text, lead = SEQUENCE[index]
            assert routing.instant(text) is None, text
            await page.evaluate(
                """() => {
                window.keys = []; window.picks = []; window.allClicks = [];
                document.querySelector('#status').textContent = 'No selection';
                document.activeElement?.blur();
            }"""
            )
            self.samples["route_ms"].clear()
            self.samples["speech_end_to_first_action_ms"].clear()
            self.terminal = "missing"
            self.route = None
            self.row = row = {
                "mode": args.mode,
                "round": rnd,
                "turn": index,
                "text": text,
                "expected_route": "press_key",
                "group": "key",
                "opening": lead,
                "opening_group": opening_group(rnd * len(SEQUENCE) + index),
                "target": target,
                "router_http": 0,
                "vision_http": 0,
                "load_http": 0,
                "router_attempts": 0,
                "vision_attempts": 0,
                "load_attempts": 0,
                "vision_sent_ms": [],
                "early_vision_http": 0,
                "actions": [],
                "error": None,
                "started": time.time(),
            }
            self.submitted = time.perf_counter()
            self.start_text(text, self.submitted)
            pending = self.pending
            try:
                await asyncio.wait_for(pending, args.timeout)
            except TimeoutError:
                self.terminal = "timeout"
                row["error"] = "turn timed out"
            except asyncio.CancelledError:
                if asyncio.current_task().cancelling():
                    raise
                self.terminal = "cancelled"
            except Exception as exc:
                self.terminal = "error"
                row["error"] = str(exc)[:240]
            row["total_ms"] = round(1000 * (time.perf_counter() - self.submitted), 2)
            for dest, src in (
                ("first_ms", "speech_end_to_first_action_ms"),
                ("route_ms", "route_ms"),
            ):
                samples = self.samples[src]
                row[dest] = round(samples[0], 2) if samples else None
            row["status"] = self.terminal
            row["route"] = self.route or (
                "ignore" if self.terminal == "ignored" else None
            )
            row["route_correct"] = row["route"] == row["expected_route"]
            row["discarded_vision_http"] = (
                row["vision_http"] if row["route"] not in (None, "look") else 0
            )
            row["unrouted_vision_http"] = (
                row["vision_http"] if row["route"] is None else 0
            )
            keys, clicks = await page.evaluate("() => [window.keys, window.allClicks]")
            row["keys"], row["clicks"] = keys, clicks
            row["page_correct"] = keys == [target] and clicks == []
            row["correct"] = row["page_correct"] and self.terminal == "completed"
            return row

    rows = []
    async with async_playwright() as pw:
        browser = await pw.chromium.launch()
        context = await browser.new_context(viewport=shared_run.VIEWPORT, offline=True)
        page = await context.new_page()
        await page.set_content(shared_run.PAGE + PAGE_KEYS)
        session = Recorder()
        session.tabs = Tabs([page])
        try:
            for rnd in range(args.rounds):
                for index in range(len(SEQUENCE)):
                    row = await session.turn(page, rnd, index)
                    rows.append(row)
                    print(json.dumps({"type": "turn", **row}), flush=True)
        finally:
            await session.http.aclose()
            await browser.close()

    def metrics(group):
        return {
            "n": len(group),
            **{
                k: sum(row[k] for row in group)
                for k in (
                    "correct",
                    "route_correct",
                    "router_http",
                    "vision_http",
                    "load_http",
                    "early_vision_http",
                    "discarded_vision_http",
                    "unrouted_vision_http",
                )
            },
            **{
                k: shared_run.latency([row[k] for row in group])
                for k in ("route_ms", "first_ms", "total_ms")
            },
            "errors": sum(bool(row["error"]) for row in group),
        }

    print(
        json.dumps(
            {
                "type": "summary",
                "mode": args.mode,
                "model": args.model,
                "rounds": args.rounds,
                "summary": metrics(rows),
                "groups": {"key": metrics(rows)},
                "openings": {
                    g: metrics([row for row in rows if row["opening_group"] == g])
                    for g in ("warmup", "repeat", "novel")
                },
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    asyncio.run(main())
