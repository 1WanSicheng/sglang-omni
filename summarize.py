"""Audit the initial ABBA and follow-up BAAB records and print pooled metrics, using only the standard library."""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from replay import ABBA, BAAB, BLOCKS, CLIENTS, jobs

COUNTERS = (
    "total_received_reqs",
    "total_received_tokens",
    "total_prefill_uncached_tokens",
    "total_prefill_busy_us",
)


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def timing(rows):
    first = sorted(r["first_ms"] for r in rows if r["first_ms"] is not None)
    total = [r["total_ms"] for r in rows if r["total_ms"] is not None]
    return {
        "correct": sum(r["correct"] for r in rows),
        "steps": len(rows),
        "first_samples": len(first),
        "first_p50_ms": round(median(first), 4) if first else None,
        "first_p95_ms": first[math.ceil(0.95 * len(first)) - 1] if first else None,
        "total_p50_ms": round(median(total), 4) if total else None,
    }


def costs(rows):
    discard = [r for r in rows if r["route"] not in (None, "look") and r["vision_http"]]
    posts = sum(r["vision_http"] + r["router_http"] for r in rows)
    gets = sum(r["load_http"] for r in rows)
    return {
        **timing(rows),
        "discard_turns": len(discard),
        "discard_posts": sum(r["vision_http"] for r in discard),
        "discard_reasks": sum(sum(r["vision_reask"]) for r in discard),
        "discard_bytes": sum(r["vision_body_bytes"] for r in discard),
        "vision_posts": sum(r["vision_http"] for r in rows),
        "model_posts": posts,
        "probe_gets": gets,
        "gateway_http": posts + gets,
        "sum_turn_s": round(sum(r["total_ms"] for r in rows) / 1000, 5),
        "route_correct": sum(r["route_correct"] for r in rows),
        "errors": sum(bool(r["error"]) for r in rows),
    }


def primary(rows, counts):
    clicks = [r for r in rows if r["group"] == "first_look"]
    keys = [r for r in rows if r["group"] == "key"]
    require(
        len(keys) == 4 * len(clicks) and len(rows) == 5 * len(clicks), "primary cohorts"
    )
    return {
        **costs(rows),
        **counts,
        "keys": timing(keys),
        "button_after_keys": timing(clicks),
        "named": timing([r for r in clicks if r["round"] in (0, 1, 6, 7)]),
        "short": timing([r for r in clicks if r["round"] in (2, 3, 4, 5, 8, 9)]),
    }


def summarize(root):
    data = defaultdict(list)
    counts = defaultdict(Counter)
    blocks = {}
    main_rows = {}
    main_counts = {}
    previous_start = 0
    for name in BLOCKS:
        metadata = json.loads((root / f"{name}.meta.json").read_text())
        policy = "speculate" if name.startswith("a") else "adaptive"
        boot, warm = metadata["boot"], metadata["warm"]
        expected_order = [(job[1], job[2], job[3]) for job in jobs(name)]
        require(
            [(s, m, n) for _, s, m, n in metadata["order"]] == expected_order,
            name + " client order",
        )
        warmup = lines(root / f"{name}.warm")
        require(
            len(warmup) == 1
            and warmup[0]["mode"] == "off"
            and warmup[0]["summary"]["sessions"] == 1,
            name + " warm-up",
        )
        start = boot["loads"]["process_start_time"]
        require(start > previous_start, name + " fresh server order")
        previous_start = start
        require(len(boot["loads"]["loads"]) == 1, name + " expected one rank")
        require(
            warm["loads"]["process_start_time"] == boot["loads"]["process_start_time"],
            name + " startup",
        )
        prev = warm["loads"]["loads"][0]
        samples = [boot["gpu_mib"], warm["gpu_mib"]]
        blocks[name] = {
            "startup_s": metadata["startup_seconds"],
            "ready_mib": samples[0],
        }
        for code, script, mode, repeats in metadata["order"]:
            prefix = f"{name}-{code}-{mode}-{script}"
            require(mode == policy, prefix + " policy")
            snapshot = metadata[prefix]
            require(
                snapshot["loads"]["process_start_time"]
                == boot["loads"]["process_start_time"],
                prefix + " restart",
            )
            samples.append(snapshot["gpu_mib"])
            now = snapshot["loads"]["loads"][0]
            require(
                now["num_running_reqs"] == now["num_waiting_reqs"] == 0,
                prefix + " incomplete server work",
            )
            delta = {k: now[k] - prev[k] for k in COUNTERS}
            require(min(delta.values()) >= 0, prefix + " negative counter delta")
            prev = now
            records = lines(root / (prefix + ".jsonl"))
            if script == "shared":
                expected = [(i, n) for i in range(repeats) for n in (1, 4)]
                require(
                    [(w["iteration"], len(w["rows"])) for w in records] == expected,
                    prefix + " shared waves",
                )
                require(all(w["mode"] == mode for w in records), prefix + " wave mode")
            else:
                records = [r for r in records if r.get("type") == "turn"]
                require(
                    len(records) == repeats * (8 if script == "varied_keys" else 5),
                    prefix + " turn count",
                )
                require(all(r["mode"] == mode for r in records), prefix + " turn mode")
                require(
                    all(
                        len(r.get("vision_reask", [])) == r["vision_http"]
                        for r in records
                    ),
                    prefix + " reasks",
                )
                metrics = costs(records)
                require(
                    metrics["model_posts"] == delta["total_received_reqs"],
                    prefix + " POST discrepancy",
                )
                if script == "isolated":
                    require(
                        [(r["round"], r["turn"]) for r in records]
                        == [(i, j) for i in range(10) for j in range(5)],
                        prefix + " primary sequence",
                    )
                    main_rows[name] = records
                    main_counts[name] = delta
                    blocks[name]["primary"] = primary(records, delta)
            if name in ABBA and script != "isolated":
                data[mode, script].extend(records)
                counts[mode, script].update(delta)
        blocks[name]["largest_sample_mib"] = max(samples)

    pressure = lines(root / "pressure.jsonl")
    require(len(pressure) == 8, "pressure trial count")
    report = {"blocks": blocks, "primary": {}}
    for cohort, names in (("ABBA", ABBA), ("BAAB", BAAB), ("all", BLOCKS)):
        report["primary"][cohort] = {}
        for letter, mode in (("a", "speculate"), ("b", "adaptive")):
            members = [name for name in names if name.startswith(letter)]
            rows = [r for name in members for r in main_rows[name]]
            totals = Counter()
            for name in members:
                totals.update(main_counts[name])
            report["primary"][cohort][mode] = {
                "services": members,
                **primary(rows, totals),
            }
    for mode in ("speculate", "adaptive"):
        result = report[mode] = {"isolated": report["primary"]["ABBA"][mode]}
        for script, _ in CLIENTS[1:]:
            rows = data[mode, script]
            if script == "shared":
                for label, size, start in (
                    ("one", 1, 0),
                    ("four", 4, 0),
                    ("four_waves_3_to_6", 4, 2),
                ):
                    result[label] = timing(
                        [
                            r
                            for w in rows
                            if len(w["rows"]) == size and w["iteration"] >= start
                            for r in w["rows"]
                        ]
                    )
                continue
            result[script] = {**costs(rows), **counts[mode, script]}
            if script == "same_word":
                clicks = [r for r in rows if r["group"] == "first_look"]
                result[script]["button_after_keys"] = timing(clicks)
        trials = [p for p in pressure if p["mode"] == mode]
        require(len(trials) == 4, "pressure mode count")
        result["pressure"] = {
            **timing(trials),
            "early_turns": sum(
                any(e["model"] == "vision" and e["early"] for e in p["events"])
                for p in trials
            ),
            "running": [p["running"] for p in trials],
            "waiting": [p["waiting"] for p in trials],
        }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=Path("results"))
    print(json.dumps(summarize(parser.parse_args().directory), indent=2))
