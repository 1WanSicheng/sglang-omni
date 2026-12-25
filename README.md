# SGLive adaptive speculation benchmark

Eight fresh SGLang servers ran sequentially on the same GPU. The initial **ABBA** series covered the primary workload and four diagnostics. Short-request medians varied between B1 and B2, so we added a **BAAB** series for the primary workload only. We report the initial comparison, the follow-up and their pooled result separately. Each mixed client submits typed commands to SGLive on a synthetic offline Chromium page. The gateway sends router and vision requests to one local SGLang server. No microphone, ASR, WebSocket transport or desktop input is involved.

## Check the results without a GPU

Run these commands from this directory with Python 3.12. Both use only the standard library.

```bash
python replay.py --plan
python summarize.py results
```

The [41 raw records](results/) comprise 24 measured client JSONL files, eight `*.meta.json` server snapshots, eight `*.warm` files and a separate `pressure.jsonl`. The [summary](summary.json) can be regenerated with the second command above. It checks fresh service order, warm-ups, workload order, record counts and policy labels. For mixed clients it also checks that POST counts agree with consecutive server counter deltas.

| Summary key | Servers | Primary turns per policy | Named / short switches per policy |
|---|---|---:|---:|
| `primary.ABBA` | a1, b1, b2, a2 | 100 | 8 / 12 |
| `primary.BAAB` | b3, a3, a4, b4 | 100 | 8 / 12 |
| `primary.all` | All eight | 200 | 16 / 24 |

Each section contains `speculate` for A and `adaptive` for B. Counts and cumulative times sum across the listed services. Divide them by two within a series or four for all services to get a per-service mean for each policy. Percentiles pool the underlying observations for that section. See `blocks` for individual services and `speculate` or `adaptive` at the top level for the original ABBA suite, including the copy of its primary results under `isolated`. Only B2 ran the separate pressure trials.

## Repeat on one dedicated device

| Policy | SGLang Omni Git commit |
|---|---|
| A, baseline | `6323b7a64baf4e878bbd66ffd2ead5519eb563f4` |
| B, adaptive | `f4018a2fea42d0ed2872efb8fcac67477c682166` |

Set `OMNI_REPO` to a local SGLang Omni clone containing both revisions. The commands below export the required files into two fresh directories without switching branches. Neither revision includes the separate visual history change in #6091.

```bash
set -euo pipefail
export BASE_TREE="$PWD/sources/base" HEAD_TREE="$PWD/sources/head"
mkdir sources
mkdir "$BASE_TREE" "$HEAD_TREE"
git -C "$OMNI_REPO" archive 6323b7a64baf4e878bbd66ffd2ead5519eb563f4 examples/sglive | tar -xf - -C "$BASE_TREE"
git -C "$OMNI_REPO" archive f4018a2fea42d0ed2872efb8fcac67477c682166 examples/sglive | tar -xf - -C "$HEAD_TREE"
```

Use Linux, an idle NVIDIA A100 80 GB, an available local port 29643 and an SGLang environment with multimodal support and scheduler counters at `/v1/loads`. Prepare the four-shard Qwen/Qwen3-VL-8B-Instruct snapshot at revision `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`. The [server package snapshot](server-env.json) describes a source build reporting 0.0.0.dev0. The available build lacked a Git revision, so these versions cannot guarantee an exact reconstruction. The [client snapshot](client-env.json) records the benchmark environment.

Export `SERVER_PYTHON` as the absolute SGLang Python executable path, `MODEL_PATH` as the model snapshot path and `GPU` as the reserved numeric device index. Export `SGLANG_PYTHONPATH` only if the server needs a source checkout on its import path. The server and client can use separate virtual environments. Use a clean shell with default SGLive settings and no credentials or proxies. The launcher uses the active client's Playwright installation.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m playwright install chromium
python replay.py --base "$BASE_TREE/examples/sglive" --head "$HEAD_TREE/examples/sglive" --out rerun
python summarize.py rerun/results
```

One invocation of the launcher runs all eight blocks. Use a new output directory for every run. [serve.sh](serve.sh) checks device occupancy and launches the loopback server. [replay.py](replay.py) is the portable version of the original launch procedure. It starts and stops one model service per block and reuses the on-disk compilation cache. Different paths, dependency builds, fonts and machine load can affect results. Local server logs can contain file paths and should stay private.

## Order and workload

The initial block order is **A1, B1, B2, A2**. The follow-up runs **B3, A3, A4, B4**. Each of the last four servers runs the same warm-up and job 1, then shuts down. A uses default speculation on the baseline. B enables adaptive speculation on the PR. Each fresh server starts with exactly one single-session warm-up using the baseline's `tests/shared_run.py` with speculation off. This warm-up is excluded from the measured counts. The model runs BF16, TP1, priority scheduling, a 16,384-token context and a maximum of 32 running requests. Each measured client uses a new process. The gate sees a shared loopback endpoint. Step drafting is off.

| Order | Client | Workload per participating server |
|---|---|---|
| 1 | [isolated.py](isolated.py) | Ten fresh conversations. Each runs Tab, Escape, Home and End followed by one Amber or Ocean click. This is the primary comparison. |
| 2 | `tests/shared_run.py` from the selected tree | Six iterations, each with one independent session followed by four concurrent sessions. Each session has a single click. |
| 3 | [same_word.py](same_word.py) | Four fresh five-turn conversations. “Press” introduces both the keys and the click. |
| 4 | [varied_keys.py](varied_keys.py) | Eight keyboard instructions with varied wording in one conversation. |
| 5 | [variants.py](variants.py) | Six five-turn cycles in one persistent conversation, retaining previous outcomes. |

Only after B2 finishes these five workloads, [pressure.py](pressure.py) compares both settings in the PR tree. It uses the page event recorder from [real_mixed.py](real_mixed.py). Each of eight fresh trials starts 36 background generations and verifies that the server is queuing requests before sending one key or click instruction. The pressure results are excluded from the primary counters.

## Interpretation

- Each mixed turn must complete and produce exactly the expected browser key or click sequence. The shared benchmark uses its own target-button check. Failed turns remain in the quality denominator. First-action latency covers text submission through the first recorded gateway action. P50 is the median and P95 uses nearest rank. The named-button cohort uses zero-based rounds 0, 1, 6 and 7. The other six primary rounds use short requests.
- The HTTP client counts completed request-body writes. Discarded POSTs carry images on turns with a nonvisual route. Multiple requests can follow a reply without a valid action. The recorded bytes cover the JSON body including encoded images and prompts. A queue GET counts toward gateway HTTP but requires no model inference. Benchmark probes and warm-up traffic are excluded.
- Snapshots follow the warm-up and each client after a 400 ms pause. Input tokens include cached prefixes and requests later cancelled. Uncached prefill tokens and scheduler prefill busy microseconds are separate counters. Busy time includes scheduling overhead. These measurements cannot establish GPU cost or energy savings. The largest memory reading covers boot, warm-up, and each measured job before pressure. ABBA has five measured jobs per server and BAAB has one. The service may have used more memory between samples.
