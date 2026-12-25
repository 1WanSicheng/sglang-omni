"""Run fresh SGLang servers in ABBA then BAAB order on one dedicated GPU."""

import argparse
import json
import os
import signal
import subprocess as sp
import sys
import time
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
URL = "http://127.0.0.1:29643"
COMMON = ["--base-url", URL + "/v1", "--model", "Qwen/Qwen3-VL-8B-Instruct"]
ABBA = ("a1", "b1", "b2", "a2")
BAAB = ("b3", "a3", "a4", "b4")
BLOCKS = ABBA + BAAB
CLIENTS = (
    ("isolated", 10),
    ("shared", 6),
    ("same_word", 4),
    ("varied_keys", 1),
    ("variants", 6),
)


def jobs(block):
    code, mode = (
        ("plain", "speculate") if block.startswith("a") else ("checked", "adaptive")
    )
    clients = CLIENTS if block in ABBA else CLIENTS[:1]
    return [(code, script, mode, count) for script, count in clients]


def command(tree, script, mode, count):
    if script in {"shared", "warm"}:
        args = [sys.executable, tree / "tests/shared_run.py", *COMMON, "--modes", mode]
        if script == "warm":
            return args + ["--sessions", "1", "--rounds", "1"]
        return args + [
            "--rounds",
            str(count),
            "--timeout",
            "45",
            "--sessions",
            "1",
            "4",
            "--collect-loads",
        ]
    if script == "pressure":
        return [sys.executable, ROOT / "pressure.py"]
    return [
        sys.executable,
        ROOT / f"{script}.py",
        *COMMON,
        "--mode",
        mode,
        "--rounds",
        str(count),
        "--timeout",
        "25",
    ]


def run_client(dest, tree, script, mode, count):
    args = command(tree, script, mode, count)
    env = dict(os.environ, SGLIVE_ROOT=str(tree))
    timeout = {"warm": 90, "pressure": 150}.get(script, 180)
    with dest.open("x") as stream:
        sp.run(args, stdout=stream, check=True, env=env, timeout=timeout)
    rows = [json.loads(line) for line in dest.read_text().splitlines()]
    if script in {"shared", "warm", "pressure"}:
        expected = {"shared": count * 2, "warm": 1, "pressure": 8}[script]
        valid = len(rows)
    else:
        expected = count * (8 if script == "varied_keys" else 5)
        valid = sum(row.get("type") == "turn" for row in rows)
    if valid != expected:
        raise RuntimeError(f"{dest.name} had {valid} records, expected {expected}")


def gpu_mib():
    return int(
        sp.check_output(
            [
                "nvidia-smi",
                "-i",
                os.environ["GPU"],
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ]
        ).strip()
    )


def read(path):
    with urlopen(URL + path, timeout=3) as response:
        return response.read()


def snapshot():
    time.sleep(0.4)
    stats = json.loads(read("/v1/loads"))
    return dict(t=time.time(), gpu_mib=gpu_mib(), loads=stats)


def stop(server):
    if server.poll() is None:
        server.terminate()
        try:
            server.wait(25)
        except sp.TimeoutExpired:
            os.killpg(server.pid, signal.SIGTERM)
            server.wait(20)
    for _ in range(30):
        if gpu_mib() <= 16:
            return
        time.sleep(1)
    raise RuntimeError("GPU still in use after shutdown")


def block(name, trees, dest):
    print("Starting", name, flush=True)
    start = time.time()
    with (dest.parent / f"{name}.log").open("x") as log:
        server = sp.Popen(
            ["bash", ROOT / "serve.sh"],
            cwd=dest.parent,
            stdout=log,
            stderr=sp.STDOUT,
            start_new_session=True,
        )
    try:
        while time.time() - start < 240:
            if server.poll() is not None:
                raise RuntimeError(f"Server exited, see {name}.log")
            try:
                read("/health")
                break
            except OSError:
                time.sleep(1)
        else:
            raise TimeoutError("SGLang startup")
        data = dict(
            startup_seconds=round(time.time() - start, 3),
            boot=snapshot(),
            order=jobs(name),
        )
        if data["boot"]["loads"]["process_start_time"] < start - 2:
            raise RuntimeError("Stale service on the benchmark port")
        run_client(dest / f"{name}.warm", trees["plain"], "warm", "off", 1)
        data["warm"] = snapshot()
        for code, script, mode, count in data["order"]:
            prefix = f"{name}-{code}-{mode}-{script}"
            print(prefix, flush=True)
            run_client(dest / f"{prefix}.jsonl", trees[code], script, mode, count)
            data[prefix] = snapshot()
            (dest / f"{name}.meta.json").write_text(json.dumps(data, indent=2))
        if name == "b2":
            run_client(
                dest / "pressure.jsonl", trees["checked"], "pressure", "adaptive", 1
            )
    finally:
        stop(server)
    print("Released", name, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--plan",
        action="store_true",
        help="Print the job order without launching any process",
    )
    parser.add_argument("--base", type=Path, help="Baseline examples/sglive directory")
    parser.add_argument("--head", type=Path, help="PR examples/sglive directory")
    parser.add_argument(
        "--out", type=Path, default=Path("rerun"), help="New working directory"
    )
    args = parser.parse_args()
    if args.plan:
        for name in BLOCKS:
            print(name, "warm off 1", *jobs(name), "pressure" if name == "b2" else "")
        return
    if not args.base or not args.head or args.base.resolve() == args.head.resolve():
        parser.error("Specify separate --base and --head directories")
    trees = {"plain": args.base.resolve(), "checked": args.head.resolve()}
    for tree in trees.values():
        if (
            not (tree / "tests/shared_run.py").is_file()
            or not (tree / "gateway").is_dir()
        ):
            parser.error(f"Missing SGLive code in {tree}")
    for key in ("GPU", "MODEL_PATH", "SERVER_PYTHON"):
        if not os.environ.get(key):
            parser.error(f"Missing environment variable {key}")
    for key in ("MODEL_PATH", "SERVER_PYTHON"):
        os.environ[key] = (
            str(Path(os.environ[key]).resolve(strict=True))
            if key == "MODEL_PATH"
            else os.path.abspath(os.environ[key])
        )
    out = args.out.resolve()
    out.mkdir()
    for child in ("tmp", "cache", "results"):
        (out / child).mkdir()
    os.environ.update(
        TMPDIR=str(out / "tmp"), PYTHONUNBUFFERED="1", NO_PROXY="127.0.0.1,localhost"
    )
    for name in BLOCKS:
        block(name, trees, out / "results")


if __name__ == "__main__":
    main()
