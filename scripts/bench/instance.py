import argparse
import hashlib
import io
import json
import re
import subprocess
import tarfile
from pathlib import Path

from .prepare import WORK


def package(profile="base", memory=0.55):
    dates = {}
    for k, (suite, _, filename, _) in json.loads(
        (WORK / "input/jobs.json").read_bytes()
    ).items():
        if suite == "omni" or not filename.lower().endswith(".pdf"):
            with (WORK / "input" / (k + ".pdf")).open("rb") as f:
                f.seek(-512, 2)
                dates[k] = re.search(rb"D:\d{14}Z", f.read()).group().decode()
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:

        def add(name, data):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))

        with tarfile.open(WORK / "inputs.tar") as src:
            for item in src:
                if item.name.startswith("input/"):
                    break
                if item.name == "scripts/bench/retry_timeouts.py":
                    continue
                if item.name in {
                    "scripts/bench/run.py",
                    "src/adapters/pdf.py",
                    "src/adapters/vlm/runners.py",
                }:
                    add(item.name, Path(item.name).read_text(encoding="utf8").encode())
                elif item.isfile():
                    add(item.name, src.extractfile(item).read())
        add(
            "scripts/bench/retry_timeouts.py",
            Path("scripts/bench/retry_timeouts.py").read_bytes(),
        )
        add(
            "stage.py",
            Path("scripts/bench/stage.py").read_bytes().replace(b"\r\n", b"\n"),
        )
        add("dates.json", json.dumps(dates).encode())
        add("input/jobs.json", (WORK / "input/jobs.json").read_bytes())
        start = Path("scripts/bench/start.sh").read_text()
        add(
            "setup.sh",
            start.split("pids=()")[0]
            .replace("uv pip install", "uv pip install --no-cache")
            .encode(),
        )
        add("data.sh", Path("scripts/bench/datasets.sh").read_text().encode())
        add(
            "serve.sh",
            (
                f"set -eu\ngpus=1\nout=result\nexport BENCH_PROFILE={profile} VLLM_MEMORY={memory}\nexport OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True\n"
                + start[start.index("pids=()") :]
            ).encode(),
        )
        add(
            "auto.sh",
            b"""set -euo pipefail
exec 9>auto.lock
flock -n 9 || exit 1
trap 'echo $? > auto.exit' EXIT
if [[ ! -f ready ]]; then (bash setup.sh && touch ready) >setup.log 2>&1 & fi
if [[ ! -f staged ]]; then bash data.sh >data.log 2>&1 & fi
for ((i=0;i<360;i++)); do
    if [[ -f omni.ok && -f parse.ok && -f olm.ok ]]; then break; fi
    sleep 5
done
if [[ ! -f staged ]]; then uv run --no-project --python 3.12 --with pillow==13.0.0 python stage.py; fi
for ((i=0;i<360;i++)); do
    if [[ -f ready ]]; then break; fi
    sleep 5
done
test -f ready
for i in 1 2 3; do
    if bash serve.sh; then
        test -f result/summary.tar.sha256
        touch complete
        exit 0
    fi
    sleep 20
done
exit 1
""",
        )
    return buf.getvalue()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("host")
    parser.add_argument("port")
    parser.add_argument("folder")
    parser.add_argument("action", choices=["deploy", "status", "pull", "finish"])
    parser.add_argument("--local", type=Path, default=WORK.parent / "run5070")
    parser.add_argument("--profile", choices=["base", "medium", "high"], default="base")
    parser.add_argument("--memory", type=float, default=0.55)
    a = parser.parse_args()
    if not re.fullmatch(r"/workspace/bench-[a-z0-9_-]+", a.folder):
        parser.error("Invalid remote folder")
    ssh = ["ssh", "-T", "-oBatchMode=yes", "-oConnectTimeout=15", "-p", a.port, a.host]
    cd = "cd " + a.folder + " && "
    if a.action == "deploy":
        if not 0 < a.memory < 1:
            parser.error("Invalid vLLM memory fraction")
        data = package(a.profile, a.memory)
        sha = hashlib.sha256(data).hexdigest()
        print("Uploading", len(data), "bytes", flush=True)
        subprocess.run(
            [
                *ssh,
                f"mkdir -p {a.folder} && "
                + cd
                + f"cat > runner.gz && echo '{sha}  runner.gz' | sha256sum -c - && tar xzf runner.gz && (nohup bash auto.sh </dev/null >>auto.log 2>&1 & )",
            ],
            input=data,
            check=True,
        )
    elif a.action in {"pull", "finish"}:
        import sys

        if not (a.local / "verified.json").is_file():
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "scripts.bench.pull",
                    a.host,
                    a.port,
                    a.folder + "/result",
                    a.local,
                ],
                check=True,
            )
        if a.action == "finish":
            subprocess.run(
                [sys.executable, "-m", "scripts.bench.finish", a.local], check=True
            )
    else:
        subprocess.run(
            [
                *ssh,
                cd
                + "date -u; ls *.ok ready staged complete auto.exit tuned.exit 2>/dev/null; "
                "if test -f retry.log; then tail -4 retry.log; fi; "
                "if test -f guard.log; then tail -3 guard.log; fi; "
                "if test -f tuned.log; then tail -5 tuned.log; "
                "if test -f fallback.active; then tail -c 450 server60.log; else tail -c 450 server65.log; fi; "
                "else tail -5 setup.log; tail -5 auto.log; tail -c 450 server0.log; fi; "
                "ls result/batch-*.sha256 2>/dev/null | wc -l; df -h /workspace; "
                "nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv",
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
