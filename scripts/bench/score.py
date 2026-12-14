import argparse
import json
import os
import shutil
import subprocess
import uuid
from pathlib import Path

from .prepare import BASE, OLM, PARSEBENCH_SUBSETS, PB


def score_olm(pred, dest):
    data = dest / "bench_data"
    data.mkdir(parents=True)
    shutil.copytree(OLM / "pdfs", data / "pdfs", copy_function=os.link)
    shutil.copytree(pred, data / "documind")
    for file in OLM.glob("*.jsonl"):
        with (data / file.name).open("w", encoding="utf8") as out:
            for line in file.read_text(encoding="utf8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    row["pdf"] = str(Path(row["pdf"]))
                    print(json.dumps(row), file=out)
    return [
        BASE / ".venv-olm/Scripts/python.exe",
        "-X",
        "utf8",
        "-m",
        "olmocr.bench.benchmark",
        "--dir",
        data,
        "--candidate",
        "documind",
    ]


def score_parse(pred, dest):
    target = dest / "results"
    shutil.copytree(pred, target)
    for group in PARSEBENCH_SUBSETS:
        (target / group / "_metadata.json").write_text(
            json.dumps({"test_cases_dir": str(PB / group)})
        )
    groups = ",".join(f"{g}={g}::{PB / g}" for g in PARSEBENCH_SUBSETS)
    return [
        BASE / ".venv-parsebench/Scripts/parse-bench.exe",
        "evaluation",
        "run",
        "--output_dir",
        target,
        "--next=" + groups,
        "--next_only",
    ]


def score_omni(pred, dest):
    token = "dm" + uuid.uuid4().hex[:12]
    container = "documind-cjk"
    subprocess.run(["docker", "cp", pred, f"{container}:/{token}"], check=True)
    command = f"""set -eu
sed 's|/cli2b31$|/{token}|' cli2b31.yaml >{token}.yaml
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MAGICK_THREAD_LIMIT=1 CDM_SAVE_VIS=0
/venv/bin/python pdf_validation.py --config {token}.yaml
mkdir /export{token}
cp result/{token}_quick_match*.json /export{token}/"""
    with (dest / "score.log").open("wb") as log:
        subprocess.run(
            ["docker", "exec", "-w", "/bench", container, "bash", "-c", command],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    subprocess.run(
        ["docker", "cp", f"{container}:/export{token}", dest / "results"], check=True
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("kind", choices=["omni", "olm", "parse"])
    args = p.parse_args()
    root = args.root.absolute()
    if not (root / "verified.json").is_file():
        p.error("Incomplete transfer")
    if (root / "replay.json").exists() and args.kind not in json.loads(
        (root / "replay.json").read_bytes()
    )["benchmarks"]:
        p.error("Benchmark not included in this replay")
    pred = root / "pred" / args.kind
    dest = root / "scores" / args.kind
    dest.mkdir(parents=True, exist_ok=False)
    if args.kind == "omni":
        score_omni(pred, dest)
    else:
        if args.kind == "parse":
            if os.name == "nt":
                pred = Path("\\\\?\\" + str(pred))
                dest = Path("\\\\?\\" + str(dest))
            command = score_parse(pred, dest)
        else:
            command = score_olm(pred, dest)
        with (dest / "score.log").open("wb") as log:
            subprocess.run(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
                env={**os.environ, "PYTHONUTF8": "1"},
            )
