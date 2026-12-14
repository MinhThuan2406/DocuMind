import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

from .prepare import BASE, PB, WORK, digest

MODEL = "anthropic/claude-haiku-5.5"


def run(*args):
    subprocess.run([sys.executable, "-X", "utf8", *args], check=True)


def charts(root):
    folder = root / "haiku"
    folder.mkdir(exist_ok=True)
    templates = folder / "charts.tar.gz"
    charts_dir = root / "pred/parse/charts"
    paths = sorted(charts_dir.rglob("*.result.json"))
    if len(paths) != 568:
        raise ValueError("Expected 568 chart documents")
    signature = {p.name: digest(p) for p in paths}
    marker = folder / "sources.json"
    if marker.exists() and json.loads(marker.read_bytes()) != signature:
        raise ValueError("Chart predictions changed")
    marker.write_text(json.dumps(signature))
    with tarfile.open(templates, "w:gz") as tar:
        for file in paths:
            tar.add(
                file,
                arcname="documind/charts/" + file.relative_to(charts_dir).as_posix(),
            )
    program = BASE / "scripts/documind_lunapro_charts_batch.py"
    opts = [
        "--model",
        MODEL,
        "--dataset-dir",
        PB,
        "--template-tar",
        templates,
        "--work-dir",
        folder,
        "--out-dir",
        folder / "enriched",
        "--pipeline-name",
        "documind_haiku_enrich",
        "--inline-images",
        "--batch-size",
        "32",
        "--env-file",
        Path(".env").absolute(),
    ]
    if not (folder / "crop_manifest.json").exists():
        run(program, "prepare", *opts)
    if not (folder / "enriched/timing_documind_haiku_enrich.json").exists():
        run(program, "run-batch", *opts)
    results = folder / "enriched/charts"
    for file in paths:
        rel = file.relative_to(charts_dir)
        saved = results / rel
        obj = json.loads(saved.read_bytes())
        if (
            obj["output"]["example_id"]
            != json.loads(file.read_bytes())["output"]["example_id"]
        ):
            raise ValueError(rel)
    dst = folder / "pred/parse"
    dst.mkdir(parents=True, exist_ok=True)
    for group in charts_dir.parent.iterdir():
        if group.is_dir():
            shutil.copytree(
                results if group.name == "charts" else group,
                dst / group.name,
                dirs_exist_ok=True,
            )
    (folder / "verified.json").write_text(
        json.dumps({"model": MODEL, "charts": len(paths)})
    )
    return folder


def finish(root):
    if not (root / "verified.json").is_file():
        raise ValueError("Incomplete download")
    jobs = json.loads((root / "jobs.json").read_bytes())
    if len(jobs) != 7371:
        raise ValueError("Unexpected document count")
    for key in jobs:
        src = root / "saved" / key
        meta = json.loads((src / "meta.json").read_bytes())
        if meta["source"] != jobs[key] or any(
            digest(src / name) != h for name, h in meta["hashes"].items()
        ):
            raise ValueError(key)
    short = Path(str(root).removeprefix("\\\\?\\"))
    for mode in ("ir", "raw"):
        dest = root / f"check-{mode}"
        if not (dest / "verified.json").exists():
            run("-m", "scripts.bench.replay", short, short / dest.name, "--mode", mode)
    for kind in ("omni", "olm", "parse"):
        target = charts(root) if kind == "parse" else root
        marker = target / f"{kind}.done"
        if not marker.exists():
            run(
                "-m",
                "scripts.bench.score",
                short / "haiku" if kind == "parse" else short,
                kind,
            )
            marker.touch()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path, nargs="?", default=WORK.parent / "run5070")
    args = p.parse_args()
    root = args.root.absolute()
    if os.name == "nt":
        root = Path("\\\\?\\" + str(root))
    finish(root)
