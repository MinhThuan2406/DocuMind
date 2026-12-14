import argparse
import json
import os
import re
from pathlib import Path

from .prepare import digest
from .run import execute, publish


def read(path):
    return json.loads(path.read_bytes())


def warnings(folder):
    return read(folder / "ir.json")["metadata"]["warnings"]


def timeout_pages(folder):
    pages = {
        int(w["unit"].split(":")[1])
        for w in warnings(folder)
        if w["code"] == "vlm_timeout"
    }
    with (folder / "raw.jsonl").open("rb") as stream:
        for line in stream:
            if b"Timeout" in line:
                event = json.loads(line)
                if "Timeout" in event.get("error", ""):
                    pages.add(event["page"])
    return sorted(pages)


def markdown(folder, kind):
    pred = read(folder / "prediction.json")
    if kind == "parse":
        data = json.loads(next(iter(pred.values())))["output"]
        return {p["page_index"] + 1: p["markdown"] for p in data["pages"]}
    if kind == "olm":
        return {
            int(re.search(r"_pg(\d+)_repeat1.md$", name)[1]): text
            for name, text in pred.items()
        }
    return {1: next(iter(pred.values()))}


def valid(original, candidate, job, pages):
    meta = read(candidate / "meta.json")
    if meta["source"] != job or meta["pages"] != read(original / "meta.json")["pages"]:
        return False
    if any(digest(candidate / name) != sha for name, sha in meta["hashes"].items()):
        return False
    if any(
        w["code"] in {"vlm_timeout", "vlm_error", "unreadable_page"}
        for w in warnings(candidate)
    ):
        return False
    if any(
        "error" in json.loads(line)
        for line in (candidate / "raw.jsonl").read_bytes().splitlines()
    ):
        return False
    if (
        read(original / "prediction.json").keys()
        != read(candidate / "prediction.json").keys()
    ):
        return False
    before, after = (markdown(d, job[0]) for d in (original, candidate))
    return (
        before.keys() == after.keys()
        and all(after.get(p, "").strip() for p in pages)
        and all(after[p] == text for p, text in before.items() if p not in pages)
    )


def repair(root, run=execute):
    out = root / "result"
    source = root / "input"
    manifest = source / "jobs.json"
    jobs = read(manifest)
    signature, batch, urls, *_ = read(out / "config.json")
    if signature != digest(manifest) or not (out / "summary.tar.sha256").is_file():
        raise ValueError("Missing summary or input mismatch")
    for i in range(0, len(jobs), batch):
        if not (out / f"batch-{i // batch:05}.tar.sha256").is_file():
            raise ValueError("Incomplete batches")
    docs = out / "documents"
    targets = {k: pages for k in jobs if (pages := timeout_pages(docs / k))}
    print("Timeouts", targets, flush=True)
    work = root / "retry"
    work.mkdir(exist_ok=True)
    accepted = {}
    for attempt in (1, 2):
        pending = {k: jobs[k] for k in targets if k not in accepted}
        if not pending:
            break
        folder = work / str(attempt) / "input"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "jobs.json").write_text(json.dumps(pending))
        for key in pending:
            path = folder / (key + ".pdf")
            if not path.exists():
                os.link(source / path.name, path)
        trial = folder.parent / "output"
        try:
            run(folder, trial, urls, batch=1, profile="retry")
        except RuntimeError as exc:
            print("Retry worker failed", attempt, exc, flush=True)
        for i, key in enumerate(pending):
            candidate = trial / "documents" / key
            if (trial / f"batch-{i:05}.tar.sha256").exists() and valid(
                docs / key, candidate, jobs[key], targets[key]
            ):
                accepted[key] = candidate
    report = {
        "targets": targets,
        "accepted": sorted(accepted),
        "unresolved": sorted(targets.keys() - accepted.keys()),
    }
    path = work / "retry.json"
    path.write_text(json.dumps(report, indent=2))
    publish(out, "repairs", [path, *accepted.values()])
    (out / "retry.pending").unlink(missing_ok=True)
    print(report, flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    repair(args.root.resolve())
