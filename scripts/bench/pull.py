import argparse
import json
import os
import re
import shlex
import subprocess
import tarfile
import time
from pathlib import Path

from .prepare import WORK, digest


def receive(path, sha, size, stream):
    if path.exists() and digest(path) == sha:
        return
    part = path.with_suffix(".part")
    offset = part.stat().st_size if part.exists() else 0
    if offset < size:
        with part.open("ab") as f:
            stream(offset, f)
    if part.stat().st_size < size:
        raise OSError("Interrupted transfer")
    if part.stat().st_size != size or digest(part) != sha:
        part.unlink()
        raise OSError("Checksum mismatch, restarting batch")
    part.replace(path)


def unpack(archive, root, jobs):
    with tarfile.open(archive) as tar:
        members = tar.getmembers()
        for item in members:
            if item.isdir():
                continue
            if (
                archive.name == "repairs.tar.gz"
                and item.name == "retry.json"
                and item.isfile()
            ):
                tar.extract(item, root, filter="data")
                continue
            if not item.isfile() or not re.fullmatch(
                r"[0-9]{5}/(meta.json|prediction.json|ir.json|layout.jsonl|raw.jsonl|blocks.jsonl)|config.json|gpu-[0-9]+\.(csv|json)",
                item.name,
            ):
                raise ValueError(item.name)
            tar.extract(item, root / "saved", filter="data")
    if archive.name == "summary.tar.gz":
        if json.loads((root / "saved/config.json").read_bytes())[0] != digest(
            root / "jobs.json"
        ):
            raise ValueError("Input manifest mismatch")
        return []
    keys = []
    for key in sorted(
        {m.name.split("/")[0] for m in members if m.isfile() and m.name != "retry.json"}
    ):
        src = root / "saved" / key
        for filename in (
            "layout.jsonl",
            "raw.jsonl",
            "blocks.jsonl",
            "ir.json",
            "meta.json",
            "prediction.json",
        ):
            if not (src / filename).is_file():
                raise ValueError(filename)
        if json.loads((src / "meta.json").read_bytes())["source"] != jobs[key]:
            raise ValueError(key)
        kind, name, *_ = jobs[key]
        predictions = json.loads((src / "prediction.json").read_bytes())
        if not predictions:
            raise ValueError(key)
        for rel, text in predictions.items():
            if kind == "olm":
                ok = re.fullmatch(re.escape(name[:-4]) + r"_pg[1-9]\d*_repeat1.md", rel)
            else:
                ok = rel == (
                    name + ".result.json"
                    if kind == "parse"
                    else Path(name).stem + ".md"
                )
            if not ok:
                raise ValueError(rel)
            dest = root / "pred" / kind / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(text.encode())
        keys.append(key)
    return keys


def apply_repairs(root, jobs):
    from .retry_timeouts import timeout_pages, valid

    archive = root / "repairs.tar.gz"
    stage = root / "repairs"
    repaired = unpack(archive, stage, jobs)
    report = json.loads((stage / "retry.json").read_bytes())
    if repaired != report["accepted"] or sorted(
        repaired + report["unresolved"]
    ) != sorted(report["targets"]):
        raise ValueError("Invalid retry report")
    for key in repaired:
        original = root / "saved" / key
        pages = timeout_pages(original)
        if (
            not pages
            or pages != report["targets"][key]
            or not valid(original, stage / "saved" / key, jobs[key], pages)
        ):
            raise ValueError(f"Invalid repair {key}")
    unpack(archive, root, jobs)
    if report["unresolved"]:
        print("Unresolved timeouts", report["unresolved"], flush=True)


def sync(host, port, remote, root, manifest, backup=None):
    root.mkdir(parents=True, exist_ok=True)
    local = root / "jobs.json"
    if local.exists() and digest(local) != digest(manifest):
        raise ValueError("Run directory belongs to a different dataset")
    local.write_bytes(manifest.read_bytes())
    jobs = json.loads(local.read_bytes())
    done = {}
    failures = 0
    while True:
        address, number = backup if backup and failures % 2 else (host, port)
        cmd = [
            "ssh",
            "-T",
            "-oBatchMode=yes",
            "-oConnectTimeout=10",
            "-oServerAliveInterval=5",
            "-oServerAliveCountMax=2",
            "-p",
            str(number),
            address,
        ]
        cd = "cd " + shlex.quote(remote) + " && "
        try:
            listing = subprocess.check_output(
                [
                    *cmd,
                    cd
                    + '{ if test -f retry.pending; then echo PENDING; fi; for f in *.tar.sha256; do if test -f "$f"; then cat "$f"; fi; done; }',
                ],
                timeout=60,
                text=True,
            )
            lines = listing.splitlines()
            for line in lines:
                if line == "PENDING":
                    continue
                if not re.fullmatch(
                    r"[a-f0-9]{64} [0-9]+ (batch-[0-9]{5}|summary|repairs)\.tar\.gz",
                    line,
                ):
                    raise ValueError(line)
                sha, size, name = line.split()
                if name in done:
                    if done[name][0] != sha:
                        raise ValueError("Remote batch changed")
                    continue
                path = root / name

                def stream(offset, f, cmd=cmd, cd=cd, name=name):
                    subprocess.run(
                        [*cmd, cd + f"tail -c +{offset + 1} -- {name}"],
                        stdout=f,
                        check=True,
                        timeout=240,
                    )

                receive(path, sha, int(size), stream)
                done[name] = (
                    sha,
                    [] if name == "repairs.tar.gz" else unpack(path, root, jobs),
                )
                print(name, "verified", flush=True)
            if "summary.tar.gz" in done and "PENDING" not in lines:
                keys = [key for _, items in done.values() for key in items]
                if sorted(keys) == sorted(jobs):
                    if "repairs.tar.gz" in done:
                        apply_repairs(root, jobs)
                    (root / "verified.json").write_text(json.dumps(done))
                    return
            failures = 0
            time.sleep(8)
        except (OSError, subprocess.SubprocessError) as exc:
            failures += 1
            print("Retry", exc, flush=True)
            if failures >= 30:
                raise
            time.sleep(min(20, 2 * failures))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("host")
    p.add_argument("port", type=int)
    p.add_argument("remote")
    p.add_argument("local", type=Path)
    p.add_argument("--backup", nargs=2)
    p.add_argument("--manifest", type=Path, default=WORK / "input/jobs.json")
    a = p.parse_args()
    path = a.local.absolute()
    if os.name == "nt":
        path = Path("\\\\?\\" + str(path))
    sync(a.host, a.port, a.remote, path, a.manifest, a.backup)
