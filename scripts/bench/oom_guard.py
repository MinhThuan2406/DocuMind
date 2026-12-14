"""Linux watchdog for a single-GPU, detached P2 run."""

import fcntl
import json
import os
import re
import signal
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

OOM = re.compile(
    r"outofmemoryerror|cuda.{0,80}out of memory|out of memory.{0,100}(?:gpu|cuda)"
    r"|gpu.{0,80}out of memory|cuda_error_out_of_memory|cudaerrormemoryallocation"
    r"|(?:cublas|cudnn)_status_alloc_failed|resourceexhaustederror.{0,100}(?:gpu|cuda)",
    re.IGNORECASE,
)


def status(event, **fields):
    row = {"time": datetime.now(UTC).isoformat(), "event": event, **fields}
    print(json.dumps(row), flush=True)
    tmp = Path("guard.tmp")
    tmp.write_text(json.dumps(row))
    tmp.replace("guard.json")


class Tail:
    def __init__(self, name, *, existing=False):
        self.path = Path(name)
        self.offset = self.path.stat().st_size if existing and self.path.exists() else 0
        self.rest = b""

    def oom(self):
        if not self.path.exists():
            return False
        with self.path.open("rb") as stream:
            if os.fstat(stream.fileno()).st_size < self.offset:
                self.offset, self.rest = 0, b""
            stream.seek(self.offset)
            data = self.rest + stream.read()
            self.offset = stream.tell()
        self.rest = data.rsplit(b"\n", 1)[-1][-512:]
        return bool(OOM.search(data.decode(errors="replace")))


def processes():
    here = Path.cwd()
    for root in Path("/proc").glob("[0-9]*"):
        try:
            if (root / "cwd").readlink() != here:
                continue
            args = (root / "cmdline").read_bytes().rstrip(b"\0").decode().split("\0")
            pid = int(root.name)
            yield pid, os.getpgid(pid), args
        except (OSError, UnicodeError):
            continue


def groups():
    found = set()
    for _, group, cmd in processes():
        if (
            cmd[:2] in (["bash", "tuned.sh"], ["bash", "tuned60.sh"])
            or cmd[:5] == ["pp/bin/python", "-u", "-m", "scripts.bench.run", "input"]
            or (
                cmd[:3] == ["vl/bin/python", "-m", "vllm.entrypoints.openai.api_server"]
                and "8118" in cmd
            )
        ):
            if group == os.getpgrp():
                raise RuntimeError("Guard must run in a separate session")
            found.add(group)
    return found


def stop_workers(tracked):
    for sig, timeout in [(signal.SIGTERM, 20), (signal.SIGKILL, 8)]:
        for pid, group, _ in processes():
            if group in tracked:
                try:
                    os.kill(pid, sig)
                except ProcessLookupError:
                    pass
        for _ in range(timeout):
            if not any(g in tracked for _, g, _ in processes()):
                return
            time.sleep(1)
    raise RuntimeError("Previous benchmark workers still active")


def prepare():
    start = Path("start65.sh").read_text()
    controller = Path("tuned.sh").read_text()
    if (
        start.count("--gpu-memory-utilization 0.65") != 1
        or "start65.sh" not in controller
    ):
        raise ValueError("Unexpected launcher configuration")
    start = start.replace(
        "--gpu-memory-utilization 0.65", "--gpu-memory-utilization 0.60"
    )
    start = start.replace("server65.log", "server60.log")
    controller = controller.replace("start65.sh", "start60.sh").replace(
        "memory=0.65", "memory=0.60"
    )
    for file, body in [("start60.sh", start), ("tuned60.sh", controller)]:
        subprocess.run(["bash", "-n"], input=body, text=True, check=True)
        Path(file).write_text(body)


def main():
    with Path("guard.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prepare()
        config = json.loads(Path("result/config.json").read_bytes())
        if config[3] != "high" or not Path("result-original").is_dir():
            raise ValueError("Unexpected run")
        tracked = groups()
        if not tracked:
            raise RuntimeError("No running benchmark")
        level = "60" if Path("fallback.active").exists() else "65"
        tails = [
            Tail("tuned.log", existing=True),
            Tail(f"server{level}.log", existing=True),
        ]
        status("armed", level=level, groups=sorted(tracked))
        while not Path("complete").exists():
            tracked.update(groups())
            hit = next((log.path.name for log in tails if log.oom()), None)
            if hit:
                if level == "60":
                    status("oom_at_60", source=hit)
                    return
                status("oom", source=hit)
                stop_workers(tracked)
                if Path("complete").exists():
                    break
                count = len(list(Path("result").glob("batch-*.tar.sha256")))
                Path("fallback.active").touch()
                level = "60"
                with Path("tuned.log").open("ab") as log:
                    child = subprocess.Popen(
                        ["bash", "tuned60.sh", "high"],
                        stdin=subprocess.DEVNULL,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                status("restarting", level=level, pid=child.pid, checkpoints=count)
                code = child.wait()
                if code or not Path("complete").exists():
                    status("retry_failed", code=code)
                    raise SystemExit(1)
                break
            if Path("tuned.exit").exists() and not groups():
                status("stopped_without_oom")
                return
            time.sleep(1)
        status("complete", level=level)


if __name__ == "__main__":
    main()
