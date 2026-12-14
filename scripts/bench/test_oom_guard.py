import json
import subprocess
import sys
import time
from pathlib import Path


def simulate(tmp_path, source):
    guard = Path(__file__).with_name("oom_guard.py").resolve()
    (tmp_path / "result-original").mkdir()
    out = tmp_path / "result"
    out.mkdir()
    (out / "config.json").write_text(json.dumps(["hash", 32, [], "high"]))
    marker = out / "batch-00000.tar.sha256"
    marker.write_text("existing")
    (tmp_path / "start65.sh").write_text(
        "echo --gpu-memory-utilization 0.65 >server65.log\n"
    )
    (tmp_path / "tuned.sh").write_text("""set -eu
exec 9>tuned.lock
flock -n 9
bash start65.sh
if [[ $0 == tuned.sh ]]; then
    sleep 30
else
    grep -q -- '--gpu-memory-utilization 0.60' server60.log
    touch complete
fi
""")
    with (tmp_path / "tuned.log").open("w") as log:
        proc = subprocess.Popen(
            ["bash", "tuned.sh", "high"],
            cwd=tmp_path,
            start_new_session=True,
            stdout=log,
        )
        try:
            watcher = subprocess.Popen(
                [sys.executable, guard], cwd=tmp_path, start_new_session=True
            )
            try:
                for _ in range(50):
                    if (tmp_path / "guard.json").exists():
                        break
                    time.sleep(0.1)
                assert (
                    json.loads((tmp_path / "guard.json").read_bytes())["event"]
                    == "armed"
                )
                with (tmp_path / source).open("a") as stream:
                    print(
                        "GPU memory used: 99%, 0 preemptions", file=stream, flush=True
                    )
                    time.sleep(1.2)
                    assert proc.poll() is None
                    print(
                        "CUDA out of memory"
                        if source.startswith("server")
                        else "ResourceExhaustedError: Out of memory error on GPU 0",
                        file=stream,
                    )
                assert watcher.wait(timeout=15) == 0
                assert proc.wait(timeout=2) != 0
                assert marker.read_text() == "existing"
                assert (
                    json.loads((tmp_path / "guard.json").read_bytes())["level"] == "60"
                )
                assert (tmp_path / "complete").exists()
            finally:
                if watcher.poll() is None:
                    watcher.kill()
        finally:
            if proc.poll() is None:
                proc.kill()


def test_oom_guard():
    if sys.platform != "linux":
        import pytest

        pytest.skip("Needs Linux process groups")
    import tempfile

    for source in ["server65.log", "tuned.log"]:
        with tempfile.TemporaryDirectory() as temp:
            simulate(Path(temp), source)


if __name__ == "__main__":
    test_oom_guard()
