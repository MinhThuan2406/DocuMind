import argparse
import io
import subprocess
import tarfile
import time
from pathlib import Path

from .prepare import WORK, digest


def build(path):
    tracked = subprocess.check_output(
        ["git", "ls-files", "src", "pdf", "parsers", "geometry"], text=True
    ).splitlines()
    files = [
        Path(p)
        for p in tracked
        if p.endswith((".py", ".yaml")) and not Path(p).name.startswith("test_")
    ]
    files.extend(
        p
        for p in Path("scripts/bench").glob("*")
        if p.suffix in (".py", ".sh") and not p.name.startswith("test_")
    )
    with tarfile.open(path, "w") as tar:
        for p in sorted(files):
            data = p.read_bytes().replace(b"\r\n", b"\n")
            item = tarfile.TarInfo(p.as_posix())
            item.size = len(data)
            tar.addfile(item, io.BytesIO(data))
        tar.add(WORK / "input", arcname="input")
    print(path, digest(path))


def upload(path, host, port):
    sha = digest(path)
    folder = "/workspace/bench-" + sha[:16]
    cmd = [
        "ssh",
        "-T",
        "-oBatchMode=yes",
        "-oConnectTimeout=10",
        "-oServerAliveInterval=5",
        "-oServerAliveCountMax=2",
        "-p",
        str(port),
        host,
    ]
    for attempt in range(30):
        try:
            offset = int(
                subprocess.check_output(
                    [
                        *cmd,
                        f"mkdir -p {folder} && cd {folder} && touch inputs.tar && wc -c < inputs.tar",
                    ],
                    timeout=30,
                )
            )
            with path.open("rb") as f:
                f.seek(offset)
                subprocess.run(
                    [*cmd, f"cd {folder} && cat >> inputs.tar"],
                    stdin=f,
                    check=True,
                    timeout=900,
                )
            subprocess.run(
                [
                    *cmd,
                    f"cd {folder} && echo '{sha}  inputs.tar' | sha256sum -c - && tar xf inputs.tar",
                ],
                check=True,
                timeout=300,
            )
            print(folder)
            return
        except (subprocess.SubprocessError, OSError):
            if attempt == 29:
                raise
            time.sleep(4)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--upload", nargs=2)
    args = p.parse_args()
    path = WORK / "inputs.tar"
    if args.upload:
        upload(path, *args.upload)
    else:
        build(path)
