import hashlib
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image


def stage(item):
    key, (kind, name, filename, sha) = item
    target = Path("input") / (key + ".pdf")
    if kind == "parse":
        source = Path("parse") / Path(name).parent / filename
    elif kind == "olm":
        source = Path("olm/bench_data/pdfs") / name
    else:
        source = Path("omni/images") / name
    if source.suffix.lower() == ".pdf":
        if not target.exists():
            os.link(source, target)
    else:
        with Image.open(source) as image:
            image.convert("RGB").save(target, "PDF", resolution=72.0)
        data = target.read_bytes()
        target.write_bytes(re.sub(rb"D:\d{14}Z", lambda m: dates[key].encode(), data))
    with target.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != sha:
            return key
    return None


if __name__ == "__main__":
    dates = json.loads(Path("dates.json").read_bytes())
    jobs = json.loads(Path("input/jobs.json").read_bytes())
    with ThreadPoolExecutor(4) as pool:
        bad = list(filter(None, pool.map(stage, jobs.items())))
    print("verified", len(jobs) - len(bad), "mismatched", len(bad), bad[:10])
    Path("mismatch.json").write_text(json.dumps(bad))
    if bad:
        raise SystemExit(1)
    Path("staged").touch()
