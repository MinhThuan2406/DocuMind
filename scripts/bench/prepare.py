import hashlib
import json
import os
from pathlib import Path
from shutil import copyfile

from .formats import PARSEBENCH_SUBSETS, _image_to_pdf

BASE = Path("outputs/leaderboard_bench")
DATA = BASE / "data"
WORK = BASE / "gpu_ready"
PB = DATA / "ParseBench-2"
if os.name == "nt":
    PB = Path("\\\\?\\" + str(PB.absolute()))
OLM = DATA / "olmOCR-bench/bench_data"
OMNI = Path("datasets/OmniDocBench")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inputs():
    for row in json.loads((OMNI / "OmniDocBench.json").read_bytes()):
        name = row["page_info"]["image_path"]
        yield "omni", name, OMNI / "images" / name
    for pdf in sorted((OLM / "pdfs").rglob("*.pdf")):
        yield "olm", pdf.relative_to(OLM / "pdfs").as_posix(), pdf
    for group in PARSEBENCH_SUBSETS:
        for test in sorted((PB / group).rglob("*.test.json")):
            json.loads(test.read_bytes().decode("utf-8-sig"))
            stem = test.name.removesuffix(".test.json")
            source = next(
                (
                    test.with_name(stem + ext)
                    for ext in (".pdf", ".jpg", ".png", ".jpeg")
                    if test.with_name(stem + ext).is_file()
                ),
                None,
            )
            if not source:
                raise FileNotFoundError(test)
            yield (
                "parse",
                test.relative_to(PB).as_posix().removesuffix(".test.json"),
                source,
            )


def main():
    from collections import Counter

    folder = WORK / "input"
    folder.mkdir(parents=True, exist_ok=True)
    jobs = list(inputs())
    counts = Counter(x[0] for x in jobs)
    if counts != {"omni": 1651, "olm": 1403, "parse": 4317} or len(
        {(k, n) for k, n, _ in jobs}
    ) != len(jobs):
        raise ValueError(counts)
    manifest = {}
    for i, (kind, name, src) in enumerate(jobs):
        key = f"{i:05d}"
        dst = folder / (key + ".pdf")
        if src.suffix.lower() == ".pdf":
            with src.open("rb") as f:
                if b"%PDF-" not in f.read(1024):
                    raise ValueError(src)
            if not dst.exists() or digest(dst) != digest(src):
                copyfile(src, dst)
        else:
            _image_to_pdf(src, dst)
        manifest[key] = [kind, name, src.name, digest(dst)]
    (folder / "jobs.json").write_text(
        json.dumps(manifest, ensure_ascii=False), encoding="utf8"
    )
    print(counts, digest(folder / "jobs.json"))


if __name__ == "__main__":
    main()
