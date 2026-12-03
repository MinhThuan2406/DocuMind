"""FastAPI server for DocuMind parsing demo."""

from __future__ import annotations

import json
import re
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.parsing.post_processing.render.run import render_block
from backend.parsing.run import parse

DEMO_ROOT = Path(__file__).resolve().parents[2]
INPUTS_DIR = DEMO_ROOT / "data" / "inputs"
OUTPUTS_DIR = DEMO_ROOT / "data" / "outputs"
REGISTRY_PATH = OUTPUTS_DIR / "_registry.json"

INPUTS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="DocuMind Parsing API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/files", StaticFiles(directory=str(OUTPUTS_DIR)), name="files")
app.mount("/inputs", StaticFiles(directory=str(INPUTS_DIR)), name="inputs")

_executor = ThreadPoolExecutor(max_workers=2)
_lock = threading.Lock()
_MD_IMG_RE = re.compile(r"!\[([^\]]*)\]\(([^)\s]+)(?:\s+(\"[^\"]*\"))?\)")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load_registry() -> dict[str, dict[str, Any]]:
    if not REGISTRY_PATH.exists():
        return {}
    try:
        return json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def _save_registry(data: dict[str, dict[str, Any]]) -> None:
    REGISTRY_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _update_record(doc_id: str, **fields: Any) -> dict[str, Any]:
    with _lock:
        reg = _load_registry()
        rec = reg.get(doc_id, {"doc_id": doc_id})
        rec.update(fields)
        reg[doc_id] = rec
        _save_registry(reg)
        return rec


def _append_log(doc_id: str, stage: str, action: str, message: str, **extra: Any) -> None:
    entry = {"ts": _now_iso(), "stage": stage, "action": action, "message": message}
    with _lock:
        reg = _load_registry()
        rec = reg.get(doc_id, {"doc_id": doc_id})
        logs = list(rec.get("logs") or [])
        logs.append(entry)
        rec["stage"] = stage
        rec["logs"] = logs
        rec.update(extra)
        reg[doc_id] = rec
        _save_registry(reg)


def _sync_registry() -> dict[str, dict[str, Any]]:
    """Merge registry with any pre-existing parsed folders in `data/outputs/`."""
    with _lock:
        reg = _load_registry()
        changed = False
        for child in sorted(OUTPUTS_DIR.iterdir()):
            if not child.is_dir() or child.name.startswith("_") or child.name in reg:
                continue
            has_output = any((child / f"{child.name}{ext}").exists() for ext in (".preview.md", ".index.md", ".json"))
            if not has_output:
                continue
            inp = next(iter(INPUTS_DIR.glob(f"{child.name}.*")), None)
            mtime = datetime.fromtimestamp(child.stat().st_mtime, tz=timezone.utc).isoformat()
            reg[child.name] = {
                "doc_id": child.name,
                "filename": inp.name if inp else child.name,
                "saved_input": inp.name if inp else None,
                "status": "done",
                "stage": "done",
                "do_enrich": True,
                "red_flags": [],
                "logs": [],
                "error": None,
                "created_at": mtime,
                "finished_at": mtime,
            }
            changed = True
        if changed:
            _save_registry(reg)
        return reg


def _make_doc_id(filename: str) -> str:
    stem = Path(filename).stem
    base = re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_")[:64] or "doc"
    reg = _load_registry()
    candidate = base
    idx = 1
    while candidate in reg or (OUTPUTS_DIR / candidate).exists() or any(INPUTS_DIR.glob(f"{candidate}.*")):
        candidate = f"{base}_{idx}"
        idx += 1
    return candidate


def _decorate_record(rec: dict[str, Any]) -> dict[str, Any]:
    doc_id = rec["doc_id"]
    out_dir = OUTPUTS_DIR / doc_id
    output_files = (
        sorted(p.relative_to(out_dir).as_posix() for p in out_dir.rglob("*") if p.is_file())
        if out_dir.exists()
        else []
    )
    saved_input = rec.get("saved_input")
    if not saved_input:
        inp = next(iter(INPUTS_DIR.glob(f"{doc_id}.*")), None)
        saved_input = inp.name if inp else None
    source_url = f"/inputs/{quote(saved_input)}" if saved_input and (INPUTS_DIR / saved_input).exists() else None
    rendered_pdf = out_dir / f"{doc_id}.pdf"
    if rendered_pdf.exists():
        pdf_url = f"/files/{quote(doc_id)}/{quote(rendered_pdf.name)}"
    elif source_url and saved_input and saved_input.lower().endswith(".pdf"):
        pdf_url = source_url
    else:
        pdf_url = None
    return {
        **rec,
        "filename": rec.get("filename") or saved_input or doc_id,
        "red_flags": rec.get("red_flags") or [],
        "stage": rec.get("stage") or rec.get("status") or "unknown",
        "logs": rec.get("logs") or [],
        "metrics": rec.get("metrics"),
        "source_url": source_url,
        "pdf_url": pdf_url,
        "output_files": output_files,
    }


def _rewrite_preview_images(md: str, doc_id: str, base_url: str) -> str:
    prefix = f"{base_url.rstrip('/')}/files/{quote(doc_id)}/"

    def _repl(match: re.Match[str]) -> str:
        alt, raw_path, title = match.group(1), match.group(2), match.group(3)
        if raw_path.startswith(("http://", "https://", "data:", "/")):
            return match.group(0)
        norm = raw_path.replace("\\", "/").lstrip("./")
        url = prefix + quote(norm, safe="/")
        return f"![{alt}]({url} {title})" if title else f"![{alt}]({url})"

    return _MD_IMG_RE.sub(_repl, md)


def _run_parse_job(doc_id: str, input_path: Path, do_enrich: bool) -> None:
    t0 = time.perf_counter()

    def _on_progress(stage: str, action: str, message: str) -> None:
        _append_log(doc_id, stage, action, message)

    try:
        res = parse(input_path, outputs_root=OUTPUTS_DIR, do_enrich=do_enrich, on_progress=_on_progress)
        elapsed = time.perf_counter() - t0
        tok_total = (res.metrics.get("tokens") or {}).get("total", 0)
        cost_usd = res.metrics.get("cost_usd", 0.0)
        summary = (
            f"Completed in {elapsed:.1f}s ({tok_total:,} tokens · ${cost_usd:.4f})"
            if tok_total
            else f"Completed in {elapsed:.1f}s"
        )
        _append_log(
            doc_id,
            "done",
            "complete",
            summary,
            status="done",
            red_flags=list(res.red_flags),
            metrics=res.metrics,
            error=None,
            finished_at=_now_iso(),
        )
    except Exception as exc:
        import traceback

        tb = traceback.extract_tb(exc.__traceback__)
        loc = f" @ {Path(tb[-1].filename).name}:{tb[-1].lineno}" if tb else ""
        elapsed = time.perf_counter() - t0
        err_msg = f"{type(exc).__name__}: {exc}{loc} (after {elapsed:.1f}s)"
        _append_log(
            doc_id,
            "error",
            "failed",
            err_msg,
            status="error",
            error=err_msg,
            finished_at=_now_iso(),
        )


def _get_ready_doc(doc_id: str) -> dict[str, Any]:
    rec = _sync_registry().get(doc_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found")
    if rec.get("status") == "processing":
        raise HTTPException(status_code=409, detail=f"Document '{doc_id}' is still processing")
    if rec.get("status") == "error":
        raise HTTPException(status_code=500, detail=rec.get("error") or "Parsing failed")
    return rec


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/documents", status_code=202)
async def upload_document(
    file: UploadFile = File(...),
    do_enrich: bool = Form(True),
) -> dict[str, Any]:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename")

    doc_id = _make_doc_id(file.filename)
    ext = Path(file.filename).suffix.lower()
    saved_name = f"{doc_id}{ext}"
    saved_path = INPUTS_DIR / saved_name
    saved_path.write_bytes(await file.read())

    now = _now_iso()
    rec = _update_record(
        doc_id,
        filename=file.filename,
        saved_input=saved_name,
        status="processing",
        stage="pre",
        do_enrich=do_enrich,
        red_flags=[],
        logs=[{"ts": now, "stage": "pre", "action": "upload", "message": f"Uploaded {file.filename}"}],
        error=None,
        created_at=now,
        finished_at=None,
    )
    _executor.submit(_run_parse_job, doc_id, saved_path, do_enrich)
    return _decorate_record(rec)


@app.get("/api/documents")
def list_documents() -> list[dict[str, Any]]:
    docs = [_decorate_record(d) for d in _sync_registry().values()]
    docs.sort(key=lambda d: d.get("created_at") or "", reverse=True)
    return docs


@app.get("/api/documents/{doc_id}")
def get_document(doc_id: str) -> dict[str, Any]:
    rec = _sync_registry().get(doc_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found")
    return _decorate_record(rec)


@app.get("/api/documents/{doc_id}/preview")
def get_preview(doc_id: str, request: Request) -> dict[str, str]:
    _get_ready_doc(doc_id)
    path = OUTPUTS_DIR / doc_id / f"{doc_id}.preview.md"
    if not path.exists():
        raise HTTPException(status_code=404, detail="preview.md not found")
    raw_md = path.read_text(encoding="utf-8")
    return {
        "doc_id": doc_id,
        "content": _rewrite_preview_images(raw_md, doc_id, str(request.base_url)),
    }


@app.get("/api/documents/{doc_id}/index")
def get_index(doc_id: str) -> dict[str, str]:
    _get_ready_doc(doc_id)
    path = OUTPUTS_DIR / doc_id / f"{doc_id}.index.md"
    if not path.exists():
        raise HTTPException(status_code=404, detail="index.md not found")
    return {"doc_id": doc_id, "content": path.read_text(encoding="utf-8")}


@app.get("/api/documents/{doc_id}/json")
def get_unified_json(doc_id: str, request: Request) -> dict[str, Any]:
    _get_ready_doc(doc_id)
    path = OUTPUTS_DIR / doc_id / f"{doc_id}.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Unified JSON not found")
    data = json.loads(path.read_text(encoding="utf-8"))
    base_url = str(request.base_url)
    for blk in data.get("blocks") or []:
        raw_preview = render_block(blk, mode="preview")
        blk["markdown"] = {
            "preview": _rewrite_preview_images(raw_preview, doc_id, base_url) if raw_preview else "",
            "index": render_block(blk, mode="index"),
        }
    return data


def _resolve_pdf_path(doc_id: str) -> Path:
    rec = _sync_registry().get(doc_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found")
    rendered_pdf = OUTPUTS_DIR / doc_id / f"{doc_id}.pdf"
    if rendered_pdf.exists():
        return rendered_pdf
    saved_input = rec.get("saved_input")
    if saved_input and saved_input.lower().endswith(".pdf"):
        inp_path = INPUTS_DIR / saved_input
        if inp_path.exists():
            return inp_path
    raise HTTPException(status_code=404, detail=f"PDF not available for '{doc_id}'")


@app.get("/api/documents/{doc_id}/pdf-bytes")
def get_pdf_bytes(doc_id: str) -> FileResponse:
    """Serve PDF as octet-stream for pdf.js viewer so browser download managers (e.g. IDM) do not hijack it with 204."""
    return FileResponse(_resolve_pdf_path(doc_id), media_type="application/octet-stream")


@app.get("/api/documents/{doc_id}/pages/{page_no}")
def get_pdf_page_image(doc_id: str, page_no: int, scale: float = 2.0) -> FileResponse:
    """Render a PDF page to PNG via pypdfium2 (Chromium PDFium) with on-disk cache for 100% CJK/CCITT/JBIG2 fidelity."""
    import pypdfium2 as pdfium

    if page_no < 1:
        raise HTTPException(status_code=400, detail="page_no must be >= 1")
    clamped_scale = max(0.5, min(3.0, float(scale)))
    pdf_path = _resolve_pdf_path(doc_id)

    cache_dir = OUTPUTS_DIR / doc_id / "_pages"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"p{page_no:04d}_{int(round(clamped_scale * 100))}.png"

    if not cache_path.exists():
        doc = pdfium.PdfDocument(str(pdf_path))
        try:
            if page_no > len(doc):
                raise HTTPException(status_code=404, detail=f"Page {page_no} out of range (1..{len(doc)})")
            pil_img = doc[page_no - 1].render(scale=clamped_scale).to_pil()
            tmp_path = cache_path.with_suffix(".tmp.png")
            pil_img.save(tmp_path, format="PNG")
            tmp_path.replace(cache_path)
        finally:
            doc.close()

    return FileResponse(
        cache_path,
        media_type="image/png",
        headers={"Cache-Control": "public, max-age=3600"},
    )


@app.delete("/api/documents/{doc_id}")
def delete_document(doc_id: str) -> dict[str, str]:
    with _lock:
        reg = _load_registry()
        if doc_id not in reg:
            raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found")
        reg.pop(doc_id)
        _save_registry(reg)

    out_dir = OUTPUTS_DIR / doc_id
    if out_dir.exists():
        shutil.rmtree(out_dir, ignore_errors=True)
    for inp in INPUTS_DIR.glob(f"{doc_id}.*"):
        inp.unlink(missing_ok=True)
    return {"deleted": doc_id}
