"""FastAPI server for DocuMind parsing demo."""

from __future__ import annotations

import json
import os
import re
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.parsing.parser.xml_docling import warmup_docling
from backend.parsing.post_processing.render.run import render_block
from backend.parsing.pre_processing.inspect import convert_with_libreoffice
from backend.parsing.run import parse

DEMO_ROOT = Path(__file__).resolve().parents[2]
INPUTS_DIR = DEMO_ROOT / "data" / "inputs" / "runs"
OUTPUTS_DIR = DEMO_ROOT / "data" / "outputs" / "runs"
REGISTRY_PATH = OUTPUTS_DIR / "_registry.json"

INPUTS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

@asynccontextmanager
async def _lifespan(_app: FastAPI):
    threading.Thread(target=warmup_docling, name="docling-warmup", daemon=True).start()
    yield


app = FastAPI(title="DocuMind Parsing API", version="0.1.0", lifespan=_lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/files", StaticFiles(directory=str(OUTPUTS_DIR)), name="files")

_MAX_WORKERS = max(1, int(os.getenv("DOCUMIND_MAX_WORKERS", "1") or "1"))
_executor = ThreadPoolExecutor(max_workers=_MAX_WORKERS)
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
        rec = reg.get(doc_id)
        if rec is None:
            return
        logs = list(rec.get("logs") or [])
        logs.append(entry)
        rec["stage"] = stage
        rec["logs"] = logs
        rec.update(extra)
        reg[doc_id] = rec
        _save_registry(reg)


def _find_output_source(out_dir: Path, doc_id: str, saved_input: str | None = None) -> Path | None:
    """Locate the copied original source document inside `outputs/runs/<doc_id>/`."""
    if not out_dir.exists():
        return None
    if saved_input:
        cand = out_dir / saved_input
        if cand.is_file():
            return cand
    for p in sorted(out_dir.glob(f"{doc_id}.*")):
        if p.is_file() and p.suffix.lower() not in (".json", ".md", ".pdf"):
            return p
    pdf_cand = out_dir / f"{doc_id}.pdf"
    return pdf_cand if pdf_cand.is_file() else None


def _sync_registry() -> dict[str, dict[str, Any]]:
    """Merge registry with any pre-existing parsed folders in `data/outputs/runs/`."""
    with _lock:
        reg = _load_registry()
        changed = False
        for child in sorted(OUTPUTS_DIR.iterdir()):
            if not child.is_dir() or child.name.startswith("_") or child.name in reg:
                continue
            has_output = any((child / f"{child.name}{ext}").exists() for ext in (".preview.md", ".index.md", ".json"))
            if not has_output:
                continue
            inp = _find_output_source(child, child.name)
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
    out_source = _find_output_source(out_dir, doc_id, rec.get("saved_input"))
    source_url = f"/files/{quote(doc_id)}/{quote(out_source.name)}" if out_source else None
    rendered_pdf = out_dir / f"{doc_id}.pdf"
    if rendered_pdf.exists():
        pdf_url = f"/files/{quote(doc_id)}/{quote(rendered_pdf.name)}"
    elif out_source and out_source.suffix.lower() == ".pptx":
        pdf_url = f"/api/documents/{quote(doc_id)}/pdf-bytes"
    else:
        pdf_url = None
    return {
        **rec,
        "filename": rec.get("filename") or (out_source.name if out_source else None) or doc_id,
        "red_flags": rec.get("red_flags") or [],
        "stage": rec.get("stage") or rec.get("status") or "unknown",
        "logs": rec.get("logs") or [],
        "metrics": rec.get("metrics"),
        "source_url": source_url,
        "pdf_url": pdf_url,
        "output_files": output_files,
    }


def _rewrite_preview_images(md: str, doc_id: str, base_url: str = "") -> str:
    # Always emit root-relative `/files/...` URLs so Vite proxy works both locally and inside Docker (`backend:8000`).
    prefix = f"/files/{quote(doc_id)}/"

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
        cost_usd = float(res.metrics.get("cost_usd") or 0.0)
        if tok_total and cost_usd > 0:
            summary = f"Completed in {elapsed:.1f}s ({tok_total:,} tokens · ${cost_usd:.4f})"
        elif tok_total:
            summary = f"Completed in {elapsed:.1f}s ({tok_total:,} tokens)"
        else:
            summary = f"Completed in {elapsed:.1f}s"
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
    out_dir = OUTPUTS_DIR / doc_id
    rendered_pdf = out_dir / f"{doc_id}.pdf"
    if rendered_pdf.exists():
        return rendered_pdf
    out_source = _find_output_source(out_dir, doc_id, rec.get("saved_input"))
    if out_source and out_source.suffix.lower() == ".pptx":
        convert_with_libreoffice(out_source, rendered_pdf, "pdf")
        if rendered_pdf.exists():
            return rendered_pdf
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


def _resolve_xlsx_path(doc_id: str) -> Path:
    rec = _sync_registry().get(doc_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found")
    out_xlsx = OUTPUTS_DIR / doc_id / f"{doc_id}.xlsx"
    if out_xlsx.exists():
        return out_xlsx
    raise HTTPException(status_code=404, detail=f"XLSX source not available for '{doc_id}'")


def _resolve_sheet_pdf(doc_id: str, sheet_name: str) -> Path | None:
    out_dir = OUTPUTS_DIR / doc_id
    if not out_dir.exists():
        return None
    safe_sheet = re.sub(r'[<>:"/\\|?*]+', "_", sheet_name).strip()
    for candidate in (
        out_dir / f"{doc_id}__{sheet_name}.pdf",
        out_dir / f"{doc_id}__{safe_sheet}.pdf",
    ):
        if candidate.exists():
            return candidate
    return None


@app.get("/api/documents/{doc_id}/sheets")
def get_xlsx_sheets(doc_id: str) -> dict[str, Any]:
    """Return hybrid preview data for an XLSX workbook: Excel grid for clean sheets, PDF metadata for dirty sheets."""
    import openpyxl
    import pypdfium2 as pdfium

    xlsx_path = _resolve_xlsx_path(doc_id)
    wb = openpyxl.load_workbook(xlsx_path, data_only=True)
    out_dir = OUTPUTS_DIR / doc_id

    # Preserve exact original sheet order from unified JSON (includes both clean & dirty sheets),
    # then append any remaining sheets from the workbook or `<doc_id>__<sheet>.pdf` files.
    ordered_names: list[str] = []
    seen_names: set[str] = set()
    unified_path = out_dir / f"{doc_id}.json"
    if unified_path.exists():
        try:
            udoc = json.loads(unified_path.read_text(encoding="utf-8"))
            for blk in udoc.get("blocks") or []:
                hp = blk.get("heading_path") or []
                cand = (hp[0] if hp else "") or ""
                if cand and cand not in seen_names:
                    seen_names.add(cand)
                    ordered_names.append(cand)
        except Exception:
            pass
    for sname in wb.sheetnames:
        if sname not in seen_names:
            seen_names.add(sname)
            ordered_names.append(sname)
    prefix = f"{doc_id}__"
    for pdf_f in sorted(out_dir.glob(f"{prefix}*.pdf")):
        sname = pdf_f.stem[len(prefix):]
        if sname and sname not in seen_names:
            seen_names.add(sname)
            ordered_names.append(sname)

    sheets_out: list[dict[str, Any]] = []
    max_rows_cap = 200
    max_cols_cap = 50

    try:
        for sname in ordered_names:
            sheet_pdf = _resolve_sheet_pdf(doc_id, sname)
            if sheet_pdf is not None:
                pdf_doc = pdfium.PdfDocument(str(sheet_pdf))
                try:
                    pages_meta: list[dict[str, Any]] = []
                    for idx in range(len(pdf_doc)):
                        pw, ph = pdf_doc[idx].get_size()
                        pages_meta.append(
                            {
                                "page_no": idx + 1,
                                "width": round(pw * 2),
                                "height": round(ph * 2),
                            }
                        )
                finally:
                    pdf_doc.close()

                # Prefer exact Paddle page width/height from sheet JSON if present
                sheet_json = sheet_pdf.with_suffix(".json")
                if sheet_json.exists():
                    try:
                        raw_pages = json.loads(sheet_json.read_text(encoding="utf-8"))
                        if isinstance(raw_pages, list):
                            for idx, rp in enumerate(raw_pages):
                                res = rp.get("res") if isinstance(rp, dict) and isinstance(rp.get("res"), dict) else rp
                                if isinstance(res, dict) and idx < len(pages_meta):
                                    if res.get("width") and res.get("height"):
                                        pages_meta[idx]["width"] = res["width"]
                                        pages_meta[idx]["height"] = res["height"]
                    except Exception:
                        pass

                sheets_out.append(
                    {
                        "name": sname,
                        "mode": "pdf",
                        "pdf_url": f"/files/{quote(doc_id)}/{quote(sheet_pdf.name)}",
                        "pages": pages_meta,
                    }
                )
            elif sname in wb.sheetnames:
                ws = wb[sname]
                total_rows = ws.max_row or 0
                total_cols = ws.max_column or 0
                n_rows = min(total_rows, max_rows_cap)
                n_cols = min(total_cols, max_cols_cap)
                rows: list[list[str]] = []
                for r in range(1, n_rows + 1):
                    row_vals: list[str] = []
                    for c in range(1, n_cols + 1):
                        val = ws.cell(row=r, column=c).value
                        row_vals.append("" if val is None else str(val))
                    rows.append(row_vals)

                merges: list[dict[str, int]] = []
                for rng in ws.merged_cells.ranges:
                    if rng.min_row <= n_rows and rng.min_col <= n_cols:
                        merges.append(
                            {
                                "row": rng.min_row - 1,
                                "col": rng.min_col - 1,
                                "rowspan": min(rng.max_row, n_rows) - rng.min_row + 1,
                                "colspan": min(rng.max_col, n_cols) - rng.min_col + 1,
                            }
                        )

                sheets_out.append(
                    {
                        "name": sname,
                        "mode": "grid",
                        "rows": rows,
                        "merges": merges,
                        "total_rows": total_rows,
                        "total_cols": total_cols,
                    }
                )
    finally:
        wb.close()

    return {"doc_id": doc_id, "sheets": sheets_out}


@app.get("/api/documents/{doc_id}/sheets/{sheet_name}/pages/{page_no}")
def get_xlsx_sheet_page_image(doc_id: str, sheet_name: str, page_no: int, scale: float = 2.0) -> FileResponse:
    """Render a dirty XLSX sheet's PDF page to PNG via pypdfium2 with on-disk cache."""
    import pypdfium2 as pdfium

    if page_no < 1:
        raise HTTPException(status_code=400, detail="page_no must be >= 1")
    sheet_pdf = _resolve_sheet_pdf(doc_id, sheet_name)
    if sheet_pdf is None:
        raise HTTPException(status_code=404, detail=f"PDF not available for sheet '{sheet_name}'")

    clamped_scale = max(0.5, min(3.0, float(scale)))
    safe_sheet = re.sub(r"[^A-Za-z0-9_-]+", "_", sheet_name).strip("_") or "sheet"
    cache_dir = OUTPUTS_DIR / doc_id / "_pages"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"sheet_{safe_sheet}_p{page_no:04d}_{int(round(clamped_scale * 100))}.png"

    if not cache_path.exists():
        doc = pdfium.PdfDocument(str(sheet_pdf))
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
