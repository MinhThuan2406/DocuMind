"""Microsoft Office COM conversion client (Windows local COM or HTTP bridge from Docker)."""

from __future__ import annotations

import os
import sys
import threading
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

_COM_LOCK = threading.Lock()
_SUPPORTED_EXTS = {".docx", ".doc", ".xlsx", ".xls", ".pptx", ".ppt"}


def convert_local_com(input_path: str | Path, output_path: str | Path) -> Path:
    """Convert an Office file to PDF using local Windows Microsoft Office COM (`win32com`)."""
    if sys.platform != "win32":
        raise RuntimeError("Local Microsoft Office COM is only available on Windows.")

    import pythoncom
    import win32com.client

    src = Path(input_path).resolve()
    dst = Path(output_path).resolve()
    if not src.exists():
        raise FileNotFoundError(f"Input file not found: {src}")
    ext = src.suffix.lower()
    if ext not in _SUPPORTED_EXTS:
        raise ValueError(f"Unsupported Office extension for COM conversion: {ext!r}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()

    with _COM_LOCK:
        pythoncom.CoInitialize()
        try:
            if ext in (".docx", ".doc"):
                app = win32com.client.DispatchEx("Word.Application")
                app.Visible = False
                app.DisplayAlerts = 0
                doc = None
                try:
                    doc = app.Documents.Open(
                        str(src),
                        ConfirmConversions=False,
                        ReadOnly=True,
                        AddToRecentFiles=False,
                    )
                    doc.ExportAsFixedFormat(OutputFileName=str(dst), ExportFormat=17)
                finally:
                    if doc is not None:
                        doc.Close(SaveChanges=0)
                    app.Quit()
            elif ext in (".xlsx", ".xls"):
                app = win32com.client.DispatchEx("Excel.Application")
                app.Visible = False
                app.DisplayAlerts = False
                app.ScreenUpdating = False
                wb = None
                try:
                    wb = app.Workbooks.Open(
                        str(src),
                        UpdateLinks=0,
                        ReadOnly=True,
                        IgnoreReadOnlyRecommended=True,
                    )
                    wb.ExportAsFixedFormat(0, str(dst))
                finally:
                    if wb is not None:
                        wb.Close(SaveChanges=False)
                    app.Quit()
            else:  # .pptx / .ppt
                app = win32com.client.DispatchEx("PowerPoint.Application")
                pres = None
                try:
                    pres = app.Presentations.Open(
                        str(src),
                        ReadOnly=True,
                        Untitled=False,
                        WithWindow=False,
                    )
                    pres.SaveAs(str(dst), 32)
                finally:
                    if pres is not None:
                        pres.Close()
                    app.Quit()
        finally:
            pythoncom.CoUninitialize()

    if not dst.exists() or dst.stat().st_size == 0:
        raise RuntimeError(f"Office COM produced no PDF output for {src.name}")
    return dst


def convert_with_office_com(
    input_path: str | Path,
    output_path: str | Path,
    target_format: str = "pdf",
    *,
    timeout: int = 180,
) -> Path:
    """Convert `.docx` / `.xlsx` / `.pptx` to PDF via Windows Office COM (direct or HTTP bridge)."""
    if target_format.lower() != "pdf":
        raise ValueError(f"Office COM converter only supports target_format='pdf', got {target_format!r}")

    src = Path(input_path).resolve()
    dst = Path(output_path).resolve()
    if not src.exists():
        raise FileNotFoundError(f"Input file not found: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)

    com_url = (os.getenv("OFFICE_COM_URL") or "").strip().rstrip("/")
    if not com_url:
        if sys.platform == "win32":
            return convert_local_com(src, dst)
        com_url = "http://host.docker.internal:8001"

    query = urllib.parse.urlencode({"filename": src.name})
    req = urllib.request.Request(
        f"{com_url}/convert?{query}",
        data=src.read_bytes(),
        headers={"Content-Type": "application/octet-stream"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            pdf_bytes = resp.read()
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Office COM server error HTTP {exc.code} ({src.name}): {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"Cannot reach Windows Office COM server at {com_url} ({exc.reason}). "
            "Start it on Windows via: python src/backend/office_com_server.py"
        ) from exc

    if not pdf_bytes.startswith(b"%PDF"):
        raise RuntimeError(f"Office COM server returned non-PDF response for {src.name}")
    dst.write_bytes(pdf_bytes)
    return dst
