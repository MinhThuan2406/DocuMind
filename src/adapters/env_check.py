from __future__ import annotations

import argparse
import importlib
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

_JAPANESE_FAMILY = re.compile(
    r"Meiryo|Noto Sans CJK JP|Noto Serif CJK JP|IPA(?:ex)?(?:Gothic|Mincho)|Yu Gothic|Yu Mincho|MS Gothic|Hiragino",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Check:
    name: str
    available: bool
    detail: str


def find_soffice(executable: str | Path | None = None) -> str | None:
    found = shutil.which(str(executable) if executable is not None else "soffice")
    if found or executable is not None:
        return found
    candidates = [
        Path(os.environ[key]) / "LibreOffice" / "program" / "soffice.exe"
        for key in ("ProgramFiles", "ProgramW6432", "ProgramFiles(x86)")
        if key in os.environ
    ]
    candidates.append(Path("/Applications/LibreOffice.app/Contents/MacOS/soffice"))
    return next((str(path) for path in candidates if path.is_file()), None)


def _windows_fonts() -> set[str]:
    import winreg

    result = set()
    for hive in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
        try:
            with winreg.OpenKey(
                hive, r"SOFTWARE\Microsoft\Windows NT\CurrentVersion\Fonts"
            ) as key:
                for index in range(winreg.QueryInfoKey(key)[1]):
                    name, _, _ = winreg.EnumValue(key, index)
                    if match := _JAPANESE_FAMILY.search(name):
                        result.add(match[0])
        except OSError:
            continue
    return result


def _japanese_fonts() -> list[str]:
    if os.name == "nt":
        return sorted(_windows_fonts())
    fc_list = shutil.which("fc-list")
    if fc_list is not None:
        try:
            result = subprocess.run(
                [fc_list, ":lang=ja", "--format=%{family}\n"],
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                timeout=5,
                check=True,
            )
            return sorted(
                {
                    family.split(",")[0]
                    for family in result.stdout.splitlines()
                    if family.strip()
                }
            )
        except (OSError, subprocess.SubprocessError):
            pass
    directories = (
        Path("/System/Library/Fonts"),
        Path("/Library/Fonts"),
        Path.home() / "Library/Fonts",
    )
    return sorted(
        {
            match[0]
            for directory in directories
            for path in directory.glob("*")
            if (match := _JAPANESE_FAMILY.search(path.stem))
        }
    )


def _paddle_layout() -> Check:
    try:
        importlib.import_module("paddleocr")
    except (ImportError, OSError) as error:
        return Check(
            "PaddleOCR layout",
            False,
            f"Cannot load the PP-DocLayout detector. Install paddlepaddle and paddleocr ({error}).",
        )
    return Check("PaddleOCR layout", True, "PP-DocLayout detector import succeeded")


def check_environment(
    soffice: str | Path | None = None, *, vlm: bool = False
) -> tuple[Check, ...]:
    try:
        importlib.import_module("docling.document_converter")
    except (ImportError, OSError) as error:
        docling = Check(
            "Docling",
            False,
            f"Cannot load the Office backend. Install the docling group ({error}).",
        )
    else:
        docling = Check("Docling", True, "Office backend import succeeded")
    program = find_soffice(soffice)
    if program is not None:
        try:
            probe = subprocess.run(
                [program, "--version"],
                capture_output=True,
                text=True,
                errors="replace",
                timeout=5,
                check=True,
            )
            libreoffice = Check("LibreOffice", True, probe.stdout.strip() or program)
        except (OSError, subprocess.SubprocessError) as error:
            libreoffice = Check("LibreOffice", False, f"soffice probe failed ({error})")
    else:
        libreoffice = Check("LibreOffice", False, "soffice was not found")
    fonts = _japanese_fonts()
    font_check = Check(
        "Japanese fonts", bool(fonts), ", ".join(fonts) or "No Japanese CJK font found"
    )
    checks = (docling, libreoffice, font_check)
    return (*checks, _paddle_layout()) if vlm else checks


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Check Office parsing, rendering and VLM dependencies."
    )
    parser.add_argument(
        "--soffice", type=Path, help="Path to LibreOffice's soffice executable"
    )
    parser.add_argument(
        "--vlm", action="store_true", help="Also check the PDF VLM layout detector"
    )
    args = parser.parse_args()
    checks = check_environment(args.soffice, vlm=args.vlm)
    for check in checks:
        state = "OK" if check.available else "MISSING"
        print(f"{state} {check.name}: {check.detail}")
    if not all(check.available for check in checks):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
