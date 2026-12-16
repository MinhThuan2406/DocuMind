from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Literal, TypedDict


class Finding(TypedDict):
    code: str
    severity: Literal["error", "warning"]
    message: str
    field: str
    block_id: str | None
    page_no: int | None


@dataclass
class Location:
    findings: list[Finding]
    path: str = ""
    block_id: str | None = None
    page_no: int | None = None

    def add(
        self,
        code: str,
        field: str,
        message: str,
        severity: Literal["warning", "error"] = "error",
    ) -> None:
        self.findings.append(
            {
                "code": code,
                "severity": severity,
                "message": message,
                "field": f"{self.path}.{field}" if self.path else field,
                "block_id": self.block_id,
                "page_no": self.page_no,
            }
        )


def summarize(findings: list[Finding]) -> dict:
    errors = sum(f["severity"] == "error" for f in findings)
    return {
        "status": "error" if errors else "warning" if findings else "ok",
        "error_count": errors,
        "warning_count": len(findings) - errors,
        "by_code": dict(Counter(f["code"] for f in findings)),
    }
