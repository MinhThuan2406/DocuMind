"""LaTeX sanitization helpers for KaTeX-safe formula rendering."""

from __future__ import annotations

import re

_FULLWIDTH_MATH_TABLE = str.maketrans({
    "；": ";",
    "，": ",",
    "：": ":",
    "（": "(",
    "）": ")",
    "＋": "+",
    "－": "-",
    "＝": "=",
    "\u3000": " ",
})

_DELIM_ATOM = (
    r"(?:\\(?:[{}|]|(?:l|r)?(?:angle|floor|ceil|vert|Vert)"
    r"|backslash|[Uu]p(?:down)?arrow|[Dd]ownarrow)|[()\[\]|./<>])"
)
_DELIM_CMD_RE = re.compile(
    rf"(?P<cmd>\\(?:left|right|(?:[bB]ig{{1,2}}[lr])))(?P<ws>\s*)(?P<delim>{_DELIM_ATOM})"
)


def _balance_delimiters(latex: str) -> str:
    """Repair mismatched `\\left`/`\\right` and `\\bigl`/`\\right` delimiter pairs for KaTeX."""
    stack: list[tuple[str, str]] = []
    out: list[str] = []
    last_idx = 0

    for m in _DELIM_CMD_RE.finditer(latex):
        out.append(latex[last_idx : m.start()])
        last_idx = m.end()

        cmd = m.group("cmd")
        ws = m.group("ws")
        delim = m.group("delim")

        if cmd == r"\left":
            stack.append(("left", cmd))
            out.append(f"{cmd}{ws}{delim}")
        elif cmd.endswith("l"):
            stack.append(("big", cmd))
            out.append(f"{cmd}{ws}{delim}")
        elif cmd.endswith("r") and cmd != r"\right":
            if stack and stack[-1][0] == "big":
                stack.pop()
            out.append(f"{cmd}{ws}{delim}")
        else:  # \right
            if stack and stack[-1][0] == "left":
                stack.pop()
                out.append(f"{cmd}{ws}{delim}")
            elif stack and stack[-1][0] == "big":
                _, open_cmd = stack.pop()
                close_cmd = open_cmd[:-1] + "r"
                out.append(f"{close_cmd}{ws}{delim}")
            else:
                out.append("" if delim == "." else delim)

    out.append(latex[last_idx:])
    unclosed_left = sum(1 for kind, _ in stack if kind == "left")
    if unclosed_left:
        out.append(r"\right." * unclosed_left)
    return "".join(out)


_STRIKE_MATH_RE = re.compile(r"~~(.+?)~~", re.DOTALL)
_EQUATION_ENV_RE = re.compile(r"\\(?:begin|end)\{equation\*?\}")
_ALIGN_ENV_RE = re.compile(r"\\(begin|end)\{align\*?\}")
_GATHER_ENV_RE = re.compile(r"\\(begin|end)\{gather\*?\}")
_ARG_OP_RE = re.compile(
    r"(?:\\(?:mathrm|operatorname\*?)\s*\{\s*arg\s*\\?,?\s*(max|min)\s*\}"
    r"|\\arg\s*\\?(max|min)(?![A-Za-z])"
    r"|(?<![A-Za-z\\])arg\s*(max|min)(?![A-Za-z]))"
)


def sanitize_latex(raw: str) -> str:
    """Normalize OCR-extracted LaTeX so KaTeX renders cleanly without syntax errors."""
    s = (raw or "").strip().strip("$").strip()
    if not s:
        return ""
    s = re.sub(r"\\label\{[^}]*\}", "", s)
    s = s.translate(_FULLWIDTH_MATH_TABLE)
    s = _EQUATION_ENV_RE.sub("", s)
    s = _ALIGN_ENV_RE.sub(r"\\\1{aligned}", s)
    s = _GATHER_ENV_RE.sub(r"\\\1{gathered}", s)
    s = re.sub(r"\\mathscr(?![A-Za-z])", r"\\mathcal", s)
    s = re.sub(r"\{\\cal\s+([A-Za-z]+)\}", r"\\mathcal{\1}", s)
    s = re.sub(r"\\cal\s+([A-Za-z])", r"\\mathcal{\1}", s)
    s = _ARG_OP_RE.sub(lambda m: r"\operatorname*{arg\," + (m.group(1) or m.group(2) or m.group(3)) + "}", s)
    s = re.sub(r"\s*([_^])\s+\{", r"\1{", s)
    s = re.sub(r"\\_\{", "_{", s)
    s = _balance_delimiters(s)
    s = _STRIKE_MATH_RE.sub(lambda m: r"\xcancel{" + m.group(1).strip() + "}", s)
    return s.strip()

