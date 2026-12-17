"""Convert supported Office linear math notation to LaTeX."""

import re
import unicodedata

_SYMBOLS = {
    "−": "-", "·": r"\cdot ", "½": r"\frac{1}{2}", "∫": r"\int ", "∞": r"\infty ",
    "Σ": r"\sum ", "α": r"\alpha ", "λ": r"\lambda ", "μ": r"\mu ", "π": r"\pi ",
    "ρ": r"\rho ", "σ": r"\sigma ", "ω": r"\omega ", "|": r"\mid ",
}
_SUB = "₀₁₂₃₄₅₆₇₈₉ᵢₖₙₚₜ₌₊₋"
_SUP = "⁰¹²³⁴⁵⁶⁷⁸⁹ᴺᵀ⁺⁻"
_TOKEN = re.compile(
    rf"[{_SUB}]+|[{_SUP}]+|_[A-Za-z0-9]+(?:_[A-Za-z0-9]+)*|"
    r"\b(?:log|cos|sin|tan|ln)\b|[A-Za-z0-9]+|."
)


def linear_latex(text: str) -> str | None:
    if "\n" in text.strip():
        return None
    tokens = iter(_TOKEN.findall(text.strip()))

    def expression(nested: bool = False) -> str:
        parts = []
        for token in tokens:
            if token == ")":
                if not nested:
                    raise ValueError
                return "".join(parts)
            if token in {"√", "^"}:
                arg = next(tokens)
                if arg == "(":
                    value = expression(True)
                elif len(arg) == 1 and (arg.isalnum() or arg in _SYMBOLS):
                    value = _SYMBOLS.get(arg, arg)
                else:
                    raise ValueError
                parts.append((r"\sqrt" if token == "√" else "^") + "{" + value.strip() + "}")
            elif token == "(":
                parts.append("(" + expression(True) + ")")
            elif token.startswith("_") and len(token) > 1:
                parts.append("_{" + token[1:].replace("_", r"\_") + "}")
            elif token[0] in _SUB + _SUP:
                marker = "_" if token[0] in _SUB else "^"
                value = unicodedata.normalize("NFKC", token).replace("−", "-")
                parts.append(marker + "{" + value + "}")
            elif token in {"log", "sin", "cos", "tan", "ln"}:
                parts.append("\\" + token + " ")
            elif token in _SYMBOLS:
                parts.append(_SYMBOLS[token])
            elif token.isascii() and (token.isalnum() or token in " +-=/.,"):
                parts.append(token)
            else:
                raise ValueError
        if nested:
            raise ValueError
        return "".join(parts)

    try:
        latex = expression()
    except (ValueError, StopIteration, RecursionError):
        return None
    latex = re.sub(r"\s+([_^])", r"\1", latex)
    latex = re.sub(r"_\{([^{}]+)\}_\{([^{}]+)\}", r"_{\1\\_\2}", latex)
    return re.sub(r" +", " ", latex).strip() or None
