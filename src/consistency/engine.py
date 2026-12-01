from __future__ import annotations

from collections import defaultdict

from src.consistency.models import ExtractedFact
from src.consistency.normalizer import extract_facts
from src.models.ir import Finding, UnifiedDocumentIR


def _token_jaccard(a: str, b: str) -> float:
    ta = set(a.replace(".", "_").split("_")) - {""}
    tb = set(b.replace(".", "_").split("_")) - {""}
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


class ConsistencyEngine:
    """
    L1-L5 Cross-Document Consistency Engine:
      L1 Extract -> L2 Normalize -> L3 Align -> L4 Compare -> L5 Verify.
    """

    def __init__(self, numeric_rel_tol: float = 1e-4, jaccard_threshold: float = 0.65) -> None:
        self.numeric_rel_tol = numeric_rel_tol
        self.jaccard_threshold = jaccard_threshold

    def analyze(self, documents: list[UnifiedDocumentIR]) -> list[Finding]:
        if not documents:
            return []

        # L1 + L2: Extract & Normalize facts per document
        all_facts: list[ExtractedFact] = []
        for doc in documents:
            all_facts.extend(extract_facts(doc))

        # L3: Align facts across distinct files by (entity, attribute, kind)
        # with token-Jaccard merge for near-matching entity keys
        clusters: list[tuple[str, str, str, list[ExtractedFact]]] = []
        exact_idx: dict[tuple[str, str, str], int] = {}

        for fact in all_facts:
            if fact.deprecated or fact.kind == "chart_ref":
                continue

            key = (fact.entity, fact.attribute, fact.kind)
            if key in exact_idx:
                clusters[exact_idx[key]][3].append(fact)
                continue

            matched_idx: int | None = None
            best_sim = 0.0
            for idx, (c_ent, c_attr, c_kind, _) in enumerate(clusters):
                if c_attr != fact.attribute or c_kind != fact.kind:
                    continue
                sim = _token_jaccard(c_ent, fact.entity)
                if sim >= self.jaccard_threshold and sim > best_sim:
                    best_sim = sim
                    matched_idx = idx

            if matched_idx is not None:
                clusters[matched_idx][3].append(fact)
            else:
                exact_idx[key] = len(clusters)
                clusters.append((fact.entity, fact.attribute, fact.kind, [fact]))

        findings: list[Finding] = []
        counter = 0

        # L4 + L5: Compare & Verify
        for entity, attr, kind, group in clusters:
            by_file: dict[str, ExtractedFact] = defaultdict()
            for fact in group:
                if fact.file not in by_file:
                    by_file[fact.file] = fact

            if len(by_file) < 2:
                continue

            distinct_facts = list(by_file.values())

            if kind == "numeric":
                canon_vals = [float(f.canonical_value) for f in distinct_facts]
                min_v, max_v = min(canon_vals), max(canon_vals)
                denom = max(abs(min_v), abs(max_v), 1.0)
                if abs(max_v - min_v) / denom <= self.numeric_rel_tol:
                    continue

                raw_units = {f.normalized.unit for f in distinct_facts}
                conflict_type = "unit_mismatch" if len(raw_units) > 1 else "numeric_mismatch"
                counter += 1
                findings.append(
                    Finding(
                        finding_id=f"fnd_{counter:03d}",
                        type=conflict_type,
                        description=(
                            f"Conflicting values for '{entity}' ({attr}): "
                            + " vs ".join(f"{f.raw_value} ({f.file})" for f in distinct_facts[:3])
                        ),
                        severity="high",
                        status="open",
                        confidence=0.92,
                        entity=entity,
                        evidence=[f.evidence for f in distinct_facts[:4]],
                    )
                )

            elif kind == "label":
                labels = {str(f.canonical_value) for f in distinct_facts}
                if len(labels) <= 1:
                    continue

                counter += 1
                findings.append(
                    Finding(
                        finding_id=f"fnd_{counter:03d}",
                        type="label_conflict",
                        description=(
                            f"Conflicting labels for '{entity}': "
                            + " vs ".join(f"'{f.raw_value}' ({f.file})" for f in distinct_facts[:3])
                        ),
                        severity="medium",
                        status="open",
                        confidence=0.84,
                        entity=entity,
                        evidence=[f.evidence for f in distinct_facts[:4]],
                    )
                )

        return findings
