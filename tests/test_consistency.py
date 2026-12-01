from __future__ import annotations

from src.consistency import ConsistencyEngine
from src.models.ir import Element, SourceRef, Table, TableCell, UnifiedDocumentIR


def test_consistency_unit_normalization_matches_equivalent_values():
    doc_a = UnifiedDocumentIR(
        doc_id="spec_a",
        doc_type="docx",
        source_file="spec_a.docx",
        elements=[
            Element(
                id="e1",
                type="paragraph",
                reading_order=1,
                text="Max Latency: 15 mins",
                source_ref=SourceRef(file="spec_a.docx", paragraph_idx=1),
            )
        ],
    )
    doc_b = UnifiedDocumentIR(
        doc_id="spec_b",
        doc_type="pdf",
        source_file="spec_b.pdf",
        elements=[
            Element(
                id="e2",
                type="text",
                reading_order=1,
                page=2,
                text="Max Latency: 900 s",
                source_ref=SourceRef(file="spec_b.pdf", page=2),
            )
        ],
    )
    findings = ConsistencyEngine().analyze([doc_a, doc_b])
    assert findings == []


def test_consistency_detects_unit_mismatch_and_label_conflict():
    doc_a = UnifiedDocumentIR(
        doc_id="sla",
        doc_type="docx",
        source_file="sla.docx",
        elements=[
            Element(
                id="e1",
                type="paragraph",
                reading_order=1,
                text="Response Time: 15 mins\nRelease Status: Approved",
                source_ref=SourceRef(file="sla.docx", paragraph_idx=1),
            )
        ],
    )
    doc_b = UnifiedDocumentIR(
        doc_id="deck",
        doc_type="pptx",
        source_file="deck.pptx",
        elements=[
            Element(
                id="e2",
                type="shape",
                reading_order=1,
                page=3,
                text="Response Time: 1800 s\nRelease Status: Draft",
                source_ref=SourceRef(file="deck.pptx", slide=3),
            )
        ],
    )
    findings = ConsistencyEngine().analyze([doc_a, doc_b])
    types = {f.type for f in findings}
    assert "unit_mismatch" in types
    assert "label_conflict" in types
    for f in findings:
        assert len(f.evidence) == 2


def test_consistency_ignores_deprecated_strikethrough_elements():
    ir_docx = UnifiedDocumentIR(
        doc_id="deprecated_spec",
        doc_type="docx",
        source_file="deprecated_spec.docx",
        elements=[
            Element(
                id="e1",
                type="paragraph",
                reading_order=1,
                text="Supply Voltage: 110 V",
                source_ref=SourceRef(file="deprecated_spec.docx", paragraph_idx=1),
                metadata={"deprecated": True, "has_strikethrough": True},
            ),
            Element(
                id="e2",
                type="paragraph",
                reading_order=2,
                text="Supply Voltage: 220 V",
                source_ref=SourceRef(file="deprecated_spec.docx", paragraph_idx=2),
            ),
        ],
    )

    ir_other = UnifiedDocumentIR(
        doc_id="other",
        doc_type="xlsx",
        source_file="other.xlsx",
        tables=[
            Table(
                id="tbl_1",
                num_rows=2,
                num_cols=2,
                cells=[
                    TableCell(row=1, col=1, text="Parameter", is_header=True),
                    TableCell(row=1, col=2, text="Value", is_header=True),
                    TableCell(row=2, col=1, text="Supply Voltage"),
                    TableCell(row=2, col=2, text="220 V"),
                ],
                source_ref=SourceRef(file="other.xlsx", sheet="Sheet1"),
            )
        ],
    )

    # Deprecated 110 V is ignored; 220 V matches other.xlsx table
    findings = ConsistencyEngine().analyze([ir_docx, ir_other])
    assert findings == []


def test_consistency_bilingual_en_jp_and_memory_units():
    ir_en = UnifiedDocumentIR(
        doc_id="spec_en",
        doc_type="pdf",
        source_file="spec_en.pdf",
        elements=[
            Element(
                id="e1",
                type="paragraph",
                reading_order=1,
                text="Supply Voltage: 220 V\nBuffer Memory: 2 GB",
                source_ref=SourceRef(file="spec_en.pdf", page=1),
            )
        ],
    )
    ir_jp = UnifiedDocumentIR(
        doc_id="spec_jp",
        doc_type="pdf",
        source_file="spec_jp.pdf",
        elements=[
            Element(
                id="e1",
                type="paragraph",
                reading_order=1,
                text="供給電圧：240 V\nバッファメモリ：2048 MB",
                source_ref=SourceRef(file="spec_jp.pdf", page=1),
            )
        ],
    )

    findings = ConsistencyEngine().analyze([ir_en, ir_jp])
    by_entity = {f.entity: f for f in findings}
    assert set(by_entity.keys()) == {"supply_voltage"}
    assert by_entity["supply_voltage"].type == "numeric_mismatch"
    assert "buffer_memory" not in by_entity
