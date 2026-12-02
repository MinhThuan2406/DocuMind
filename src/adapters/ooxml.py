from __future__ import annotations

import posixpath
import shutil
from collections.abc import Iterator, Mapping
from pathlib import Path
from urllib.parse import unquote
from zipfile import BadZipFile, ZipFile

from lxml import etree

NS = {
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "c": "http://schemas.openxmlformats.org/drawingml/2006/chart",
    "dgm": "http://schemas.openxmlformats.org/drawingml/2006/diagram",
    "mc": "http://schemas.openxmlformats.org/markup-compatibility/2006",
    "p": "http://schemas.openxmlformats.org/presentationml/2006/main",
    "pr": "http://schemas.openxmlformats.org/package/2006/relationships",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    "v": "urn:schemas-microsoft-com:vml",
    "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
    "wp": "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing",
    "wps": "http://schemas.microsoft.com/office/word/2010/wordprocessingShape",
    "x": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
    "xdr": "http://schemas.openxmlformats.org/drawingml/2006/spreadsheetDrawing",
}
OFFICE_PARTS = {
    "docx": ("word/document.xml", "w:document"),
    "pptx": ("ppt/presentation.xml", "p:presentation"),
    "xlsx": ("xl/workbook.xml", "x:workbook"),
}


class DocumentCorruptedError(ValueError):
    pass


class DocumentEncryptedError(ValueError):
    pass


def qname(name: str) -> str:
    prefix, local = name.split(":", 1)
    return f"{{{NS[prefix]}}}{local}"


def xpath(node: etree._Element, query: str, **variables):
    return node.xpath(query, namespaces=NS, **variables)


def xml_part(package: ZipFile, name: str) -> etree._Element:
    try:
        entry = package.getinfo(name)
        if entry.flag_bits & 1:
            raise DocumentEncryptedError(f"Encrypted Office part: {name}")
        parser = etree.XMLParser(resolve_entities=False, no_network=True)
        return etree.fromstring(package.read(entry), parser=parser)
    except (KeyError, BadZipFile, etree.XMLSyntaxError) as error:
        raise DocumentCorruptedError(
            f"Invalid or missing Office part: {name}"
        ) from error


def related_parts(package: ZipFile, part: str) -> dict[str, tuple[str, str]]:
    folder, name = posixpath.split(part)
    rels = posixpath.join(folder, "_rels", f"{name}.rels")
    if rels not in package.namelist():
        return {}
    result = {}
    for node in xpath(xml_part(package, rels), "./pr:Relationship"):
        if node.get("TargetMode") == "External":
            continue
        target = unquote(node.get("Target", ""))
        absolute = posixpath.normpath(posixpath.join(folder, target)).lstrip("/")
        if absolute.startswith("../") or not target:
            raise DocumentCorruptedError(f"Invalid relationship in {rels}")
        result[node.get("Id")] = (node.get("Type", "").rsplit("/", 1)[-1], absolute)
    return result


def required_targets(
    package: ZipFile, part: str, query: str
) -> Iterator[tuple[etree._Element, str]]:
    relationships = related_parts(package, part)
    for node in xpath(xml_part(package, part), query):
        reference = node.get(qname("r:id"))
        if reference not in relationships:
            raise DocumentCorruptedError(
                f"Missing relationship {reference!r} in {part}"
            )
        yield node, relationships[reference][1]


def select_alternate_content(root: etree._Element) -> None:
    for alternate in reversed(xpath(root, ".//mc:AlternateContent")):
        parent = alternate.getparent()
        selected = next(iter(xpath(alternate, "./mc:Choice[*][1]")), None)
        if selected is None:
            selected = alternate.find(qname("mc:Fallback"))
        for child in list(selected) if selected is not None else ():
            alternate.addprevious(child)
        parent.remove(alternate)


def office_format(path: Path) -> str:
    doc_type = path.suffix.lower()[1:]
    if doc_type not in {"pdf", *OFFICE_PARTS}:
        raise ValueError(f"Unsupported document extension: {path.suffix}")
    with path.open("rb") as stream:
        header = stream.read(8)
        if doc_type == "pdf" and header.startswith(b"%PDF-"):
            return doc_type
        if doc_type in OFFICE_PARTS and header == b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1":
            markers = {
                name.encode("utf-16-le")
                for name in ("EncryptedPackage", "EncryptionInfo")
            }
            tail = b""
            while markers and (block := stream.read(65536)):
                data = tail + block
                markers = {marker for marker in markers if marker not in data}
                tail = data[-48:]
            if not markers:
                raise DocumentEncryptedError(
                    f"Office document is an encrypted compound package: {path.name}"
                )
    if doc_type == "pdf" or not header.startswith(b"PK\x03\x04"):
        raise DocumentCorruptedError(
            f"Signature does not match .{doc_type}: {path.name}"
        )
    try:
        with ZipFile(path) as package:
            if any(info.flag_bits & 1 for info in package.infolist()):
                raise DocumentEncryptedError(f"Encrypted Office archive: {path.name}")
            xml_part(package, "[Content_Types].xml")
            part, tag = OFFICE_PARTS[doc_type]
            if xml_part(package, part).tag != qname(tag):
                raise DocumentCorruptedError(
                    f"Invalid .{doc_type} document root: {path.name}"
                )
    except BadZipFile as error:
        raise DocumentCorruptedError(f"Invalid Office archive: {path.name}") from error
    return doc_type


def rewrite_package(
    source: ZipFile, output: Path, replacements: Mapping[str, etree._Element]
) -> None:
    with ZipFile(output, "w") as copy:
        for entry in source.infolist():
            node = replacements.get(entry.filename)
            if node is not None:
                copy.writestr(
                    entry, etree.tostring(node, encoding="UTF-8", xml_declaration=True)
                )
            else:
                with (
                    source.open(entry) as original,
                    copy.open(entry, "w") as destination,
                ):
                    shutil.copyfileobj(original, destination)
