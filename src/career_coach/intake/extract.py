"""Plain text from a file a person adds, or a reason it cannot be read.

Nothing is written to disk and the bytes are dropped once the text is out. Limits on
size and pages keep a hostile file from tying up the server.
"""

from __future__ import annotations

import io
import re
import zipfile
from xml.etree import ElementTree

from pypdf import PdfReader

MAX_BYTES = 4_000_000  # the host refuses bodies over 4.5 MB
MAX_CHARS = 20_000
_MAX_PAGES = 15
_MAX_XML = 8_000_000  # unpacked; a tiny zip can hold gigabytes
_MIN_LETTERS = 40  # a scan gives a few stray characters at most
_WORD = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


class UnreadableFileError(Exception):
    """The file holds no text we can use. ``reason`` is a key, not a message."""

    def __init__(self, reason: str) -> None:
        """Keep ``reason``: too_big, locked, no_text or unsupported."""
        super().__init__(reason)
        self.reason = reason


def text_from(data: bytes) -> str:
    """The text of a PDF, a Word file or plain text, told apart by its content.

    Raises:
        UnreadableFileError: When there is nothing readable in it.
    """
    if len(data) > MAX_BYTES:
        raise UnreadableFileError("too_big")
    if data.lstrip()[:5] == b"%PDF-":
        text = _from_pdf(data)
    elif data[:4] == b"PK\x03\x04":
        text = _from_word(data)
    else:
        text = _from_plain(data)
    text = re.sub(r"[ \t\xa0]+", " ", text)
    text = re.sub(r"\s*\n\s*", "\n", text).strip()
    if sum(c.isalpha() for c in text) < _MIN_LETTERS:
        raise UnreadableFileError("no_text")
    return text[:MAX_CHARS]


def _from_pdf(data: bytes) -> str:
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise UnreadableFileError("locked")
        return "\n".join(page.extract_text() for page in reader.pages[:_MAX_PAGES])
    except UnreadableFileError:
        raise
    except Exception as exc:  # pypdf raises many kinds on a broken file
        raise UnreadableFileError("no_text") from exc


def _from_word(data: bytes) -> str:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            if archive.getinfo("word/document.xml").file_size > _MAX_XML:
                raise UnreadableFileError("too_big")
            xml = archive.read("word/document.xml")
    except (KeyError, zipfile.BadZipFile) as exc:
        raise UnreadableFileError("unsupported") from exc
    if b"<!DOCTYPE" in xml or b"<!ENTITY" in xml:
        raise UnreadableFileError("unsupported")
    try:
        root = ElementTree.fromstring(xml)
    except ElementTree.ParseError as exc:
        raise UnreadableFileError("no_text") from exc
    return "\n".join(
        "".join(node.text or "" for node in paragraph.iter(f"{_WORD}t"))
        for paragraph in root.iter(f"{_WORD}p")
    )


def _from_plain(data: bytes) -> str:
    if b"\x00" in data[:2000]:
        raise UnreadableFileError("unsupported")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise UnreadableFileError("unsupported") from exc
