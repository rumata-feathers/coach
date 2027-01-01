"""Files people add: read what has text, and say why when it has none."""

from __future__ import annotations

import io
import zipfile

import pytest
from pypdf import PdfWriter

from career_coach.intake.extract import MAX_BYTES, UnreadableFileError, text_from

_LINE = "Kitchen porter at a cafe in Leeds, trained six new starters on the till"
_W = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'


def _pdf(line: str) -> bytes:
    """A one-page PDF with ``line`` on it, written by hand so no library is needed."""
    stream = f"BT /F1 12 Tf 40 700 Td ({line}) Tj ET".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n%s\nendstream" % (len(stream), stream),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = b"%PDF-1.4\n"
    offsets = []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (number, body)
    table = b"".join(b"%010d 00000 n \n" % o for o in offsets)
    return out + (
        b"xref\n0 6\n0000000000 65535 f \n%strailer\n<< /Size 6 /Root 1 0 R >>\n"
        b"startxref\n%d\n%%%%EOF" % (table, len(out))
    )


def _word(body: str) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("word/document.xml", body)
    return buffer.getvalue()


def _locked() -> bytes:
    writer = PdfWriter()
    writer.add_blank_page(200, 200)
    writer.encrypt("secret")
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def _blank() -> bytes:
    writer = PdfWriter()
    writer.add_blank_page(200, 200)
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


@pytest.mark.parametrize(
    "data",
    [
        _pdf(_LINE),
        _word(f"<w:document {_W}><w:p><w:r><w:t>{_LINE}</w:t></w:r></w:p></w:document>"),
        _LINE.encode(),
    ],
)
def test_text_comes_out(data: bytes) -> None:
    assert "trained six new starters" in text_from(data)


@pytest.mark.parametrize(
    ("data", "reason"),
    [
        (b"x" * (MAX_BYTES + 1), "too_big"),
        (_locked(), "locked"),
        (_blank(), "no_text"),
        (b"%PDF-1.7 broken", "no_text"),
        (b"", "no_text"),
        (b"\x89PNG\r\n\x1a\n\x00\x00\x00", "unsupported"),
        (b"PK\x03\x04 not really a zip", "unsupported"),
        (_word('<!DOCTYPE a [<!ENTITY b "c">]><a>&b;</a>'), "unsupported"),
    ],
)
def test_the_reason_is_named(data: bytes, reason: str) -> None:
    with pytest.raises(UnreadableFileError) as caught:
        text_from(data)
    assert caught.value.reason == reason
