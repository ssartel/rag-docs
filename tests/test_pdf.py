from io import BytesIO
from pathlib import Path

import pytest
from pypdf import PdfWriter

from rag_docs.ingestion.errors import DocumentLoadError
from rag_docs.ingestion.models import Section
from rag_docs.ingestion.pdf import parse_pdf

FIXTURE = Path(__file__).parent / "fixtures" / "multi-page.pdf"


def make_pdf(*pages: list[str]) -> bytes:
    """Build a minimal PDF in memory: one list of text lines per page, "" for a blank line.

    Lets every test state its own input next to its assertions instead of adding fixtures.
    """
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "",  # page tree, filled in below once the page object numbers are known
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    page_refs = []
    for lines in pages:
        escaped = (
            line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)") for line in lines
        )
        stream = "BT /F1 11 Tf 15 TL 72 770 Td " + " ".join(f"({x}) Tj T*" for x in escaped) + " ET"
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {len(objects)} 0 R >>"
        )
        page_refs.append(f"{len(objects)} 0 R")
    objects[1] = f"<< /Type /Pages /Kids [{' '.join(page_refs)}] /Count {len(pages)} >>"

    body = "%PDF-1.4\n"
    offsets = []
    for number, content in enumerate(objects, start=1):
        offsets.append(len(body))
        body += f"{number} 0 obj\n{content}\nendobj\n"
    xref = f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n"
    xref += "".join(f"{offset:010} 00000 n \n" for offset in offsets)
    trailer = f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{len(body)}\n%%EOF"
    return (body + xref + trailer).encode("latin-1")


def test_fixture_sections_have_page_numbers_and_whole_sentences() -> None:
    sections = parse_pdf(FIXTURE.read_bytes())

    assert sections == (
        Section(
            heading_path=(),
            page=1,
            text=(
                "Security Training Summary\n\n"
                "Acme Software (a fictional company used for this demo) requires every new"
                " employee to complete the security training during the first month."
                " The training takes about two hours and ends with a short quiz.\n\n"
                "The passing score for the quiz is 80 percent. Employees who do not pass"
                " can retake the quiz after one week."
            ),
        ),
        Section(
            heading_path=(),
            page=2,
            text=(
                "Phishing emails often create a false sense of urgency. Never enter your"
                " password on a page that you opened from a link in an email. Forward"
                " suspicious emails to security@acme.example and delete them afterwards.\n\n"
                "The security team runs a phishing simulation every quarter."
            ),
        ),
        Section(
            heading_path=(),
            page=3,
            text=(
                "Clicking a simulated phishing link has no consequences, but the employee is"
                " asked to repeat the phishing module of the training within two weeks."
                " Results of the simulations are shared only as team totals, never per"
                " person.\n\n"
                "All employees repeat a shorter refresher training once a year, in"
                " September. The refresher takes about 30 minutes."
            ),
        ),
    )


def test_blank_pages_produce_no_sections() -> None:
    sections = parse_pdf(make_pdf(["First page."], [], ["Third page."]))

    assert [(s.page, s.text) for s in sections] == [(1, "First page."), (3, "Third page.")]


def test_tail_is_not_moved_over_a_blank_page() -> None:
    sections = parse_pdf(make_pdf(["Done. Not done"], [], ["Next page."]))

    assert [(s.page, s.text) for s in sections] == [(1, "Done. Not done"), (3, "Next page.")]


def test_page_without_sentence_end_keeps_its_text() -> None:
    sections = parse_pdf(make_pdf(["Name Amount", "Hotel 120"], ["Total 120."]))

    assert [(s.page, s.text) for s in sections] == [
        (1, "Name Amount Hotel 120"),
        (2, "Total 120."),
    ]


def test_last_page_keeps_its_tail() -> None:
    sections = parse_pdf(make_pdf(["First page."], ["Ends without a full stop"]))

    assert sections[-1] == Section(heading_path=(), text="Ends without a full stop", page=2)


@pytest.mark.parametrize(
    "ending",
    ['He said "yes."', "See the policy (section 4.)", "Really?", "Stop!"],
)
def test_closing_quotes_and_brackets_end_a_sentence(ending: str) -> None:
    sections = parse_pdf(make_pdf([f"Start. {ending}"], ["Next page."]))

    assert sections[0].text == f"Start. {ending}"


def test_dots_inside_numbers_and_addresses_do_not_end_a_sentence() -> None:
    sections = parse_pdf(make_pdf(["Done. The limit is 3.5 per", "acme.example"], ["user."]))

    assert [s.text for s in sections] == ["Done.", "The limit is 3.5 per acme.example user."]


def encrypted_fixture(user_password: str) -> bytes:
    writer = PdfWriter(clone_from=FIXTURE)
    writer.encrypt(
        user_password=user_password,
        owner_password="owner",  # noqa: S106 test-only password
        algorithm="AES-256",
    )
    buffer = BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def test_password_protected_pdf_is_rejected() -> None:
    with pytest.raises(DocumentLoadError, match="password"):
        parse_pdf(encrypted_fixture(user_password="secret"))  # noqa: S106 test-only password


def test_pdf_encrypted_without_user_password_is_read() -> None:
    # Only the owner password is set: the file opens for reading, as in PDF viewers.
    assert parse_pdf(encrypted_fixture(user_password="")) == parse_pdf(FIXTURE.read_bytes())


@pytest.mark.parametrize("data", [b"", b"plain text, not a PDF"])
def test_not_a_pdf_is_rejected(data: bytes) -> None:
    with pytest.raises(DocumentLoadError, match="not a readable PDF"):
        parse_pdf(data)
