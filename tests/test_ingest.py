import pytest

from app.ingest import load_policies, parse_policy

SAMPLE = """# Sample Travel Policy

Some introductory text.

## 1. Booking

Book early.

### 1.1 Flights

- Economy class only.

## 2. Hotels

- Maximum: **NGN 100 per night**.

## 10. Contacts

Ask for help, 1–2 days' notice.
"""


def test_finds_each_top_level_section():
    chunks = parse_policy("sample", SAMPLE)
    assert [(c.section, c.heading) for c in chunks] == [
        ("1", "Booking"),
        ("2", "Hotels"),
        ("10", "Contacts"),
    ]


def test_keeps_document_details():
    for chunk in parse_policy("sample", SAMPLE):
        assert chunk.doc_id == "sample"
        assert chunk.doc_title == "Sample Travel Policy"


def test_subsections_stay_in_their_parent():
    booking = parse_policy("sample", SAMPLE)[0]
    assert "### 1.1 Flights" in booking.text
    assert "Economy class only." in booking.text
    assert "NGN 100" not in booking.text


def test_text_is_copied_exactly():
    hotels = parse_policy("sample", SAMPLE)[1]
    assert hotels.text == "- Maximum: **NGN 100 per night**."


def test_load_reads_files_in_name_order(tmp_path):
    (tmp_path / "02_b.md").write_text(SAMPLE, encoding="utf-8")
    (tmp_path / "01_a.md").write_text(SAMPLE, encoding="utf-8")
    chunks = load_policies(tmp_path)
    assert [c.doc_id for c in chunks] == ["01_a"] * 3 + ["02_b"] * 3
    assert "1–2 days" in chunks[2].text


def test_load_fails_loudly_when_empty(tmp_path):
    with pytest.raises(ValueError):
        load_policies(tmp_path)
