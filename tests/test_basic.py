"""Small tests for the flat pipeline helpers."""

from chunking import split_text
from extract import _table_to_markdown, page_to_text, summarize


def test_split_short_text():
    assert split_text("") == []
    assert split_text("   ") == []
    assert split_text("hello world") == ["hello world"]


def test_split_long_text():
    text = ("This is a sentence. " * 200).strip()
    chunks = split_text(text, chunk_size=200, chunk_overlap=20)
    assert len(chunks) > 1
    assert all(len(c) <= 260 for c in chunks)


def test_table_to_markdown():
    table = [["Name", "Value"], ["Assets", "14.9"], ["Banks", "8"]]
    markdown = _table_to_markdown(table)
    assert "| Name | Value |" in markdown
    assert "| Assets | 14.9 |" in markdown
    assert "|---|---|" in markdown


def test_page_to_text_merges_everything():
    page = {
        "text": "Body text",
        "tables": [{"markdown": "| A | B |"}],
        "image_descriptions": [{"image": "x.png", "description": "A chart"}],
    }
    merged = page_to_text(page)
    assert "Body text" in merged
    assert "| A | B |" in merged
    assert "A chart" in merged


def test_summarize():
    pages = [
        {"has_text": True, "tables": [], "images": [], "image_descriptions": []},
        {"has_text": False, "ocr_applied": True, "tables": [1], "images": [1], "image_descriptions": []},
    ]
    stats = summarize(pages)
    assert stats["pages"] == 2
    assert stats["pages_with_text"] == 1
    assert stats["ocr_pages"] == 1
    assert stats["tables"] == 1
    assert stats["images"] == 1
