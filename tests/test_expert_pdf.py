from __future__ import annotations

from pathlib import Path

import pytest

from src.expert_pdf import find_browser, markdown_to_html, md_to_pdf, render_html


def test_markdown_to_html_headings_lists_inline() -> None:
    text = "\n".join(
        [
            "# Заголовок",
            "",
            "Абзац с **жирным** и `кодом`.",
            "",
            "## Подраздел",
            "",
            "- первый пункт;",
            "- второй пункт",
            "  с продолжением;",
            "",
            "1. раз;",
            "2. два.",
            "",
            "Угловые скобки <b> не тег и амперсанд & тоже.",
        ]
    )
    html = markdown_to_html(text)
    assert "<h1>Заголовок</h1>" in html
    assert "<h2>Подраздел</h2>" in html
    assert "<strong>жирным</strong>" in html
    assert "<code>кодом</code>" in html
    assert html.count("<ul>") == 1 and html.count("</ul>") == 1
    assert html.count("<li>") == 4
    assert "с продолжением;" in html
    assert html.count("<ol>") == 1 and html.count("</ol>") == 1
    assert "&lt;b&gt;" in html and "&amp;" in html
    assert "<p>Абзац с" in html


def test_render_html_wraps_document_with_style_and_charset() -> None:
    document = render_html("# Т", title="Проверка", extra_css="body{color:#000;}")
    assert document.startswith("<!DOCTYPE html>")
    assert 'lang="ru"' in document
    assert '<meta charset="utf-8">' in document
    assert "<title>Проверка</title>" in document
    assert "@page" in document and "body{color:#000;}" in document
    assert "<h1>Т</h1>" in document


def test_md_to_pdf_creates_pdf(tmp_path: Path) -> None:
    try:
        browser = find_browser()
    except FileNotFoundError:
        pytest.skip("Chrome/Edge не найден")
    source = tmp_path / "sample.md"
    source.write_text("# Проба\n\nТекст с **жирным**.\n", encoding="utf-8")
    target = md_to_pdf(source, browser=browser)
    assert target == source.with_suffix(".pdf")
    assert target.exists()
    data = target.read_bytes()
    assert data.startswith(b"%PDF")
    assert len(data) > 1000
