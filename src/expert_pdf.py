"""Печать материалов для эксперта: Markdown → HTML → PDF через Chromium.

PDF собирается из тех же .md, что лежат в ``reports/expert_pack/for_expert``:
рендер выполняется headless-браузером (Chrome или Edge), зависимости Python
не добавляются. Текст остаётся текстовым слоем (не картинкой).
"""

from __future__ import annotations

import argparse
import html
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from src.config import REPORTS_DIR

DEFAULT_EXPERT_DIR = REPORTS_DIR / "expert_pack" / "for_expert"
DEFAULT_FILES = ("description.md", "instruction.md", "examples.md")

CSS = """
@page { size: A4; margin: 18mm 17mm 16mm 17mm; }
* { box-sizing: border-box; }
body {
  font-family: "Segoe UI", "PT Sans", "Arial", sans-serif;
  font-size: 10.5pt; line-height: 1.45; color: #1f1f1f;
  max-width: 176mm; margin: 0 auto;
}
h1 { font-size: 17pt; line-height: 1.25; margin: 0 0 10pt 0;
     border-bottom: 1.5pt solid #333; padding-bottom: 5pt; }
h2 { font-size: 12.5pt; margin: 14pt 0 5pt 0; color: #111; }
h3 { font-size: 11pt; margin: 12pt 0 4pt 0; }
p { margin: 5pt 0; text-align: left; }
ul, ol { margin: 4pt 0 6pt 0; padding-left: 18pt; }
li { margin: 2.5pt 0; break-inside: avoid; }
h1, h2, h3 { break-after: avoid; }
code { font-family: "Consolas", "Courier New", monospace; font-size: 9.5pt;
       background: #f1f1f1; padding: 0 2pt; border-radius: 2pt; }
strong { font-weight: 600; }
hr { border: none; border-top: 0.6pt solid #bbb; margin: 10pt 0; }
"""

# Для документов, которые должны уложиться в одну страницу (описание проекта,
# примеры записей): плотнее интерлиньяж и поля.
COMPACT_CSS = """
@page { size: A4; margin: 13mm 14mm 12mm 14mm; }
body { font-size: 9pt; line-height: 1.3; max-width: 182mm; }
h1 { font-size: 14.5pt; margin: 0 0 6pt 0; padding-bottom: 4pt; }
h2 { font-size: 10.6pt; margin: 8pt 0 2.5pt 0; }
p { margin: 3pt 0; }
ul, ol { margin: 2.5pt 0 3.5pt 0; padding-left: 15pt; }
li { margin: 1.6pt 0; }
code { font-size: 8.3pt; }
"""

# markdown-файлы, которые печатаются компактным стилем (в одну страницу)
COMPACT_FILES = ("description.md", "examples.md")

_BOLD = re.compile(r"\*\*(.+?)\*\*")
_CODE = re.compile(r"`([^`]+)`")
_ORDERED = re.compile(r"^\s*(\d+)\.\s+(.*)$")
_BULLET = re.compile(r"^\s*[-*]\s+(.*)$")


def _inline(text: str) -> str:
    escaped = html.escape(text, quote=False)
    escaped = _CODE.sub(lambda match: f"<code>{match.group(1)}</code>", escaped)
    return _BOLD.sub(lambda match: f"<strong>{match.group(1)}</strong>", escaped)


def markdown_to_html(text: str) -> str:
    """Перевести подмножество Markdown (заголовки, списки, bold, code) в HTML."""
    lines = text.replace("\r\n", "\n").split("\n")
    blocks: list[str] = []
    paragraph: list[str] = []
    list_kind: str | None = None

    def flush_paragraph() -> None:
        if paragraph:
            blocks.append("<p>" + " ".join(paragraph) + "</p>")
            paragraph.clear()

    def close_list() -> None:
        nonlocal list_kind
        if list_kind is not None:
            blocks.append(f"</{list_kind}>")
            list_kind = None

    for raw in lines:
        line = raw.rstrip()
        stripped = line.strip()
        if not stripped:
            flush_paragraph()
            close_list()
            continue
        if stripped.startswith("#"):
            flush_paragraph()
            close_list()
            level = len(stripped) - len(stripped.lstrip("#"))
            blocks.append(f"<h{level}>{_inline(stripped[level:].strip())}</h{level}>")
            continue
        ordered = _ORDERED.match(line)
        bullet = _BULLET.match(line)
        if ordered or bullet:
            flush_paragraph()
            kind = "ol" if ordered else "ul"
            if list_kind != kind:
                close_list()
                blocks.append(f"<{kind}>")
                list_kind = kind
            content = ordered.group(2) if ordered else bullet.group(1)
            blocks.append(f"<li>{_inline(content.strip())}</li>")
            continue
        if list_kind is not None:
            # продолжение пункта списка с отступом
            blocks[-1] = blocks[-1][:-5] + " " + _inline(stripped) + "</li>"
            continue
        paragraph.append(_inline(stripped))
    flush_paragraph()
    close_list()
    return "\n".join(blocks)


def render_html(markdown_text: str, *, title: str = "", extra_css: str = "") -> str:
    body = markdown_to_html(markdown_text)
    heading = html.escape(title or "Материалы для эксперта")
    return (
        "<!DOCTYPE html>\n"
        '<html lang="ru"><head><meta charset="utf-8">'
        f"<title>{heading}</title><style>{CSS}{extra_css}</style></head>"
        f"<body>{body}</body></html>\n"
    )


def find_browser() -> Path:
    """Найти Chrome или Edge для печати PDF."""
    candidates = [
        shutil.which("chrome"),
        shutil.which("google-chrome"),
        shutil.which("msedge"),
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ]
    for candidate in candidates:
        if candidate and Path(candidate).exists():
            return Path(candidate)
    raise FileNotFoundError("Не найден Chrome или Edge для печати PDF")


def md_to_pdf(
    markdown_path: Path,
    pdf_path: Path | None = None,
    *,
    browser: Path | None = None,
    extra_css: str = "",
    timeout: int = 180,
) -> Path:
    """Отрендерить .md в PDF; по умолчанию PDF рядом с исходником."""
    markdown_path = Path(markdown_path)
    pdf_path = Path(pdf_path or markdown_path.with_suffix(".pdf"))
    browser = browser or find_browser()
    text = markdown_path.read_text(encoding="utf-8")
    document = render_html(text, title=markdown_path.stem, extra_css=extra_css)

    with tempfile.TemporaryDirectory(prefix="expert_pdf_") as tmp:
        html_path = Path(tmp) / "document.html"
        html_path.write_text(document, encoding="utf-8")
        profile = Path(tmp) / "profile"
        command = [
            str(browser),
            "--headless=new",
            "--disable-gpu",
            "--no-first-run",
            "--no-default-browser-check",
            f"--user-data-dir={profile}",
            "--no-pdf-header-footer",
            "--run-all-compositor-stages-before-draw",
            "--virtual-time-budget=5000",
            f"--print-to-pdf={pdf_path}",
            html_path.as_uri(),
        ]
        result = subprocess.run(
            command, capture_output=True, text=True, timeout=timeout, check=False
        )
    if not pdf_path.exists() or pdf_path.stat().st_size == 0:
        raise RuntimeError(
            f"PDF не создан: {pdf_path}. stderr: {result.stderr.strip()[:500]}"
        )
    return pdf_path


def export_dir(
    directory: Path = DEFAULT_EXPERT_DIR,
    files: tuple[str, ...] = DEFAULT_FILES,
) -> dict[Path, Path]:
    """Напечатать PDF для нескольких .md из папки."""
    browser = find_browser()
    result: dict[Path, Path] = {}
    for name in files:
        source = Path(directory) / name
        if not source.exists():
            raise FileNotFoundError(f"Нет файла: {source}")
        extra = COMPACT_CSS if name in COMPACT_FILES else ""
        result[source] = md_to_pdf(source, browser=browser, extra_css=extra)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Markdown → PDF для эксперта")
    parser.add_argument(
        "files",
        nargs="*",
        type=Path,
        help="файлы .md; по умолчанию description/instruction/examples",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    browser = find_browser()
    if args.files:
        for source in args.files:
            target = (
                args.output_dir / source.with_suffix(".pdf").name
                if args.output_dir
                else source.with_suffix(".pdf")
            )
            extra = COMPACT_CSS if source.name in COMPACT_FILES else ""
            print(md_to_pdf(source, target, browser=browser, extra_css=extra))
    else:
        for source, target in export_dir().items():
            print(f"{source.name} -> {target}")
    print(f"browser: {browser}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
