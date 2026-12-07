"""Export helpers: clean .docx (native Word headings), .md and .txt.

The .docx builder parses Markdown heading lines (#, ##, ###), bullet
and numbered lists, and **bold** spans, so no raw ## symbols leak
into the Word file.
"""
from __future__ import annotations

import difflib
import io
import re
import zipfile
from datetime import datetime, timezone

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt

_BOLD_RE = re.compile(r"\*\*(.+?)\*\*")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
_BULLET_RE = re.compile(r"^[-*]\s+(.*)$")
_NUMBERED_RE = re.compile(r"^\d+[.)]\s+(.*)$")


def _add_rich_paragraph(doc: Document, text: str, style: str | None = None) -> None:
    """Add a paragraph, converting **bold** spans into real bold runs."""
    para = doc.add_paragraph(style=style)
    parts = _BOLD_RE.split(text)
    for i, part in enumerate(parts):
        if not part:
            continue
        run = para.add_run(part)
        run.bold = i % 2 == 1  # odd segments were inside ** **


def build_docx_bytes(markdown_text: str, title: str = "") -> bytes:
    """Convert Markdown-ish edited content into .docx bytes."""
    doc = Document()
    # Clean base style.
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)

    if title.strip():
        doc.add_heading(title.strip(), level=0)

    for raw_line in (markdown_text or "").splitlines():
        line = raw_line.rstrip()
        if not line.strip():
            continue
        heading = _HEADING_RE.match(line)
        if heading:
            level = min(len(heading.group(1)), 3)
            text = _BOLD_RE.sub(r"\1", heading.group(2).strip())
            doc.add_heading(text, level=level)
            continue
        bullet = _BULLET_RE.match(line.strip())
        if bullet:
            _add_rich_paragraph(doc, bullet.group(1).strip(), style="List Bullet")
            continue
        numbered = _NUMBERED_RE.match(line.strip())
        if numbered:
            _add_rich_paragraph(doc, numbered.group(1).strip(), style="List Number")
            continue
        _add_rich_paragraph(doc, line.strip())

    buffer = io.BytesIO()
    doc.save(buffer)
    return buffer.getvalue()


def to_markdown_bytes(text: str) -> bytes:
    return (text or "").encode("utf-8")


# --- v2 Advanced: Track Changes .docx, QA report, delivery ZIP --------------

def _tracked_run(paragraph, text: str, kind: str, run_id: int) -> None:
    """Append one run wrapped in a Word tracked-change element (ins/del)."""
    p = paragraph._p
    wrapper = OxmlElement(f"w:{kind}")
    wrapper.set(qn("w:id"), str(run_id))
    wrapper.set(qn("w:author"), "Humanizer Editor")
    wrapper.set(qn("w:date"), datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    run = OxmlElement("w:r")
    text_el = OxmlElement("w:delText" if kind == "del" else "w:t")
    text_el.set(qn("xml:space"), "preserve")
    text_el.text = text
    run.append(text_el)
    wrapper.append(run)
    p.append(wrapper)


def build_tracked_changes_docx_bytes(original: str, edited: str) -> bytes:
    """Word file where every edit shows as a real Track Change.

    Top Fiverr sellers deliver exactly this — the client opens Word,
    sees insertions/deletions, and can accept or reject each change.
    Built at word level with difflib; plain text in, tracked .docx out.
    """
    doc = Document()
    plain_original = "\n".join(
        _BOLD_RE.sub(r"\1", _HEADING_RE.sub(r"\2", line)) for line in (original or "").splitlines()
    )
    plain_edited = "\n".join(
        _BOLD_RE.sub(r"\1", _HEADING_RE.sub(r"\2", line)) for line in (edited or "").splitlines()
    )
    a = plain_original.split()
    b = plain_edited.split()
    para = doc.add_paragraph()
    run_id = 0
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes():
        if tag == "equal":
            para.add_run(" ".join(a[i1:i2]) + " ")
        if tag in ("delete", "replace"):
            run_id += 1
            _tracked_run(para, " ".join(a[i1:i2]) + " ", "del", run_id)
        if tag in ("insert", "replace"):
            run_id += 1
            _tracked_run(para, " ".join(b[j1:j2]) + " ", "ins", run_id)
    buffer = io.BytesIO()
    doc.save(buffer)
    return buffer.getvalue()


def build_report_markdown(
    *,
    topic: str,
    package_tier: str,
    content_type: str,
    before_words: int,
    after_words: int,
    before_grade: float,
    after_grade: float,
    before_ease: float,
    after_ease: float,
    sentence_variety_before: float,
    sentence_variety_after: float,
    keyword: str,
    keyword_count: int,
    banned_passed: bool,
    banned_hits: dict[str, int],
    similarity: float,
    meta_title: str | None,
    meta_description: str | None,
) -> str:
    """Editor QA Report — the 'proof report' clients ask for on Fiverr.

    Honest by design: it reports readability, sentence variety, keyword
    and banned-word checks done locally. It is NOT an AI-detector score
    and never claims a detector result.
    """
    banned_line = "PASS — 0 banned AI-cliche words found" if banned_passed else (
        "CHECK NEEDED — " + ", ".join(f"{k} x{v}" for k, v in sorted(banned_hits.items()))
    )
    lines = [
        "# Editor QA Report",
        "",
        f"**Topic:** {topic or 'Not provided'}  ",
        f"**Package:** {package_tier}  ",
        f"**Content type:** {content_type}  ",
        f"**Date:** {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "",
        "## Before vs. After",
        "",
        f"- Word count: {before_words:,} → {after_words:,}",
        f"- Reading grade (Flesch-Kincaid): {before_grade:.1f} → {after_grade:.1f} (target 6–8)",
        f"- Reading ease (Flesch): {before_ease:.1f} → {after_ease:.1f} (higher = easier)",
        f"- Sentence variety score: {sentence_variety_before:.1f} → {sentence_variety_after:.1f} (higher = more human rhythm)",
        f"- Wording changed: {100 - similarity:.1f}% of the text was rewritten",
        "",
        "## Checks",
        "",
        f"- Banned AI-cliche audit: {banned_line}",
        f"- Main keyword \"{keyword or 'None'}\": {keyword_count} natural use(s)",
        "- Facts, numbers, names and dates: preserved from the source (editor rule)",
        "",
        "_Note: This report covers editing quality checks done locally (readability, "
        "sentence variety, keyword placement, banned-word audit). It is not an AI-detector "
        "score from Turnitin, GPTZero or any third-party detector._",
    ]
    if meta_title or meta_description:
        lines += ["", "## SEO Metadata", "", f"- **Meta Title ({len(meta_title or '')} chars):** {meta_title or ''}",
                  f"- **Meta Description ({len(meta_description or '')} chars):** {meta_description or ''}"]
    return "\n".join(lines)


def build_delivery_zip(
    *,
    edited_markdown: str,
    original_text: str,
    topic: str,
    report_markdown: str,
) -> bytes:
    """One ZIP a client can be sent: clean file + tracked changes + report."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("edited-content.docx", build_docx_bytes(edited_markdown, title=topic))
        zf.writestr("edited-content-tracked-changes.docx",
                    build_tracked_changes_docx_bytes(original_text, edited_markdown))
        zf.writestr("edited-content.md", edited_markdown)
        zf.writestr("edited-content.txt", to_text_bytes(edited_markdown).decode("utf-8"))
        zf.writestr("editor-qa-report.md", report_markdown)
    return buffer.getvalue()


def to_text_bytes(text: str) -> bytes:
    """Plain-text version: Markdown heading/list markers stripped."""
    lines: list[str] = []
    for raw_line in (text or "").splitlines():
        line = _HEADING_RE.sub(r"\2", raw_line.strip())
        line = _BULLET_RE.sub(r"\1", line)
        line = _BOLD_RE.sub(r"\1", line)
        lines.append(line)
    return "\n".join(lines).encode("utf-8")
