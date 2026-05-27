"""Convert USER_GUIDE.md to USER_GUIDE.docx using python-docx."""

from __future__ import annotations

import re
import sys
from pathlib import Path


def ensure_docx():
    try:
        import docx  # noqa: F401
    except ImportError:
        import subprocess
        print("Installing python-docx...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "python-docx"])


ensure_docx()

from docx import Document  # noqa: E402
from docx.shared import Pt, RGBColor, Inches  # noqa: E402
from docx.enum.text import WD_ALIGN_PARAGRAPH  # noqa: E402
from docx.oxml.ns import qn  # noqa: E402
from docx.oxml import OxmlElement  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def set_cell_bg(cell, hex_color: str) -> None:
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_color)
    tcPr.append(shd)


def add_horizontal_rule(doc: Document) -> None:
    p = doc.add_paragraph()
    pPr = p._p.get_or_add_pPr()
    pBdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), "6")
    bottom.set(qn("w:space"), "1")
    bottom.set(qn("w:color"), "CCCCCC")
    pBdr.append(bottom)
    pPr.append(pBdr)


def apply_inline(run, text: str) -> None:
    """Write text with **bold** and `code` inline formatting into a run's parent paragraph."""
    para = run._r.getparent()
    # We'll re-use the existing run for the first segment, then add more runs.
    # This helper replaces the run's text and adds siblings as needed.
    # Simpler: build a list of (text, bold, code) tuples then fill from para.
    pass  # handled in add_para_with_inline below


def add_para_with_inline(doc: Document, text: str, style: str = "Normal") -> None:
    """Add a paragraph with **bold** and `code` inline spans honoured."""
    para = doc.add_paragraph(style=style)
    # Split on bold (**...**) and inline code (`...`)
    pattern = re.compile(r"(\*\*[^*]+\*\*|`[^`]+`)")
    parts = pattern.split(text)
    for part in parts:
        if part.startswith("**") and part.endswith("**"):
            run = para.add_run(part[2:-2])
            run.bold = True
        elif part.startswith("`") and part.endswith("`"):
            run = para.add_run(part[1:-1])
            run.font.name = "Courier New"
            run.font.size = Pt(9)
            run.font.color.rgb = RGBColor(0xC7, 0x25, 0x4E)
        else:
            if part:
                para.add_run(part)
    return para


def parse_table(lines: list[str]) -> list[list[str]]:
    """Parse GFM table lines into a list of row lists."""
    rows = []
    for line in lines:
        if re.match(r"^\s*\|[-:\s|]+\|\s*$", line):
            continue  # separator row
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        rows.append(cells)
    return rows


def add_table(doc: Document, rows: list[list[str]]) -> None:
    if not rows:
        return
    col_count = max(len(r) for r in rows)
    # Normalise row lengths
    rows = [r + [""] * (col_count - len(r)) for r in rows]

    table = doc.add_table(rows=len(rows), cols=col_count)
    table.style = "Table Grid"

    for r_idx, row_data in enumerate(rows):
        row = table.rows[r_idx]
        for c_idx, cell_text in enumerate(row_data):
            cell = row.cells[c_idx]
            cell.text = ""
            para = cell.paragraphs[0]
            pattern = re.compile(r"(\*\*[^*]+\*\*|`[^`]+`)")
            parts = pattern.split(cell_text)
            for part in parts:
                if part.startswith("**") and part.endswith("**"):
                    run = para.add_run(part[2:-2])
                    run.bold = True
                elif part.startswith("`") and part.endswith("`"):
                    run = para.add_run(part[1:-1])
                    run.font.name = "Courier New"
                    run.font.size = Pt(9)
                    run.font.color.rgb = RGBColor(0xC7, 0x25, 0x4E)
                else:
                    if part:
                        para.add_run(part)

            if r_idx == 0:
                set_cell_bg(cell, "1F3048")
                for run in para.runs:
                    run.bold = True
                    run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
            elif r_idx % 2 == 0:
                set_cell_bg(cell, "F6F8FA")

    # Column widths — distribute evenly within 6 inches
    total_width = Inches(6)
    col_width = total_width // col_count
    for col in table.columns:
        for cell in col.cells:
            cell.width = col_width


# ---------------------------------------------------------------------------
# Main converter
# ---------------------------------------------------------------------------

def convert(md_path: Path, docx_path: Path) -> None:
    text = md_path.read_text(encoding="utf-8")
    lines = text.splitlines()

    doc = Document()

    # Page margins
    for section in doc.sections:
        section.top_margin = Inches(1)
        section.bottom_margin = Inches(1)
        section.left_margin = Inches(1.2)
        section.right_margin = Inches(1.2)

    # Default body font
    style = doc.styles["Normal"]
    style.font.name = "Segoe UI"
    style.font.size = Pt(10.5)

    i = 0
    while i < len(lines):
        line = lines[i]

        # --- Horizontal rule ---
        if re.match(r"^---+\s*$", line):
            add_horizontal_rule(doc)
            i += 1
            continue

        # --- Headings ---
        m = re.match(r"^(#{1,3})\s+(.*)", line)
        if m:
            level = len(m.group(1))
            heading_text = m.group(2).strip()
            heading_text = re.sub(r"\*\*([^*]+)\*\*", r"\1", heading_text)
            heading_text = re.sub(r"`([^`]+)`", r"\1", heading_text)
            h = doc.add_heading(heading_text, level=level)
            if level == 1:
                h.runs[0].font.color.rgb = RGBColor(0x1F, 0x30, 0x48)
            elif level == 2:
                h.runs[0].font.color.rgb = RGBColor(0x0D, 0x47, 0x8A)
            i += 1
            continue

        # --- Fenced code block ---
        if line.strip().startswith("```"):
            code_lines = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            i += 1  # skip closing ```
            if code_lines:
                para = doc.add_paragraph()
                para.style = doc.styles["Normal"]
                # Light grey background via shading
                pPr = para._p.get_or_add_pPr()
                shd = OxmlElement("w:shd")
                shd.set(qn("w:val"), "clear")
                shd.set(qn("w:color"), "auto")
                shd.set(qn("w:fill"), "F0F0F0")
                pPr.append(shd)
                run = para.add_run("\n".join(code_lines))
                run.font.name = "Courier New"
                run.font.size = Pt(9)
                run.font.color.rgb = RGBColor(0x24, 0x29, 0x2E)
            continue

        # --- Table (starts with |) ---
        if line.strip().startswith("|"):
            table_lines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                table_lines.append(lines[i])
                i += 1
            rows = parse_table(table_lines)
            if rows:
                add_table(doc, rows)
            continue

        # --- Blockquote ---
        if line.startswith(">"):
            content = line.lstrip("> ").strip()
            para = doc.add_paragraph(style="Normal")
            pPr = para._p.get_or_add_pPr()
            ind = OxmlElement("w:ind")
            ind.set(qn("w:left"), "480")
            pPr.append(ind)
            pBdr = para._p.get_or_add_pPr().find(qn("w:pBdr"))
            if pBdr is None:
                pBdr = OxmlElement("w:pBdr")
                para._p.get_or_add_pPr().append(pBdr)
            left = OxmlElement("w:left")
            left.set(qn("w:val"), "single")
            left.set(qn("w:sz"), "12")
            left.set(qn("w:color"), "58A6FF")
            pBdr.append(left)
            run = para.add_run(content)
            run.italic = True
            run.font.color.rgb = RGBColor(0x57, 0x6F, 0x8C)
            i += 1
            continue

        # --- Bullet list ---
        if re.match(r"^(\s*[-*+])\s+", line):
            content = re.sub(r"^\s*[-*+]\s+", "", line)
            add_para_with_inline(doc, content, style="List Bullet")
            i += 1
            continue

        # --- Numbered list ---
        if re.match(r"^\d+\.\s+", line):
            content = re.sub(r"^\d+\.\s+", "", line)
            add_para_with_inline(doc, content, style="List Number")
            i += 1
            continue

        # --- Blank line ---
        if line.strip() == "":
            i += 1
            continue

        # --- Normal paragraph ---
        add_para_with_inline(doc, line.strip())
        i += 1

    doc.save(str(docx_path))
    print(f"Saved: {docx_path}")


if __name__ == "__main__":
    root = Path(__file__).parent
    convert(root / "USER_GUIDE.md", root / "USER_GUIDE.docx")
