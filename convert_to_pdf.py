#!/usr/bin/env python3
"""
Convert FINAL_SUBMISSION.md to PDF using fpdf2
"""

import os
import re
from fpdf import FPDF
from fpdf.fonts import FontFace

# Core (Helvetica) fonts cover latin-1 only; map the few non-latin-1
# characters used in the submission's markdown tables to ASCII equivalents.
_ASCII_REPLACEMENTS = {
    "∩": "&",  # set intersection
    "≥": ">=",
    "≤": "<=",
    "κ": "k",
}

# Box-drawing characters appear in the ASCII directory tree; Helvetica cannot
# encode them, so degrade to plain ASCII art.
_BOX_CHARS = {
    "\u2502": "|",  # │
    "\u2503": "|",
    "\u2500": "-",  # ─
    "\u2501": "-",
    "\u251c": "|",  # ├
    "\u2514": "|",  # └
    "\u250c": "+",  # ┌
    "\u2510": "+",  # ┐
    "\u2518": "+",  # ┘
    "\u2524": "+",  # ┤
    "\u252c": "+",  # ┬
    "\u2534": "+",  # ┴
    "\u253c": "+",  # ┼
}
_ASCII_REPLACEMENTS.update(_BOX_CHARS)


def _sanitize(text: str) -> str:
    for src, dst in _ASCII_REPLACEMENTS.items():
        text = text.replace(src, dst)
    return text.encode("latin-1", errors="replace").decode("latin-1")


def _render_table(pdf: FPDF, block: list) -> None:
    """Render consecutive markdown pipe-table lines as a bordered table."""
    rows = []
    for raw in block:
        cells = [cell.strip() for cell in raw.strip().strip("|").split("|")]
        # Skip markdown separator rows (|---|---|).
        if cells and all(re.fullmatch(r":?-{2,}:?", cell) for cell in cells):
            continue
        rows.append([_sanitize(cell) for cell in cells])
    if not rows:
        return

    n_cols = max(len(row) for row in rows)
    rows = [row + [""] * (n_cols - len(row)) for row in rows]
    pdf.ln(2)
    pdf.set_font("Helvetica", size=8)
    with pdf.table(
        headings_style=FontFace(emphasis="BOLD"),
        first_row_as_headings=True,
        width=pdf.epw,
        padding=1,
    ) as table:
        for row in rows:
            row_cell = table.row()
            for cell in row:
                row_cell.cell(cell)
    pdf.set_font("Helvetica", size=10)
    pdf.ln(2)


def markdown_to_pdf():
    # Read the markdown content
    with open("submission/FINAL_SUBMISSION.md", "r", encoding="utf-8") as f:
        content = f.read()

    # Simple text processing
    import re

    # Figures are not embedded in this text-only PDF; keep a visible placeholder
    # so the reader knows an image belongs here.
    content = re.sub(
        r"!\[([^\]]*)\]\(([^)]+)\)",
        r"[Figure: \1 -- \2]",
        content,
    )

    text = content
    text = re.sub(r"\*\*(.*?)\*\*", r"\1", text)
    text = re.sub(r"\*(.*?)\*", r"\1", text)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    # Replace unicode characters that aren't in Helvetica
    text = text.replace("\u2014", "--")  # em dash
    text = text.replace("\u2013", "-")  # en dash
    text = text.replace("\u201c", '"')  # left double quote
    text = text.replace("\u201d", '"')  # right double quote
    text = text.replace("\u2018", "'")  # left single quote
    text = text.replace("\u2019", "'")  # right single quote
    text = text.replace("\u2022", "-")  # bullet
    text = text.replace("\u2026", "...")  # ellipsis
    text = text.replace("\u2192", "->")  # right arrow
    text = text.replace("\u2190", "<-")  # left arrow

    text = text.replace("∩", "&")  # set intersection (U+2229, not in Helvetica)
    text = text.replace("≥", ">=")  # greater-than-or-equal (U+2265)
    text = text.replace("≤", "<=")  # less-than-or-equal (U+2264)
    text = text.replace("κ", "k")  # kappa (U+03BA)

    # Create PDF
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=10)

    lines = text.split("\n")
    i = 0
    while i < len(lines):
        line = _sanitize(lines[i].rstrip())
        if line.startswith("|"):
            # Buffer consecutive pipe-table lines and render them as a table.
            block = []
            while i < len(lines) and lines[i].rstrip().startswith("|"):
                block.append(lines[i].strip())
                i += 1
            _render_table(pdf, block)
            continue
        i += 1
        if not line.strip():
            pdf.ln(4)
            continue

        if line.startswith("# "):
            pdf.set_font("Helvetica", "B", 16)
            pdf.cell(0, 10, line[2:], ln=True)
        elif line.startswith("## "):
            pdf.set_font("Helvetica", "B", 14)
            pdf.cell(0, 8, line[3:], ln=True)
        elif line.startswith("### "):
            pdf.set_font("Helvetica", "B", 12)
            pdf.cell(0, 7, line[4:], ln=True)
        elif line.startswith("#### "):
            pdf.set_font("Helvetica", "B", 11)
            pdf.cell(0, 7, line[5:], ln=True)
        elif line.startswith("- ") or line.startswith("* "):
            pdf.set_font("Helvetica", "", 10)
            pdf.cell(0, 6, "  - " + line[2:], ln=True)
        elif re.match(r"^\d+\.\s", line):
            pdf.set_font("Helvetica", "", 10)
            pdf.cell(0, 6, line, ln=True)
        elif line.strip() == "":
            pdf.ln(4)
        else:
            pdf.set_font("Helvetica", "", 10)
            pdf.multi_cell(pdf.epw, 5, line)

    output_path = "FINAL_SUBMISSION.pdf"
    pdf.output(output_path)
    print(f'PDF created: {os.path.abspath("FINAL_SUBMISSION.pdf")}')


if __name__ == "__main__":
    import os
    import re
    from fpdf import FPDF

    markdown_to_pdf()
