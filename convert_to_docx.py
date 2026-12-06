#!/usr/bin/env python3
"""
Convert FINAL_SUBMISSION.md to DOCX and PDF
"""

import markdown
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
import os
import re

# Markdown image paths are relative to submission/, so resolve them there.
BASE_DIR = 'submission'

def convert_md_to_docx():
    # Read the markdown file
    with open('submission/FINAL_SUBMISSION.md', 'r', encoding='utf-8') as f:
        md_content = f.read()
    
    # Create document
    doc = Document()
    
    # Set default font
    style = doc.styles['Normal']
    font = style.font
    font.name = 'Calibri'
    font.size = Pt(11)
    
    # Convert markdown to HTML first, then parse
    html = markdown.markdown(md_content, extensions=['tables', 'fenced_code', 'codehilite'])
    
    # Parse HTML and create DOCX
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, 'html.parser')
    
    def add_element(element, parent_doc):
        if element.name == 'h1':
            doc.add_heading(element.get_text(), level=1)
        elif element.name == 'h2':
            doc.add_heading(element.get_text(), level=2)
        elif element.name == 'h3':
            doc.add_heading(element.get_text(), level=3)
        elif element.name == 'h4':
            doc.add_heading(element.get_text(), level=4)
        elif element.name == 'p':
            img = element.find('img')
            if img is not None and img.get('src'):
                src = img['src']
                path = src if os.path.isabs(src) else os.path.join(BASE_DIR, src)
                if os.path.exists(path):
                    doc.add_picture(path, width=Inches(6.3))
                    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
                else:
                    doc.add_paragraph(f'[missing image: {src}]')
                return
            text = element.get_text()
            if text.strip():
                p = doc.add_paragraph(text)
        elif element.name == 'ul':
            for li in element.find_all('li', recursive=False):
                doc.add_paragraph(li.get_text(), style='List Bullet')
        elif element.name == 'ol':
            for li in element.find_all('li', recursive=False):
                doc.add_paragraph(li.get_text(), style='List Number')
        elif element.name == 'code':
            # Inline code
            p = doc.add_paragraph()
            run = p.add_run(element.get_text())
            run.font.name = 'Consolas'
            run.font.size = Pt(10)
        elif element.name == 'pre':
            code_text = element.get_text()
            p = doc.add_paragraph()
            run = p.add_run(code_text)
            run.font.name = 'Consolas'
            run.font.size = Pt(9)
            run.font.color.rgb = RGBColor(0x2D, 0x2D, 0x2D)
        elif element.name == 'table':
            rows = element.find_all('tr')
            if rows:
                headers = [th.get_text() for th in rows[0].find_all(['th', 'td'])]
                table = doc.add_table(rows=len(rows), cols=len(headers))
                table.style = 'Table Grid'
                for i, th_text in enumerate(headers):
                    table.rows[0].cells[i].text = th_text
                for row_idx, row in enumerate(rows[1:], 1):
                    cells = row.find_all(['td', 'th'])
                    for j, cell in enumerate(cells):
                        table.rows[row_idx].cells[j].text = cell.get_text()
        elif element.name == 'blockquote':
            p = doc.add_paragraph(element.get_text(), style='Quote')
        elif element.name == 'hr':
            doc.add_page_break()
        elif element.name == 'pre':
            code_text = element.get_text()
            p = doc.add_paragraph()
            run = p.add_run(code_text)
            run.font.name = 'Consolas'
            run.font.size = Pt(9)
            run.font.color.rgb = RGBColor(0x2D, 0x2D, 0x2D)
        elif element.name == 'ul':
            for li in element.find_all('li', recursive=False):
                doc.add_paragraph(li.get_text(), style='List Bullet')
        elif element.name == 'code':
            # Inline code
            p = doc.add_paragraph()
            run = p.add_run(element.get_text())
            run.font.name = 'Consolas'
            run.font.size = Pt(10)
        else:
            # Recursively process children
            for child in element.children:
                if child.name:
                    add_element(child, doc)
    
    # Process the body
    for element in soup.body.children if soup.body else soup.children:
        if element.name:
            add_element(element, doc)
    
    # Save
    doc.save('FINAL_SUBMISSION.docx')
    print("DOCX created successfully")

if __name__ == '__main__':
    # Install required packages if needed
    try:
        from bs4 import BeautifulSoup
    except ImportError:
        import subprocess
        import sys
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', 'beautifulsoup4'])
        from bs4 import BeautifulSoup
    
    convert_md_to_docx()