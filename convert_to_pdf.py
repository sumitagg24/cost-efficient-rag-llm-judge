#!/usr/bin/env python3
"""
Convert FINAL_SUBMISSION.md to PDF using fpdf2
"""

import os
import re
from fpdf import FPDF

def markdown_to_pdf():
    # Read the markdown content
    with open('submission/FINAL_SUBMISSION.md', 'r') as f:
        content = f.read()
    
    # Simple text processing
    import re
    text = re.sub(r'#{1,6}\s*', '', content)
    text = re.sub(r'\*\*(.*?)\*\*', r'\1', text)
    text = re.sub(r'\*(.*?)\*', r'\1', text)
    text = re.sub(r'`([^`]+)`', r'\1', text)
    text = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', text)
    # Replace unicode characters that aren't in Helvetica
    text = text.replace('\u2014', '--')  # em dash
    text = text.replace('\u2013', '-')   # en dash
    text = text.replace('\u201c', '"')   # left double quote
    text = text.replace('\u201d', '"')   # right double quote
    text = text.replace('\u2018', "'")   # left single quote
    text = text.replace('\u2019', "'")   # right single quote
    text = text.replace('\u2022', '-')   # bullet
    text = text.replace('\u2026', '...') # ellipsis
    text = text.replace('\u2192', '->')  # right arrow
    text = text.replace('\u2190', '<-')  # left arrow
    
    # Create PDF
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font('Helvetica', size=10)
    
    for line in text.split('\n'):
        line = line.rstrip()
        if not line.strip():
            pdf.ln(4)
            continue
        
        if line.startswith('# '):
            pdf.set_font('Helvetica', 'B', 16)
            pdf.cell(0, 10, line[2:], ln=True)
        elif line.startswith('## '):
            pdf.set_font('Helvetica', 'B', 14)
            pdf.cell(0, 8, line[3:], ln=True)
        elif line.startswith('### '):
            pdf.set_font('Helvetica', 'B', 12)
            pdf.cell(0, 7, line[4:], ln=True)
        elif line.startswith('#### '):
            pdf.set_font('Helvetica', 'B', 11)
            pdf.cell(0, 7, line[5:], ln=True)
        elif line.startswith('- ') or line.startswith('* '):
            pdf.set_font('Helvetica', '', 10)
            pdf.cell(0, 6, '  - ' + line[2:], ln=True)
        elif re.match(r'^\d+\.\s', line):
            pdf.set_font('Helvetica', '', 10)
            pdf.cell(0, 6, line, ln=True)
        elif line.startswith('|'):
            # Skip tables
            pass
        elif line.strip() == '':
            pdf.ln(4)
        else:
            pdf.set_font('Helvetica', '', 10)
            pdf.multi_cell(pdf.epw, 5, line)
    
    output_path = 'FINAL_SUBMISSION.pdf'
    pdf.output(output_path)
    print(f'PDF created: {os.path.abspath("FINAL_SUBMISSION.pdf")}')

if __name__ == '__main__':
    import os
    import re
    from fpdf import FPDF
    markdown_to_pdf()