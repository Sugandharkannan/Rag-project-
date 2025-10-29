import os
from pypdf import pdfreader
def read_pdf(pdf_path):
    if not os.path.exist(pdf_path):
        raise FileNotFoundError(f"this file{pdf_path} dosent exist")
    reader = pdfreader(pdf_path)
    pages = [page.extract_text() for page in reader.pages]
    return pages