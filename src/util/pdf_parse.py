from typing import Optional
import PyPDF2


def extract_pdf_text(path: str) -> str:
    """
    Extracts text from a PDF using PyPDF2.
    Safely handles:
    - encrypted PDFs
    - missing pages
    - PyPDF2 quirks

    Returns:
        A long raw string containing all extracted text.
    """
    text = []

    with open(path, "rb") as f:
        reader = PyPDF2.PdfReader(f)

        if reader.is_encrypted:
            try:
                reader.decrypt("")   # try blank password
            except:
                raise ValueError("PDF is encrypted and cannot be read.")

        for i, page in enumerate(reader.pages):
            try:
                page_text = page.extract_text()
                if page_text:
                    text.append(page_text)
            except Exception as e:
                print(f"[WARN] Failed to read page {i}: {e}")

    return "\n\n".join(text).strip()
