
import pymupdf
from docx import Document


# Extract text from PDF documents
def extract_pdf_text(file_path):

    extracted_text = ""

    with pymupdf.open(file_path) as pdf:

        for page in pdf:
            extracted_text += page.get_text() + "\n"

    return extracted_text


# Extract text from Word documents
def extract_word_text(file_path):

    document = Document(file_path)

    extracted_text = "\n".join(
        paragraph.text
        for paragraph in document.paragraphs
    )

    return extracted_text


# Identify document type and extract text
def extract_document_text(file_path):

    if file_path.lower().endswith(".pdf"):
        return extract_pdf_text(file_path)

    elif file_path.lower().endswith(".docx"):
        return extract_word_text(file_path)

    else:
        raise ValueError(
            "Only PDF and DOCX files are supported."
        )
