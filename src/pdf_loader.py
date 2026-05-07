import os
from pypdf import PdfReader
from src.logger import logger


UPLOAD_DIR = "data/uploads"


def save_uploaded_file(uploaded_file):
    """
    Save the uploaded PDF file inside data/uploads/.
    Returns the saved file path.
    """

    os.makedirs(UPLOAD_DIR, exist_ok=True)

    file_path = os.path.join(UPLOAD_DIR, uploaded_file.name)

    with open(file_path, "wb") as file:
        file.write(uploaded_file.getbuffer())

    logger.info(f"PDF uploaded and saved: {file_path}")

    return file_path


def extract_text_from_pdf(file_path):
    """
    Extract text from all pages of a PDF.
    Returns one big text string.
    """

    try:
        reader = PdfReader(file_path)

        full_text = ""

        for page_number, page in enumerate(reader.pages, start=1):
            page_text = page.extract_text()

            if page_text:
                full_text += f"\n\n--- Page {page_number} ---\n"
                full_text += page_text

        logger.info(f"Text extraction succeeded: {file_path}")

        return full_text

    except Exception as e:
        logger.error(f"Text extraction failed for {file_path}: {e}")
        return ""