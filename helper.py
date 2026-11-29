import re
from pathlib import Path
from pypdf import PdfReader


# --------------------------------------------------
# 1. LOAD DOCUMENT
# --------------------------------------------------

def load_document(file_path):

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError("File does not exist.")

    extension = file_path.suffix.lower()

    pages = []

    if extension == ".txt":

        text = file_path.read_text(encoding="utf-8")

        pages.append({
            "page": None,
            "text": text
        })

    elif extension == ".pdf":

        reader = PdfReader(str(file_path))

        for page_number, page in enumerate(reader.pages, start=1):

            text = page.extract_text()

            if text:
                pages.append({
                    "page": page_number,
                    "text": text
                })

    else:
        raise ValueError("Only TXT and PDF files are supported.")

    if not pages or not any(p["text"].strip() for p in pages):
        raise ValueError("No extractable text found in the document.")

    return pages


# --------------------------------------------------
# 2. CLEAN TEXT
# --------------------------------------------------

def clean_text(text):

    # Normalize whitespace.
    text = re.sub(r"\s+", " ", text)

    # Remove unnecessary spaces.
    text = text.strip()

    return text


# --------------------------------------------------
# 3. SPLIT INTO PARENT CHUNKS
# --------------------------------------------------

def split_into_parent_chunks(
    pages,
    chunk_size=600,
    overlap=80
):

    parent_chunks = []

    for page_data in pages:

        text = clean_text(page_data["text"])

        words = text.split()

        start = 0

        while start < len(words):

            end = start + chunk_size

            chunk_text = " ".join(words[start:end])

            parent_chunks.append({
                "page": page_data["page"],
                "text": chunk_text
            })

            if end >= len(words):
                break

            start = end - overlap

    return parent_chunks


# --------------------------------------------------
# 4. SPLIT PARENT CHUNKS INTO CHILD CHUNKS
# --------------------------------------------------

def create_child_chunks(
    parent_chunks,
    chunk_size=180,
    overlap=40
):

    child_chunks = []

    for parent_id, parent in enumerate(parent_chunks):

        words = parent["text"].split()

        start = 0

        while start < len(words):

            end = start + chunk_size

            child_text = " ".join(words[start:end])

            child_chunks.append({

                "id": len(child_chunks),

                "parent_id": parent_id,

                "page": parent["page"],

                "text": child_text,

                "parent_text": parent["text"]

            })

            if end >= len(words):
                break

            start = end - overlap

    return child_chunks


# --------------------------------------------------
# 5. TOKENIZE TEXT
# --------------------------------------------------

def tokenize(text):

    return re.findall(r"\b\w+\b", text.lower())