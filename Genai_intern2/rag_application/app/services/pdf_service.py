import re
from pathlib import Path
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_pdf(file_path: str):

    reader = PdfReader(file_path)

    pages = []

    for page_number, page in enumerate(reader.pages, start=1):

        page_text = page.extract_text()

        if page_text:
            pages.append({
                "page": page_number,
                "text": page_text.strip()
            })

    return pages


def create_chunks(pages, source, document_id):

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    chunks = []

    for page in pages:

        page_chunks = text_splitter.split_text(page["text"])

        for chunk_index, chunk_text in enumerate(page_chunks):

            chunks.append({
                "id": f"{document_id}_page_{page['page']}_chunk_{chunk_index}",

                "text": chunk_text,

                "metadata": {
                    "source": source,
                    "document_id": document_id,
                    "page": page["page"]
                }
            })

    return chunks