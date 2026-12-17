import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_or_create_collection(
    name="pdf_documents"
)
client.delete_collection("pdf_documents")

collection = client.create_collection(
    name="pdf_documents"
)