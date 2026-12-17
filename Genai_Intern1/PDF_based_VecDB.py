
import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

# 1. Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# 2. Initialize ChromaDB
client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_or_create_collection(
    name="pdf_documents"
)

# 3. Load PDF

import re
from pypdf import PdfReader

def load_pdf(file_path):
    reader = PdfReader(file_path)
    pages = []
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            # Remove repeated headers and footers
            page_text = re.sub(
                r"Programming and AI: A Beginner's Guide Page \d+",
                "",
                page_text
            )
            pages.append(page_text.strip())
    return "\n\n".join(pages)



# 4. Split text into chunks

from langchain_text_splitters import RecursiveCharacterTextSplitter

def split_text(text):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    chunks = text_splitter.split_text(text)
    return chunks



# 5. Process PDF and store embeddings
def process_pdf(file_path):
    # Extract PDF text
    pdf_text = load_pdf(file_path)
    # Split text into meaningful chunks
    chunks = split_text(pdf_text)
    print(f"Total chunks: {len(chunks)}")
    # Generate embeddings
    embeddings = model.encode(chunks).tolist()
    # Store chunks in ChromaDB
    collection.upsert(
        ids=[f"chunk_{i}" for i in range(len(chunks))],
        documents=chunks,
        embeddings=embeddings
    )
    # Inspect chunks
    for i, chunk in enumerate(chunks):
        print(f"\n--- Chunk {i} ---")
        print(chunk)
    print("\nPDF processed successfully!")



# 6. Semantic search
def semantic_search(query, top_k=3):

    query_embedding = model.encode([query]).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=top_k
    )

    for i, document in enumerate(results["documents"][0]):

        print(f"\nResult {i + 1}:")
        print(document)

        print("Distance:", results["distances"][0][i])


# 7. Run application
if __name__ == "__main__":
    process_pdf("documents/programming_and_ai_guide.pdf")
    while True:
        query = input("\nAsk something about your PDF (exit to quit): ")
        if query.lower() == "exit":
            break
        semantic_search(query)
