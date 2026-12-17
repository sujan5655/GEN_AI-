import os
from dotenv import load_dotenv
from groq import Groq

import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter


# 1. Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# 2. Initialize ChromaDB
chroma_client = chromadb.PersistentClient(path="./chroma_db")

collection = chroma_client.get_or_create_collection(
    name="pdf_documents"
)


# 3. Load PDF

import re
from pypdf import PdfReader
def load_pdf(file_path):
    reader = PdfReader(file_path)

    pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text()

        if page_text:
            # Remove repeated headers and footers
            page_text = re.sub(
                r"Programming and AI: A Beginner's Guide Page \d+",
                "",
                page_text
            )

            pages.append({
                "page": page_number,
                "text": page_text.strip()
            })

    return pages


pdf_pages = load_pdf("documents/programming_and_ai_guide.pdf")

print("Total pages:", len(pdf_pages))

for page in pdf_pages[:2]:
    print("\nPage:", page["page"])
    print("Content:", page["text"][:200])

# Load environment variables
load_dotenv()

# Initialize Groq client
groq_client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)


def create_chunks(pages, file_path):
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
                "id": f"page_{page['page']}_chunk_{chunk_index}",
                "text": chunk_text,
                "metadata": {
                    "source": os.path.basename(file_path),
                    "page": page["page"]
                }
            })
    return chunks

# test chunk 
pdf_file = "documents/programming_and_ai_guide.pdf"

pdf_pages = load_pdf(pdf_file)

chunks = create_chunks(pdf_pages, pdf_file)

print("Total chunks:", len(chunks))

for chunk in chunks[:3]:
    print("\nChunk ID:", chunk["id"])
    print("Metadata:", chunk["metadata"])
    print("Text:", chunk["text"][:200])





def store_chunks(chunks):

    global collection

    try:
        chroma_client.delete_collection(
            name="pdf_documents"
        )
    except Exception:
        pass

    collection = chroma_client.create_collection(
        name="pdf_documents"
    )

    ids = [chunk["id"] for chunk in chunks]
    documents = [chunk["text"] for chunk in chunks]
    metadatas = [chunk["metadata"] for chunk in chunks]

    embeddings = model.encode(documents).tolist()

    collection.add(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas
    )

    print(f"Successfully stored {len(chunks)} chunks in ChromaDB.")
# Test Ingestion
pdf_file = "documents/programming_and_ai_guide.pdf"

pdf_pages = load_pdf(pdf_file)

chunks = create_chunks(pdf_pages, pdf_file)

store_chunks(chunks)

def retrieve_context(query, top_k=3):

    query_embedding = model.encode([query]).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=top_k
    )

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]
    context_parts = []
    sources = []
    MAX_DISTANCE = 1.5
    for document, metadata, distance in zip(
        documents, metadatas, distances
    ):
        print(f"Distance: {distance:.4f}")
        # Ignore irrelevant chunks
        if distance > MAX_DISTANCE:
            continue
        source = metadata["source"]
        page = metadata["page"]
        context_parts.append(
            f"[Source: {source}, Page: {page}]\n{document}"
        )
        sources.append({
            "source": source,
            "page": page
        })
    context = "\n\n".join(context_parts)
    return context, sources

# test retrieval independently
context, sources = retrieve_context(
    "What is the difference between Django and FastAPI?"
)

print("\nRetrieved Context:")
print(context)

print("\nRetrieved Sources:")
print(sources)

def generate_answer(query, context):
    response = groq_client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {
                "role": "system",
                "content": """
                You are a helpful AI assistant.
                Answer the user's question using ONLY
                the provided context.
                If the answer is not available in the
                context, say:
                "I could not find this information
                in the provided document."
                Do not make up information.
                """
            },
            {
                "role": "user",
                "content": f"""
                Context:
                {context}

                Question:
                {query}

                Answer:
                """
            }
        ],

        temperature=0.2
    )

    answer = response.choices[0].message.content

    return answer

def rag_pipeline(query):
    # Step 1: Retrieve context and sources
    context, sources = retrieve_context(query, top_k=3)
    if not context:
        return {
            "question": query,
            "answer": "I could not find relevant information in the provided document.",
            "sources": []
        }
    # Step 2: Generate answer
    answer = generate_answer(query, context)
    # Step 3: Return answer and sources
    return {
        "question": query,
        "answer": answer,
        "sources": sources
    }
if __name__ == "__main__":
    pdf_file = "documents/programming_and_ai_guide.pdf"
    # Step 1: Extract PDF pages
    pdf_pages = load_pdf(pdf_file)

    # Step 2: Create chunks
    chunks = create_chunks(pdf_pages, pdf_file)

    # Step 3: Store chunks in ChromaDB
    store_chunks(chunks)

    # Step 4: Ask questions
    while True:

        query = input(
            "\nAsk something about your PDF (exit to quit): "
        )

        if query.lower() == "exit":
            break

        result = rag_pipeline(query)

        print("\nAI Answer:")
        print(result["answer"])

        print("\nSources:")

        unique_sources = {
            (source["source"], source["page"])
            for source in result["sources"]
        }

        for source, page in sorted(unique_sources):
            print(f"- {source}, Page {page}")