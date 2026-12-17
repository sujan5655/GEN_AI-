import chromadb
from sentence_transformers import SentenceTransformer

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Create ChromaDB client
client = chromadb.PersistentClient(
    path="./chroma_db"
)

# Create collection
collection = client.get_or_create_collection(
    name="learning_documents"
)
documents = [
    "Python is a popular programming language.",
    "Django is a Python framework for web development.",
    "React is a JavaScript library for frontend development.",
    "Machine learning allows computers to learn from data.",
    "FastAPI is used to build Python APIs.",
    "Deep learning uses neural networks.",
]

# Generate embeddings
embeddings = model.encode(documents).tolist()

# Insert into ChromaDB
collection.add(
    ids=["doc1", "doc2", "doc3", "doc4", "doc5", "doc6"],
    documents=documents,
    embeddings=embeddings
)

print("Documents successfully added!")

def semantic_search(query, top_k=3):

    # Generate query embedding
    query_embedding = model.encode([query]).tolist()

    # Search in vector database
    results = collection.query(
        query_embeddings=query_embedding,
        n_results=top_k
    )

    return results


# Test search
query = "How can I build websites using Python?"

results = semantic_search(query)

print(results["documents"])
print(results["distances"])