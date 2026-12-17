from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# 1. Load the embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# 2. Sample dataset
documents = [
    "Python is a popular programming language.",
    "Machine learning allows computers to learn from data.",
    "Django is a Python framework used for web development.",
    "React is a JavaScript library for building user interfaces.",
    "Deep learning uses neural networks to solve complex problems.",
    "Football is one of the most popular sports in the world.",
    "FastAPI is a Python framework for building APIs.",
    "Natural language processing helps computers understand human language."
]

# 3. Generate embeddings for documents
document_embeddings = model.encode(documents)

# 4. Semantic search function
def semantic_search(query, top_k=3):

    # Convert query into embedding
    query_embedding = model.encode([query])

    # Calculate cosine similarity
    similarities = cosine_similarity(
        query_embedding,
        document_embeddings
    )[0]

    # Rank documents by similarity
    ranked_indices = np.argsort(similarities)[::-1]

    # Return top results
    results = []

    for index in ranked_indices[:top_k]:
        results.append({
            "document": documents[index],
            "score": float(similarities[index])
        })

    return results


# 5. Interactive search
while True:
    query = input("\nEnter your search query (or 'exit'): ")

    if query.lower() == "exit":
        break

    results = semantic_search(query)

    print("\nMost relevant documents:")

    for i, result in enumerate(results, start=1):
        print(f"\n{i}. {result['document']}")
        print(f"Similarity Score: {result['score']:.4f}")
