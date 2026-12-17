import chromadb

from .embedding_service import generate_embeddings


chroma_client = chromadb.PersistentClient(
    path="./chroma_db"
)

collection = chroma_client.get_or_create_collection(
    name="pdf_documents"
)


def store_chunks(chunks):

    ids = [chunk["id"] for chunk in chunks]

    documents = [chunk["text"] for chunk in chunks]

    metadatas = [chunk["metadata"] for chunk in chunks]

    embeddings = generate_embeddings(documents)

    collection.add(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas
    )

    return len(ids)



def retrieve_chunks(query, top_k=3, document_id=None):

    # Generate query embedding
    query_embedding = generate_embeddings([query])

    # Prepare search parameters
    search_params = {
        "query_embeddings": query_embedding,
        "n_results": top_k
    }

    # Restrict search to a particular PDF if requested
    if document_id:
        search_params["where"] = {
            "document_id": document_id
        }

    # Search ChromaDB
    results = collection.query(**search_params)

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    context_parts = []
    sources = []

    MAX_DISTANCE = 1.5

    for document, metadata, distance in zip(
        documents, metadatas, distances
    ):

        if distance > MAX_DISTANCE:
            continue

        context_parts.append(
            f"[Source: {metadata['source']}, "
            f"Page: {metadata['page']}]\n{document}"
        )

        sources.append({
            "source": metadata["source"],
            "page": metadata["page"],
            "document_id": metadata["document_id"],
            "distance": distance
        })

    context = "\n\n".join(context_parts)

    return context, sources