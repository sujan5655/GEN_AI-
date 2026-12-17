from ..config import groq_client, GROQ_MODEL
from .vector_service import retrieve_chunks


def generate_answer(query, context):

    response = groq_client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {
                "role": "system",
                "content": """
                You are a helpful AI assistant.

                Answer using ONLY the provided context.

                If the answer is not available in the context,
                say:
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

    return response.choices[0].message.content


def ask_question(query, document_id=None):

    # Retrieve relevant context
    context, sources = retrieve_chunks(
        query=query,
        top_k=3,
        document_id=document_id
    )

    # Handle missing relevant context
    if not context:
        return {
            "question": query,
            "answer": "I could not find relevant information in the provided documents.",
            "sources": []
        }

    # Generate answer
    answer = generate_answer(query, context)

    return {
        "question": query,
        "answer": answer,
        "sources": sources
    }