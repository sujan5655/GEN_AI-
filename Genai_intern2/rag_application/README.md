# PDF-Based Retrieval-Augmented Generation (RAG) Application

A simple Retrieval-Augmented Generation (RAG) application built with **FastAPI, ChromaDB, Sentence Transformers, and Groq**. It allows users to upload PDF documents, extract and process their content, and ask questions using natural language.

The application retrieves relevant information from uploaded documents and uses a Large Language Model (LLM) to generate context-aware answers with source references.

## Features

- **PDF Upload:** Upload PDF documents through a REST API.
- **Text Extraction:** Extract text and page numbers using PyPDF.
- **Text Chunking:** Split documents into smaller chunks using RecursiveCharacterTextSplitter.
- **Embeddings:** Generate vector embeddings using Sentence Transformers (`all-MiniLM-L6-v2`).
- **Vector Storage:** Store document chunks, embeddings, and metadata in ChromaDB.
- **Semantic Search:** Retrieve relevant document chunks based on user questions.
- **AI Answer Generation:** Generate answers using Groq LLM.
- **Source Citations:** Return PDF filenames and page numbers with generated answers.
- **Relevance Filtering:** Filter retrieved chunks using ChromaDB distance.
- **Error Handling:** Handle invalid file types, missing document content, and questions without relevant context.
- **Document-Specific Retrieval:** Search within a particular uploaded PDF using its document ID.

## Technology Stack

| Technology               | Purpose                     |
| ------------------------ | --------------------------- |
| Python                   | Main programming language   |
| FastAPI                  | REST API development        |
| ChromaDB                 | Vector database             |
| Sentence Transformers    | Text embedding generation   |
| all-MiniLM-L6-v2         | Embedding model             |
| Groq API                 | LLM-based answer generation |
| PyPDF                    | PDF text extraction         |
| LangChain Text Splitters | Document chunking           |
| Pydantic                 | Request validation          |
| Uvicorn                  | ASGI application server     |

## Project Structure

```text
rag_application/
│
├── app/
│   ├── __init__.py
│   ├── main.py
│   ├── config.py
│   │
│   ├── services/
│   │   ├── __init__.py
│   │   ├── pdf_service.py
│   │   ├── embedding_service.py
│   │   ├── vector_service.py
│   │   └── rag_service.py
│   │
│   └── schemas/
│       ├── __init__.py
│       └── rag_schema.py
│
├── uploads/
├── chroma_db/
├── .env
├── .gitignore
├── requirements.txt
└── README.md
```

## Getting Started

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd rag_application
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

On Linux or macOS:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

If you haven't generated `requirements.txt`, install the dependencies:

```bash
pip install fastapi uvicorn python-multipart pydantic
pip install chromadb sentence-transformers
pip install pypdf langchain-text-splitters
pip install groq python-dotenv
```

### 4. Configure environment variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
```

Replace the placeholder with your Groq API key.

**Important:** Never commit your `.env` file or expose your API key publicly.

### 5. Run the application

From the project root:

```bash
uvicorn app.main:app --reload
```

The API will be available at:

```text
http://127.0.0.1:8000
```

## API Endpoints

| Method | Endpoint                   | Description                            |
| ------ | -------------------------- | -------------------------------------- |
| GET    | `/`                        | Welcome message                        |
| GET    | `/health`                  | Check API health                       |
| POST   | `/documents/upload`        | Upload and process a PDF               |
| POST   | `/chat`                    | Ask questions about uploaded documents |
| GET    | `/documents`               | List indexed documents                 |
| GET    | `/documents/{document_id}` | Retrieve document details              |

### 1. Upload a PDF

**Endpoint:**

```http
POST /documents/upload
```

Upload a PDF using Swagger UI.

Example response:

```json
{
  "message": "PDF processed and indexed successfully",
  "document_id": "your-document-id",
  "filename": "programming_and_ai_guide.pdf",
  "total_pages": 7,
  "total_chunks": 21,
  "stored_chunks": 21
}
```

### 2. Ask a Question

**Endpoint:**

```http
POST /chat
```

Request:

```json
{
  "question": "Explain how Django handles database operations.",
  "document_id": "your-document-id"
}
```

Example response:

```json
{
  "question": "Explain how Django handles database operations.",
  "answer": "Django handles database operations through its Object-Relational Mapper (ORM)...",
  "sources": [
    {
      "source": "programming_and_ai_guide.pdf",
      "page": 2,
      "document_id": "your-document-id",
      "distance": 0.7298
    }
  ]
}
```

### 3. Handling Questions Without Relevant Context

If the uploaded documents do not contain relevant information, the application returns a fallback response rather than generating an answer from unrelated context.

Example request:

```json
{
  "question": "Who is the president of Nepal?",
  "document_id": "your-document-id"
}
```

Example response:

```json
{
  "question": "Who is the president of Nepal?",
  "answer": "I could not find relevant information in the provided documents.",
  "sources": []
}
```

## RAG Pipeline

The application follows these steps:

1. **Document Upload:** The user uploads a PDF.
2. **Text Extraction:** PyPDF extracts text from each page.
3. **Chunking:** RecursiveCharacterTextSplitter divides the extracted text into smaller chunks.
4. **Embedding Generation:** Sentence Transformers converts text chunks into numerical vectors.
5. **Vector Storage:** ChromaDB stores the vectors, document text, and metadata.
6. **Query Embedding:** The user's question is converted into an embedding.
7. **Semantic Retrieval:** ChromaDB retrieves the most relevant document chunks.
8. **Relevance Filtering:** Retrieved chunks are filtered using a distance threshold.
9. **Answer Generation:** Groq generates an answer using the retrieved context.
10. **Source Citation:** The API returns the answer with source filenames and page numbers.

## Testing

The application was tested using the following questions:

| Question                                                           | Expected Result                | Status |
| ------------------------------------------------------------------ | ------------------------------ | ------ |
| Explain how Django handles database operations.                    | Relevant answer with citations | Passed |
| What is an embedding?                                              | Relevant answer with citations | Passed |
| Explain how React components work.                                 | Relevant answer with citations | Passed |
| Who is the president of Nepal?                                     | No relevant information found  | Passed |
| What is the difference between machine learning and deep learning? | No relevant information found  | Passed |

## Future Improvements

- Add a frontend interface using React or Streamlit.
- Implement document deletion and management.
- Add support for more document formats.
- Improve retrieval using metadata filtering and reranking.
- Experiment with different chunk sizes and retrieval strategies.
- Evaluate retrieval quality and answer faithfulness.
- Add chat history and conversational memory.
- Implement authentication and user-specific document access.

## Learning Outcomes

Through this project, I gained practical experience with:

- Understanding and implementing Retrieval-Augmented Generation.
- Working with text embeddings and semantic search.
- Using ChromaDB as a vector database.
- Integrating Large Language Models through the Groq API.
- Building REST APIs with FastAPI.
- Processing PDF documents and preserving source metadata.
- Implementing basic retrieval filtering and error handling.

---

**Project:** PDF-Based RAG Application  
**Focus:** Generative AI, RAG, Embeddings, Vector Databases, and FastAPI
