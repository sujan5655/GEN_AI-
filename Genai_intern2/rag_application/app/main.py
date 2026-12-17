from fastapi import FastAPI, UploadFile, File, HTTPException
from pathlib import Path
import shutil
from uuid import uuid4
from .services.pdf_service import load_pdf, create_chunks
from .services.vector_service import store_chunks

from .schemas.rag_schema import ChatRequest
from .services.rag_service import ask_question
app = FastAPI(
    title="PDF RAG Application",
    description="A Retrieval-Augmented Generation API for PDF documents",
    version="1.0.0"
)

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)


@app.get("/")
def home():
    return {
        "message": "Welcome to PDF RAG API",
        "status": "running"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy"
    }

@app.post("/documents/upload")
async def upload_pdf(file: UploadFile = File(...)):

    if Path(file.filename).suffix.lower() != ".pdf":
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are allowed."
        )

    # Generate a unique document ID
    document_id = str(uuid4())

    # Create a unique stored filename
    stored_filename = f"{document_id}.pdf"

    file_path = UPLOAD_DIR / stored_filename

    try:
        # Save uploaded PDF
        with file_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # Extract PDF text
        pages = load_pdf(str(file_path))

        if not pages:
            raise HTTPException(
                status_code=400,
                detail="No extractable text found in PDF."
            )

        # Create chunks
        chunks = create_chunks(
            pages=pages,
            source=file.filename,
            document_id=document_id
        )
        stored_chunks = store_chunks(chunks)

        return {
    "message": "PDF processed and indexed successfully",
    "document_id": document_id,
    "filename": file.filename,
    "total_pages": len(pages),
    "total_chunks": len(chunks),
    "stored_chunks": stored_chunks
}
    except HTTPException:
        file_path.unlink(missing_ok=True)
        raise

    except Exception as e:
        file_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=500,
            detail=f"PDF processing failed: {str(e)}"
        )

    finally:
        await file.close()

@app.post("/chat")
def chat(request: ChatRequest):

    result = ask_question(
        query=request.question,
        document_id=request.document_id
    )

    return result