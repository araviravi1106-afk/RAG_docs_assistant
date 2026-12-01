
import os
import shutil
import uuid

from pathlib import Path

from fastapi import (
    FastAPI,
    UploadFile,
    File,
    Form,
    HTTPException
)

from pydantic import BaseModel

# Import existing RAG functions
from ingestion import ingest_document
from llm import generate_answer


# ==========================================
# FASTAPI APPLICATION
# ==========================================

app = FastAPI(
    title="Advanced RAG Document Assistant",
    description="API for document upload and RAG-based question answering",
    version="1.0.0"
)


# ==========================================
# CONFIGURATION
# ==========================================

UPLOAD_FOLDER = Path("uploads")

UPLOAD_FOLDER.mkdir(
    parents=True,
    exist_ok=True
)

ALLOWED_EXTENSIONS = {
    ".txt",
    ".pdf",
    ".docx",
    ".csv",
    ".xlsx",
    ".json"
}

MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB


# ==========================================
# REQUEST MODEL
# ==========================================

class ChatRequest(BaseModel):

    question: str


# ==========================================
# ROOT ENDPOINT
# ==========================================

@app.get("/")
def home():

    return {
        "message": "Welcome to Advanced RAG Document Assistant API",
        "documentation": "/docs",
        "status": "running"
    }


# ==========================================
# HEALTH CHECK API
# ==========================================

@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "message": "RAG API is running successfully"
    }


# ==========================================
# DOCUMENT UPLOAD API
# ==========================================

@app.post("/upload")
def upload_document(
    file: UploadFile = File(...),
    access_mode: str = Form("private")
):

    # Check file extension
    extension = Path(file.filename or "").suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:

        raise HTTPException(
            status_code=400,
            detail="Unsupported file format"
        )

    # Validate access mode
    access_mode = access_mode.lower()

    if access_mode not in ["public", "private"]:

        raise HTTPException(
            status_code=400,
            detail="Access mode must be public or private"
        )

    # Generate unique filename
    safe_filename = Path(file.filename).name

    unique_filename = (
        f"{uuid.uuid4().hex}_{safe_filename}"
    )

    file_path = UPLOAD_FOLDER / unique_filename

    try:

        # Save uploaded document with size limit
        total_size = 0

        with open(file_path, "wb") as buffer:

            while True:

                chunk = file.file.read(1024 * 1024)

                if not chunk:
                    break

                total_size += len(chunk)

                if total_size > MAX_FILE_SIZE:

                    raise HTTPException(
                        status_code=413,
                        detail="File size exceeds 10 MB limit"
                    )

                buffer.write(chunk)

        if total_size == 0:

            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty"
            )

        # Process document using existing ingestion.py
        ingest_document(
            str(file_path),
            access_mode=access_mode
        )

        return {
            "status": "success",
            "message": "Document uploaded and processed successfully",
            "filename": safe_filename,
            "access_mode": access_mode
        }

    except HTTPException:
        raise

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Document processing failed: {str(error)}"
        )

    finally:

        file.file.close()


# ==========================================
# CHAT API
# ==========================================

@app.post("/chat")
def chat(request: ChatRequest):

    # Validate question
    question = request.question.strip()

    if not question:

        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty"
        )

    try:

        # Call existing RAG pipeline
        result = generate_answer(question)

        return {
            "status": "success",
            "question": question,
            "answer": result["answer"],
            "sources": result["sources"],
            "images": result["images"]
        }

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Answer generation failed: {str(error)}"
        )


# ==========================================
# APPLICATION INFORMATION
# ==========================================

@app.get("/info")
def application_info():

    return {
        "application": "Advanced RAG Document Assistant",
        "version": "1.0.0",
        "features": [
            "Document Upload",
            "Semantic Search",
            "BM25 Keyword Search",
            "Reciprocal Rank Fusion",
            "Groq LLM Integration",
            "Image Search"
        ],
        "supported_formats": list(ALLOWED_EXTENSIONS)
    }
