
import logging
import uuid
import shutil

from pathlib import Path

from fastapi import (
    FastAPI,
    UploadFile,
    File,
    Form,
    HTTPException
)

from pydantic import BaseModel

# ==========================================
# IMPORT RAG FUNCTIONS
# ==========================================

from ingestion import ingest_document
from llm import generate_answer


# ==========================================
# LOGGING CONFIGURATION
# ==========================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger("uvicorn.error")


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
# HEALTH CHECK
# ==========================================

@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "message": "RAG API is running successfully"
    }


# ==========================================
# TEMPORARY UPLOAD DIAGNOSTIC ENDPOINT
# ==========================================

@app.post("/test-upload")
async def test_upload(file: UploadFile = File(...)):

    logger.info("TEST UPLOAD REQUEST RECEIVED")

    try:

        content = await file.read()

        logger.info(
            f"TEST FILE RECEIVED: {file.filename}"
        )

        logger.info(
            f"TEST FILE SIZE: {len(content)} bytes"
        )

        if not content:

            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty"
            )

        return {
            "status": "success",
            "filename": file.filename,
            "size": len(content),
            "message": "Basic file upload is working"
        }

    except HTTPException:
        raise

    except Exception:

        logger.exception("TEST UPLOAD FAILED")

        raise HTTPException(
            status_code=500,
            detail="Test upload failed"
        )

    finally:

        await file.close()


# ==========================================
# DOCUMENT UPLOAD API
# ==========================================

@app.post("/upload")
def upload_document(
    file: UploadFile = File(...),
    access_mode: str = Form("private")
):

    file_path = None

    try:

        logger.info("========== UPLOAD REQUEST RECEIVED ==========")

        # --------------------------------------
        # VALIDATE FILENAME
        # --------------------------------------

        original_filename = file.filename or "uploaded_file"

        safe_filename = Path(original_filename).name

        extension = Path(safe_filename).suffix.lower()

        if extension not in ALLOWED_EXTENSIONS:

            raise HTTPException(
                status_code=400,
                detail="Unsupported file format"
            )

        # --------------------------------------
        # VALIDATE ACCESS MODE
        # --------------------------------------

        access_mode = access_mode.lower()

        if access_mode not in ["public", "private"]:

            raise HTTPException(
                status_code=400,
                detail="Access mode must be public or private"
            )

        # --------------------------------------
        # GENERATE UNIQUE FILE NAME
        # --------------------------------------

        unique_filename = (
            f"{uuid.uuid4().hex}_{safe_filename}"
        )

        file_path = UPLOAD_FOLDER / unique_filename

        # --------------------------------------
        # SAVE FILE IN CHUNKS
        # --------------------------------------

        logger.info("Saving uploaded document...")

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

        logger.info(
            f"File saved successfully: {safe_filename}"
        )

        logger.info(
            f"File size: {total_size} bytes"
        )

        # --------------------------------------
        # DOCUMENT INGESTION
        # --------------------------------------

        logger.info("Starting document ingestion...")

        logger.info(
            "Calling ingest_document()"
        )

        ingest_document(
            str(file_path),
            access_mode=access_mode
        )

        logger.info(
            "Document ingestion completed successfully!"
        )

        # --------------------------------------
        # SUCCESS RESPONSE
        # --------------------------------------

        return {
            "status": "success",
            "message": "Document uploaded and processed successfully",
            "filename": safe_filename,
            "access_mode": access_mode,
            "file_size": total_size
        }

    except HTTPException:

        logger.warning(
            "UPLOAD REQUEST REJECTED"
        )

        if file_path and file_path.exists():

            file_path.unlink()

        raise

    except Exception:

        logger.exception(
            "DOCUMENT INGESTION FAILED"
        )

        if file_path and file_path.exists():

            file_path.unlink()

        raise HTTPException(
            status_code=500,
            detail="Document processing failed. Check backend logs."
        )

    finally:

        file.file.close()


# ==========================================
# CHAT API
# ==========================================

@app.post("/chat")
def chat(request: ChatRequest):

    logger.info("CHAT REQUEST RECEIVED")

    question = request.question.strip()

    if not question:

        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty"
        )

    try:

        logger.info("Generating RAG answer...")

        result = generate_answer(question)

        logger.info("Answer generated successfully!")

        return {
            "status": "success",
            "question": question,
            "answer": result["answer"],
            "sources": result["sources"],
            "images": result["images"]
        }

    except Exception:

        logger.exception(
            "ANSWER GENERATION FAILED"
        )

        raise HTTPException(
            status_code=500,
            detail="Answer generation failed. Check backend logs."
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
