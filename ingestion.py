
import os
import hashlib

from langchain_community.document_loaders import (
    TextLoader,
    PyPDFLoader,
    Docx2txtLoader,
    CSVLoader,
    UnstructuredExcelLoader,
    JSONLoader
)

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


# ==========================================
# 1. CONFIGURATION
# ==========================================

DB_PATH = "chroma_db"

COLLECTION_NAME = "rag_documents"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

CHUNK_SIZE = 500

CHUNK_OVERLAP = 100


# ==========================================
# 2. GENERATE FILE HASH
# ==========================================

def generate_file_hash(file_path):

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:

        for block in iter(
            lambda: file.read(4096),
            b""
        ):

            sha256.update(block)

    return sha256.hexdigest()


# ==========================================
# 3. LOAD DOCUMENT
# ==========================================

def load_document(file_path):

    extension = os.path.splitext(
        file_path
    )[1].lower()

    if extension == ".txt":

        loader = TextLoader(
            file_path,
            encoding="utf-8"
        )

    elif extension == ".pdf":

        loader = PyPDFLoader(file_path)

    elif extension == ".docx":

        loader = Docx2txtLoader(file_path)

    elif extension == ".csv":

        loader = CSVLoader(file_path)

    elif extension == ".xlsx":

        loader = UnstructuredExcelLoader(
            file_path,
            mode="elements"
        )

    elif extension == ".json":

        loader = JSONLoader(
            file_path,
            jq_schema=".",
            text_content=False
        )

    else:

        raise ValueError(
            f"Unsupported file format: {extension}"
        )

    documents = loader.load()

    if not documents:

        raise ValueError(
            "No readable content found in document."
        )

    # Add metadata to every document
    for document in documents:

        document.metadata["source"] = os.path.basename(
            file_path
        )

        document.metadata["file_type"] = extension.replace(
            ".",
            ""
        )

    return documents


# ==========================================
# 4. SPLIT DOCUMENT INTO CHUNKS
# ==========================================

def split_document(documents):

    text_splitter = RecursiveCharacterTextSplitter(

        chunk_size=CHUNK_SIZE,

        chunk_overlap=CHUNK_OVERLAP,

        length_function=len

    )

    chunks = text_splitter.split_documents(
        documents
    )

    return chunks


# ==========================================
# 5. INITIALIZE EMBEDDING MODEL
# ==========================================

def get_embedding_model():

    embeddings = HuggingFaceEmbeddings(

        model_name=EMBEDDING_MODEL

    )

    return embeddings


# ==========================================
# 6. CONNECT TO CHROMADB
# ==========================================

def get_vector_db():

    embeddings = get_embedding_model()

    vector_db = Chroma(

        collection_name=COLLECTION_NAME,

        embedding_function=embeddings,

        persist_directory=DB_PATH

    )

    return vector_db


# ==========================================
# 7. GENERATE UNIQUE CHUNK IDS
# ==========================================

def generate_chunk_ids(chunks, file_hash):

    chunk_ids = []

    for index, chunk in enumerate(chunks):

        source = chunk.metadata.get(
            "source",
            "unknown"
        )

        page = chunk.metadata.get(
            "page",
            0
        )

        content = chunk.page_content

        unique_string = (

            f"{source}_"
            f"{file_hash}_"
            f"{page}_"
            f"{index}_"
            f"{content}"

        )

        chunk_hash = hashlib.sha256(

            unique_string.encode("utf-8")

        ).hexdigest()

        chunk_ids.append(chunk_hash)

    return chunk_ids


# ==========================================
# 8. DELETE OLD CHUNKS OF SAME FILE
# ==========================================

def delete_existing_document(vector_db, file_name):

    existing_data = vector_db.get(

        where={
            "source": file_name
        },

        include=["metadatas"]

    )

    existing_ids = existing_data.get(
        "ids",
        []
    )

    if existing_ids:

        vector_db.delete(
            ids=existing_ids
        )

        print(
            f"Deleted {len(existing_ids)} old chunks."
        )


# ==========================================
# 9. STORE EMBEDDINGS
# ==========================================

def store_embeddings(chunks, file_hash):

    if not chunks:

        raise ValueError(
            "No chunks available for embedding."
        )

    vector_db = get_vector_db()

    # Get source filename
    file_name = chunks[0].metadata.get(
        "source",
        "unknown"
    )

    # Remove previous version of this file
    delete_existing_document(
        vector_db,
        file_name
    )

    # Generate unique chunk IDs
    chunk_ids = generate_chunk_ids(
        chunks,
        file_hash
    )

    # Store chunks and embeddings
    vector_db.add_documents(

        documents=chunks,

        ids=chunk_ids

    )

    return vector_db


# ==========================================
# 10. MAIN INGESTION FUNCTION
# ==========================================

def ingest_document(file_path, access_mode="private"):

    if not os.path.exists(file_path):

        raise FileNotFoundError(
            f"File not found: {file_path}"
        )

    access_mode = access_mode.lower().strip()

    if access_mode not in ["public", "private"]:

        raise ValueError(
            "Access mode must be public or private."
        )

    print("\n================================")
    print("DOCUMENT INGESTION STARTED")
    print("================================")

    file_name = os.path.basename(
        file_path
    )

    print("File:", file_name)

    print("Access mode:", access_mode)

    # Generate file hash
    file_hash = generate_file_hash(
        file_path
    )

    # Load document
    documents = load_document(
        file_path
    )

    print(
        "Loaded pages/documents:",
        len(documents)
    )

    # Split into chunks
    chunks = split_document(
        documents
    )

    if not chunks:

        raise ValueError(
            "Document splitting produced no chunks."
        )

    print(
        "Total chunks:",
        len(chunks)
    )

    # Add metadata to every chunk
    for chunk in chunks:

        chunk.metadata["source"] = file_name

        chunk.metadata["file_type"] = os.path.splitext(
            file_name
        )[1].replace(".", "").lower()

        chunk.metadata["file_hash"] = file_hash

        chunk.metadata["access_mode"] = access_mode

    # Store in ChromaDB
    vector_db = store_embeddings(
        chunks,
        file_hash
    )

    print("\n================================")
    print("DOCUMENT INGESTION COMPLETED")
    print("================================")

    print("File:", file_name)

    print("Access mode:", access_mode)

    print("Total chunks stored:", len(chunks))

    return vector_db


# ==========================================
# 11. TEST INGESTION
# ==========================================

if __name__ == "__main__":

    file_path = "uploads/sample.txt"

    ingest_document(

        file_path=file_path,

        access_mode="private"

    )
