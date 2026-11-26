
import re
import json

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

from rank_bm25 import BM25Okapi

from ingestion import (
    DB_PATH,
    COLLECTION_NAME,
    EMBEDDING_MODEL
)


# ==========================================
# 1. EMBEDDING MODEL
# ==========================================

def get_embedding_model():

    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL
    )


# ==========================================
# 2. CONNECT TO VECTOR DATABASE
# ==========================================

def get_vector_db():

    embeddings = get_embedding_model()

    vector_db = Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=DB_PATH,
        embedding_function=embeddings
    )

    return vector_db


# ==========================================
# 3. GET ALL STORED DOCUMENTS
# ==========================================

def get_all_documents(vector_db):

    data = vector_db.get(
        include=["documents", "metadatas"]
    )

    documents = []

    contents = data.get("documents") or []
    metadatas = data.get("metadatas") or []

    for content, metadata in zip(contents, metadatas):

        metadata = metadata or {}

        # Missing access mode defaults to Private.
        metadata.setdefault("access_mode", "private")

        document = Document(
            page_content=content,
            metadata=metadata
        )

        documents.append(document)

    return documents


# ==========================================
# 4. DOCUMENT UNIQUE KEY
# ==========================================

def get_document_key(document):

    metadata = json.dumps(
        document.metadata,
        sort_keys=True,
        default=str
    )

    return (
        document.page_content
        + metadata
    )


# ==========================================
# 5. TEXT TOKENIZATION
# ==========================================

def tokenize_text(text):

    return re.findall(
        r"\b\w+\b",
        text.lower()
    )


# ==========================================
# 6. KEYWORD SEARCH - BM25
# ==========================================

def keyword_search(
    query,
    documents,
    k=3
):

    if not documents:
        return []

    tokenized_corpus = [

        tokenize_text(doc.page_content)

        for doc in documents

    ]

    tokenized_query = tokenize_text(query)

    if not tokenized_query:
        return []

    bm25 = BM25Okapi(tokenized_corpus)

    scores = bm25.get_scores(
        tokenized_query
    )

    ranked_results = sorted(

        zip(documents, scores),

        key=lambda item: item[1],

        reverse=True

    )

    results = []

    for document, score in ranked_results:

        if score > 0:

            results.append(document)

        if len(results) >= k:
            break

    return results


# ==========================================
# 7. RECIPROCAL RANK FUSION
# ==========================================

def reciprocal_rank_fusion(

    semantic_results,

    keyword_results,

    k=3

):

    fused_scores = {}

    document_map = {}

    rrf_constant = 60


    # --------------------------------------
    # Semantic Search Ranking
    # --------------------------------------

    for rank, document in enumerate(

        semantic_results,

        start=1

    ):

        key = get_document_key(document)

        fused_scores[key] = (
            fused_scores.get(key, 0)
            + 1 / (rrf_constant + rank)
        )

        document_map[key] = document


    # --------------------------------------
    # Keyword Search Ranking
    # --------------------------------------

    for rank, document in enumerate(

        keyword_results,

        start=1

    ):

        key = get_document_key(document)

        fused_scores[key] = (
            fused_scores.get(key, 0)
            + 1 / (rrf_constant + rank)
        )

        document_map[key] = document


    # --------------------------------------
    # Sort Combined Results
    # --------------------------------------

    ranked_keys = sorted(

        fused_scores,

        key=lambda key: fused_scores[key],

        reverse=True

    )

    final_results = []

    for key in ranked_keys[:k]:

        final_results.append((

            document_map[key],

            fused_scores[key]

        ))

    return final_results


# ==========================================
# 8. HYBRID SEARCH
# ==========================================

def hybrid_search(

    query,

    k=3

):

    vector_db = get_vector_db()

    all_documents = get_all_documents(
        vector_db
    )

    if not all_documents:
        return []


    # --------------------------------------
    # Semantic Search
    # --------------------------------------

    semantic_results = vector_db.similarity_search(

        query=query,

        k=min(k, len(all_documents))

    )


    # --------------------------------------
    # Keyword Search
    # --------------------------------------

    keyword_results = keyword_search(

        query=query,

        documents=all_documents,

        k=k

    )


    # --------------------------------------
    # Combine Using RRF
    # --------------------------------------

    final_results = reciprocal_rank_fusion(

        semantic_results=semantic_results,

        keyword_results=keyword_results,

        k=k

    )

    return final_results


# ==========================================
# 9. RETRIEVE DOCUMENTS
# ==========================================

def retrieve_documents(

    query,

    k=3

):

    results = hybrid_search(

        query=query,

        k=k

    )

    retrieved_documents = []

    for document, score in results:

        metadata = document.metadata or {}

        access_mode = metadata.get(
            "access_mode",
            "private"
        )

        retrieved_documents.append({

            "document": document,

            "content": document.page_content,

            "metadata": metadata,

            "hybrid_score": score,

            "access_mode": access_mode

        })

    return retrieved_documents


# ==========================================
# 10. TEST RETRIEVAL
# ==========================================

if __name__ == "__main__":

    query = input(
        "\nEnter your search query: "
    )

    results = retrieve_documents(

        query=query,

        k=3

    )

    print("\n========== SEARCH RESULTS ==========\n")

    if not results:

        print("No relevant documents found.")

    for index, result in enumerate(

        results,

        start=1

    ):

        print(f"\nRESULT {index}")

        print("--------------------------")

        print(
            "Source:",
            result["metadata"].get(
                "source",
                "Unknown"
            )
        )

        print(
            "Access Mode:",
            result["access_mode"]
        )

        print(
            "Hybrid Score:",
            round(result["hybrid_score"], 5)
        )

        print(
            "Content:",
            result["content"][:500]
        )

        print("\n")
