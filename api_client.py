
import os
import requests
import streamlit as st


# ==========================================
# 1. API CONFIGURATION
# ==========================================

DEFAULT_API_URL = "http://127.0.0.1:8000"


def get_config(key, default=None):

    try:
        value = st.secrets.get(key)

        if value:
            return value

    except Exception:
        pass

    return os.getenv(key, default)


API_URL = get_config(
    "API_URL",
    DEFAULT_API_URL
).rstrip("/")

API_KEY = get_config("API_KEY", "")


# ==========================================
# 2. REQUEST CONFIGURATION
# ==========================================

CONNECT_TIMEOUT = 30
READ_TIMEOUT = 600

TIMEOUT = (
    CONNECT_TIMEOUT,
    READ_TIMEOUT
)


# ==========================================
# 3. AUTHENTICATION HEADERS
# ==========================================

def get_headers():

    headers = {
        "Accept": "application/json"
    }

    if API_KEY:
        headers["x-api-key"] = API_KEY

    return headers


# ==========================================
# 4. COMMON RESPONSE HANDLING
# ==========================================

def handle_response(response, operation):

    try:
        response.raise_for_status()

    except requests.HTTPError as error:

        status = response.status_code
        detail = response.text[:1500]

        raise RuntimeError(
            f"{operation} failed "
            f"(HTTP {status}): {detail}"
        ) from error

    try:
        return response.json()

    except ValueError as error:

        raise RuntimeError(
            f"{operation}: Backend returned invalid JSON."
        ) from error


# ==========================================
# 5. CHECK FASTAPI CONNECTION
# ==========================================

def check_api_connection():

    try:

        response = requests.get(
            f"{API_URL}/health",
            headers=get_headers(),
            timeout=(15, 30)
        )

        response.raise_for_status()

        return True

    except requests.RequestException as error:

        print("API Connection Error:", error)

        return False


# ==========================================
# 6. UPLOAD DOCUMENT
# ==========================================

def upload_document_api(uploaded_file):

    files = {
        "file": (
            uploaded_file.name,
            uploaded_file.getvalue(),
            uploaded_file.type or "application/octet-stream"
        )
    }

    try:

        response = requests.post(
            f"{API_URL}/upload",
            headers=get_headers(),
            files=files,
            timeout=TIMEOUT
        )

        return handle_response(
            response,
            "Document upload"
        )

    except requests.Timeout as error:

        raise RuntimeError(
            "Document upload timed out. "
            "Please try again."
        ) from error

    except requests.RequestException as error:

        raise RuntimeError(
            f"Cannot connect to FastAPI: {str(error)}"
        ) from error


# ==========================================
# 7. AGENTIC RAG CHAT API
# ==========================================

def ask_question_api(
    question,
    mode="smart",
    chat_history=None
):

    if not question or not question.strip():

        raise ValueError(
            "Question cannot be empty."
        )

    if mode not in ["smart", "documents_only"]:

        raise ValueError(
            "Invalid mode. Use smart or documents_only."
        )

    if chat_history is None:
        chat_history = []

    payload = {
        "question": question.strip(),
        "mode": mode,
        "chat_history": chat_history
    }

    try:

        response = requests.post(
            f"{API_URL}/chat",
            headers=get_headers(),
            json=payload,
            timeout=TIMEOUT
        )

        return handle_response(
            response,
            "Chat request"
        )

    except requests.Timeout as error:

        raise RuntimeError(
            "Chat request timed out. "
            "Please try again."
        ) from error

    except requests.RequestException as error:

        raise RuntimeError(
            f"Cannot connect to FastAPI: {str(error)}"
        ) from error


# ==========================================
# 8. GET API INFORMATION
# ==========================================

def get_api_info():

    try:

        response = requests.get(
            f"{API_URL}/info",
            headers=get_headers(),
            timeout=(15, 30)
        )

        return handle_response(
            response,
            "API information request"
        )

    except requests.RequestException as error:

        raise RuntimeError(
            f"Unable to retrieve API information: {str(error)}"
        ) from error


# ==========================================
# 9. GET API URL
# ==========================================

def get_api_url():

    return API_URL
