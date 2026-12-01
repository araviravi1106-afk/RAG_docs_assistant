
import requests

API_URL = "https://rag-docs-assistant-plfx.onrender.com"


# ==================================
# CHECK FASTAPI CONNECTION
# ==================================

def check_api_connection():

    try:
        response = requests.get(
            f"{API_URL}/health",
            timeout=5
        )

        response.raise_for_status()

        return True

    except requests.RequestException:
        return False


# ==================================
# UPLOAD DOCUMENT
# ==================================

def upload_document_api(uploaded_file, access_mode="private"):

    files = {
        "file": (
            uploaded_file.name,
            uploaded_file.getvalue(),
            uploaded_file.type or "application/octet-stream"
        )
    }

    data = {
        "access_mode": access_mode
    }

    response = requests.post(
        f"{API_URL}/upload",
        files=files,
        data=data,
        timeout=180
    )

    response.raise_for_status()

    return response.json()


# ==================================
# ASK QUESTION
# ==================================

def ask_question_api(question):

    response = requests.post(
        f"{API_URL}/chat",
        json={
            "question": question
        },
        timeout=180
    )

    response.raise_for_status()

    return response.json()
