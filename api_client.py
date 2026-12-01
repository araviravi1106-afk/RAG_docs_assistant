
import os
import requests
import streamlit as st


# ==================================
# API CONFIGURATION
# ==================================

API_URL = (
    st.secrets.get(
        "API_URL",
        os.getenv(
            "API_URL",
            "http://127.0.0.1:8000"
        )
    )
).rstrip("/")


# ==================================
# CHECK FASTAPI CONNECTION
# ==================================

def check_api_connection():

    try:
        response = requests.get(
            f"{API_URL}/health",
            timeout=(15, 30)
        )

        response.raise_for_status()

        return True

    except requests.RequestException as e:

        print(f"API Connection Error: {e}")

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

    try:

        response = requests.post(
            f"{API_URL}/upload",
            files=files,
            data=data,
            timeout=(30, 600)
        )

        response.raise_for_status()

        return response.json()

    except requests.RequestException as e:

        raise RuntimeError(
            f"Document upload failed: {str(e)}"
        ) from e


# ==================================
# ASK QUESTION
# ==================================

def ask_question_api(question):

    try:

        response = requests.post(
            f"{API_URL}/chat",
            json={
                "question": question
            },
            timeout=(30, 600)
        )

        response.raise_for_status()

        return response.json()

    except requests.RequestException as e:

        raise RuntimeError(
            f"Chat request failed: {str(e)}"
        ) from e
