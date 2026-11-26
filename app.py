
import os
import streamlit as st

from ingestion import ingest_document
from llm import generate_answer


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="RAG Document Assistant",
    page_icon="📚",
    layout="wide"
)


# ==========================================
# 2. CONFIGURATION
# ==========================================

UPLOAD_FOLDER = "uploads"

SUPPORTED_FORMATS = [
    "txt",
    "pdf",
    "docx",
    "csv",
    "xlsx",
    "json"
]

os.makedirs(UPLOAD_FOLDER, exist_ok=True)


# ==========================================
# 3. SESSION STATE
# ==========================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "processed_files" not in st.session_state:
    st.session_state.processed_files = {}


# ==========================================
# 4. HELPER: DISPLAY SOURCES
# ==========================================

def display_sources(sources):

    if not sources:
        return

    with st.expander("📄 Retrieved Document Sources"):

        for index, source in enumerate(
            sources,
            start=1
        ):

            metadata = source.get("metadata", {})

            st.markdown(f"### Source {index}")

            st.write(
                "**Document:**",
                metadata.get("source", "Unknown")
            )

            access_mode = metadata.get(
                "access_mode",
                "private"
            )

            if access_mode == "public":

                st.success("🌐 Public document")

            else:

                st.info("🔒 Private document")

            score = source.get("hybrid_score", 0)

            st.caption(
                f"Hybrid Score: {score:.5f}"
            )

            st.write(
                source.get("content", "")
            )

            st.divider()


# ==========================================
# 5. HELPER: DISPLAY IMAGES
# ==========================================

def display_images(images):

    if not images:
        return

    st.subheader("🖼️ Relevant Web Images")

    columns = st.columns(
        min(len(images), 3)
    )

    for index, image in enumerate(images):

        with columns[index % len(columns)]:

            image_url = image.get("image_url")

            if image_url:

                try:

                    st.image(
                        image_url,
                        caption=image.get(
                            "title",
                            "Relevant image"
                        ),
                        use_container_width=True
                    )

                except Exception:

                    st.warning(
                        "Unable to display this image."
                    )

            source_url = image.get("source_url")

            if source_url:

                st.markdown(
                    f"[View original source]({source_url})"
                )


# ==========================================
# 6. APPLICATION HEADER
# ==========================================

st.title("📚 RAG Document Assistant")

st.caption(
    "Upload multiple documents, ask questions, "
    "and get AI-powered answers with relevant sources and images."
)

st.divider()


# ==========================================
# 7. SIDEBAR - DOCUMENT UPLOAD
# ==========================================

with st.sidebar:

    st.header("📂 Upload Documents")

    uploaded_files = st.file_uploader(

        "Choose your documents",

        type=SUPPORTED_FORMATS,

        accept_multiple_files=True

    )

    st.caption(
        "Select an access mode separately for each document."
    )

    # --------------------------------------
    # ACCESS MODE SELECTION
    # --------------------------------------

    access_modes = {}

    if uploaded_files:

        st.subheader("🔐 Document Access")

        for index, uploaded_file in enumerate(uploaded_files):

            file_name = uploaded_file.name

            st.markdown(f"**{file_name}**")

            access_modes[index] = st.radio(

                f"Access mode for {file_name}",

                options=["Private", "Public"],

                index=0,

                horizontal=True,

                key=f"access_{index}_{file_name}"

            )

            st.divider()

    # --------------------------------------
    # PROCESS DOCUMENTS
    # --------------------------------------

    if st.button(

        "🚀 Process Documents",

        use_container_width=True,

        disabled=not uploaded_files

    ):

        successful_files = []

        failed_files = []

        progress_bar = st.progress(0)

        status_text = st.empty()

        total_files = len(uploaded_files)

        for index, uploaded_file in enumerate(uploaded_files):

            file_name = uploaded_file.name

            status_text.write(
                f"Processing {file_name}..."
            )

            try:

                # Save uploaded file
                file_path = os.path.join(
                    UPLOAD_FOLDER,
                    file_name
                )

                with open(file_path, "wb") as file:

                    file.write(
                        uploaded_file.getvalue()
                    )

                # Get selected access mode
                access_mode = access_modes[index].lower()

                # Ingest document
                ingest_document(

                    file_path=file_path,

                    access_mode=access_mode

                )

                successful_files.append(file_name)

                st.session_state.processed_files[file_name] = {

                    "access_mode": access_mode,

                    "status": "Processed"

                }

            except Exception as error:

                failed_files.append({

                    "file": file_name,

                    "error": str(error)

                })

            progress_bar.progress(
                (index + 1) / total_files
            )

        status_text.empty()

        progress_bar.empty()

        # Display processing results
        if successful_files:

            st.success(
                f"Successfully processed {len(successful_files)} document(s)."
            )

        if failed_files:

            st.error(
                f"Failed to process {len(failed_files)} document(s)."
            )

            for item in failed_files:

                st.write(
                    f"**{item['file']}:** {item['error']}"
                )

        if successful_files:

            st.rerun()

    # --------------------------------------
    # PROCESSED DOCUMENTS
    # --------------------------------------

    st.divider()

    st.subheader("📁 Processed Documents")

    if st.session_state.processed_files:

        for file_name, details in st.session_state.processed_files.items():

            if details["access_mode"] == "public":

                st.markdown(
                    f"🌐 **{file_name}**"
                )

            else:

                st.markdown(
                    f"🔒 **{file_name}**"
                )

    else:

        st.caption(
            "No documents processed yet."
        )

    # --------------------------------------
    # SYSTEM INFORMATION
    # --------------------------------------

    st.divider()

    st.subheader("⚙️ System Information")

    st.write("**LLM:** OmniRoute / Groq")

    st.write("**Vector DB:** ChromaDB")

    st.write("**Embeddings:** MiniLM-L6-v2")

    st.write("**Retrieval:** Hybrid Search")

    st.write("**Keyword Search:** BM25")

    st.write("**Ranking:** RRF")

    st.write("**Image Search:** SerpApi")

    st.write("**Framework:** LangChain")


# ==========================================
# 8. DISPLAY CHAT HISTORY
# ==========================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant":

            display_sources(
                message.get("sources", [])
            )

            display_images(
                message.get("images", [])
            )


# ==========================================
# 9. CHAT INPUT
# ==========================================

question = st.chat_input(
    "Ask something about your uploaded documents..."
)


# ==========================================
# 10. GENERATE ANSWER
# ==========================================

if question:

    # Display user question
    st.session_state.messages.append({

        "role": "user",

        "content": question

    })

    with st.chat_message("user"):

        st.markdown(question)

    # Generate assistant response
    with st.chat_message("assistant"):

        with st.spinner(
            "Searching documents and generating answer..."
        ):

            try:

                result = generate_answer(question)

                answer = result.get(
                    "answer",
                    "No answer generated."
                )

                sources = result.get(
                    "sources",
                    []
                )

                images = result.get(
                    "images",
                    []
                )

                # Display answer
                st.markdown(answer)

                # Display retrieved sources
                display_sources(sources)

                # Display relevant images
                display_images(images)

                # Save complete assistant response
                st.session_state.messages.append({

                    "role": "assistant",

                    "content": answer,

                    "sources": sources,

                    "images": images

                })

            except Exception as error:

                error_message = (
                    f"Something went wrong: {error}"
                )

                st.error(error_message)

                st.session_state.messages.append({

                    "role": "assistant",

                    "content": error_message,

                    "sources": [],

                    "images": []

                })
