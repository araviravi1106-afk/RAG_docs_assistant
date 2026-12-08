
import io
import os
import streamlit as st

from api_client import (
    check_api_connection,
    upload_document_api,
    ask_question_api,
)


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Agentic RAG Document Assistant",
    page_icon="📚",
    layout="wide",
)


# ============================================================
# 2. CONFIGURATION
# ============================================================

SAMPLE_FILE_NAME = "Top_Movies_Sample.txt"

SUPPORTED_FORMATS = [
    "txt",
    "pdf",
    "docx",
    "csv",
    "xlsx",
    "json"
]


# ============================================================
# 3. SAMPLE DOCUMENT
# ============================================================

SAMPLE_TEXT = r"""
TOP MOVIES DATABASE - SAMPLE DOCUMENT

This document contains information about popular Hollywood movies.

1. THE DARK KNIGHT (2008)
Genre: Action, Crime, Drama
Director: Christopher Nolan
Main Cast: Christian Bale, Heath Ledger, Aaron Eckhart, Michael Caine
Story: Batman faces his greatest challenge when the Joker creates chaos across Gotham City. The Joker tests Batman's moral principles and pushes the city into fear and disorder.
Interesting Fact: Heath Ledger received a posthumous Academy Award for Best Supporting Actor for his performance as the Joker.

2. INCEPTION (2010)
Genre: Science Fiction, Action, Thriller
Director: Christopher Nolan
Main Cast: Leonardo DiCaprio, Joseph Gordon-Levitt, Elliot Page, Tom Hardy
Story: Dom Cobb is a skilled thief who enters people's dreams to steal valuable secrets. He receives a mission to plant an idea inside someone's mind, a process called inception.
Interesting Fact: The movie explores dreams, subconscious thoughts and different levels of reality.

3. INTERSTELLAR (2014)
Genre: Science Fiction, Adventure, Drama
Director: Christopher Nolan
Main Cast: Matthew McConaughey, Anne Hathaway, Jessica Chastain, Michael Caine
Story: As Earth becomes increasingly uninhabitable, a group of astronauts travels through a wormhole to search for a new home for humanity.
Interesting Fact: The film explores black holes, time dilation, gravity and the relationship between time and space.

4. AVENGERS: ENDGAME (2019)
Genre: Action, Adventure, Science Fiction
Director: Anthony Russo and Joe Russo
Main Cast: Robert Downey Jr., Chris Evans, Chris Hemsworth, Scarlett Johansson, Mark Ruffalo, Jeremy Renner
Story: After Thanos eliminates half of all life in the universe, the remaining Avengers attempt to reverse his actions and restore the universe.
Interesting Fact: Avengers: Endgame is the conclusion of the Infinity Saga in the Marvel Cinematic Universe.

5. THE MATRIX (1999)
Genre: Science Fiction, Action
Director: Lana Wachowski and Lilly Wachowski
Main Cast: Keanu Reeves, Laurence Fishburne, Carrie-Anne Moss, Hugo Weaving
Story: Thomas Anderson, a computer programmer known as Neo, discovers that the world he lives in is a simulated reality controlled by machines.
Interesting Fact: The movie popularized the visual effect known as bullet time.

6. JOKER (2019)
Genre: Crime, Drama, Thriller
Director: Todd Phillips
Main Cast: Joaquin Phoenix, Robert De Niro, Zazie Beetz
Story: Arthur Fleck is a struggling comedian who faces social rejection and personal difficulties. His experiences gradually transform him into the criminal figure known as the Joker.
Interesting Fact: Joaquin Phoenix won the Academy Award for Best Actor for this performance.

7. AVATAR (2009)
Genre: Science Fiction, Adventure, Action
Director: James Cameron
Main Cast: Sam Worthington, Zoe Saldaña, Sigourney Weaver, Stephen Lang
Story: A former Marine named Jake Sully travels to Pandora, where he becomes involved with the Na'vi people and their struggle to protect their home from human exploitation.
Interesting Fact: The film is famous for its visual effects and motion-capture technology.

8. SPIDER-MAN: NO WAY HOME (2021)
Genre: Action, Adventure, Science Fiction
Director: Jon Watts
Main Cast: Tom Holland, Zendaya, Benedict Cumberbatch, Jacob Batalon
Story: After Peter Parker's identity is revealed, he asks Doctor Strange for help. A spell goes wrong and brings visitors from different universes into his world.
Interesting Fact: The movie explores the concept of a multiverse in the Marvel Cinematic Universe.

9. GLADIATOR (2000)
Genre: Action, Adventure, Drama
Director: Ridley Scott
Main Cast: Russell Crowe, Joaquin Phoenix, Connie Nielsen
Story: Maximus is a respected Roman general who is betrayed and forced into slavery. He becomes a gladiator and seeks justice against the emperor who destroyed his life.
Interesting Fact: Russell Crowe won the Academy Award for Best Actor for his performance.

10. THE SHAWSHANK REDEMPTION (1994)
Genre: Drama
Director: Frank Darabont
Main Cast: Tim Robbins, Morgan Freeman, Bob Gunton
Story: Andy Dufresne is imprisoned for a crime he claims he did not commit. Inside prison, he develops a friendship with Ellis Boyd Redding and holds on to hope for freedom.

SAMPLE QUESTIONS FOR RAG TESTING
1. Who directed Inception?
2. Which movie features the character Neo?
3. Who played the Joker in the 2019 movie?
4. List all movies directed by Christopher Nolan.
5. Which movie explores the concept of a multiverse?
6. What is the story of Interstellar?
7. Which actor played Maximus in Gladiator?
8. Which movie features the character Andy Dufresne?
9. Compare the genres of Inception and The Matrix.
10. Which movies in this document belong to the Science Fiction genre?

END OF TOP MOVIES DATABASE
"""


# ============================================================
# 4. SESSION STATE
# ============================================================

DEFAULT_STATE = {
    "messages": [],
    "processed_files": {},
    "sample_loaded": False,
    "user_documents_loaded": False,
    "previous_testing_mode": None,
    "previous_assistant_mode": None,
}

for state_key, default_value in DEFAULT_STATE.items():

    if state_key not in st.session_state:

        st.session_state[state_key] = default_value


# ============================================================
# 5. API CONNECTION CHECK
# ============================================================

try:

    api_is_online = check_api_connection()

except Exception:

    api_is_online = False


if not api_is_online:

    st.error(
        "FastAPI backend is not reachable. "
        "Start it in another terminal using: "
        "uvicorn main:app --reload"
    )

    st.stop()


# ============================================================
# 6. HELPER FUNCTIONS
# ============================================================

def display_sources(sources):
    """
    Display retrieved document chunks returned
    by the FastAPI backend.
    """

    if not sources:

        st.caption("No source chunks were returned.")

        return

    with st.expander("📄 Retrieved Document Sources"):

        for index, source in enumerate(sources, start=1):

            metadata = source.get("metadata") or {}

            st.markdown(f"### Source {index}")

            source_name = os.path.basename(
                str(
                    metadata.get(
                        "source",
                        "Unknown document"
                    )
                )
            )

            st.write("**Document:**", source_name)


            score = source.get(
                "hybrid_score",
                0
            )

            try:

                st.caption(
                    f"Hybrid Score: {float(score):.5f}"
                )

            except (TypeError, ValueError):

                st.caption(
                    f"Hybrid Score: {score}"
                )

            st.write(
                source.get("content", "")
            )

            st.divider()


# ============================================================
# DISPLAY IMAGE RESULTS
# ============================================================

def display_images(images):
    """
    Display relevant image results returned by the backend.
    """

    if not images:

        return

    st.subheader("🖼️ Relevant Web Images")

    columns = st.columns(
        min(len(images), 3)
    )

    for index, image_data in enumerate(images):

        with columns[index % len(columns)]:

            image_url = image_data.get(
                "image_url"
            )

            if image_url:

                try:

                    st.image(
                        image_url,
                        caption=image_data.get(
                            "title",
                            "Relevant image"
                        ),
                        use_container_width=True
                    )

                except Exception:

                    st.warning(
                        "Unable to display this image."
                    )

            source_url = image_data.get(
                "source_url"
            )

            if source_url:

                st.markdown(
                    f"[View original source]({source_url})"
                )


# ============================================================
# LOAD SAMPLE DOCUMENT
# ============================================================

def load_sample_document():
    """
    Send the built-in sample document to FastAPI.
    """

    sample_file = io.BytesIO(
        SAMPLE_TEXT.strip().encode("utf-8")
    )

    sample_file.name = SAMPLE_FILE_NAME

    sample_file.type = "text/plain"

    response = upload_document_api(
        uploaded_file=sample_file
    )

    st.session_state.sample_loaded = True

    st.session_state.processed_files[
        SAMPLE_FILE_NAME
    ] = {
        "status": "Processed",
        "mode": "sample"
    }

    return response


# ============================================================
# PROCESS USER DOCUMENTS
# ============================================================

def process_user_documents(uploaded_files):

    successful_files = []
    failed_files = []

    progress_bar = st.progress(0)
    status_text = st.empty()

    total_files = len(uploaded_files)

    for index, uploaded_file in enumerate(uploaded_files):

        file_name = os.path.basename(uploaded_file.name)

        status_text.write(
            f"Uploading and processing {file_name}..."
        )

        try:

            upload_document_api(
                uploaded_file=uploaded_file
            )

            successful_files.append(file_name)

            st.session_state.processed_files[file_name] = {
                "status": "Processed",
                "mode": "user"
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

    if successful_files:

        st.session_state.user_documents_loaded = True

        st.success(
            f"Successfully uploaded {len(successful_files)} document(s)."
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


# ============================================================
# 7. APPLICATION HEADER
# ============================================================

st.title(
    "📚 Agentic RAG Document Assistant"
)

st.caption(
    "An intelligent document assistant powered by "
    "LangGraph, LangChain, Groq, ChromaDB, Hybrid Search "
    "and SerpAPI."
)


# ============================================================
# 8. DOCUMENT TESTING MODE
# ============================================================

st.subheader("Choose Your Document Source")

testing_mode = st.radio(

    "How would you like to provide documents?",

    options=[

        "🎬 Try Sample Movie Document",

        "📁 Upload Your Own Documents"

    ],

    horizontal=True,

    key="testing_mode"
)


# Reset chat when document testing mode changes.

if (
    st.session_state.previous_testing_mode
    != testing_mode
):

    st.session_state.messages = []

    st.session_state.previous_testing_mode = testing_mode


# ============================================================
# 9. AGENTIC RAG MODE SELECTION
# ============================================================

st.subheader(
    "Choose Assistant Intelligence"
)

assistant_mode = st.radio(

    "Select how the assistant should answer:",

    options=[

        "🧠 Smart Assistant",

        "📚 Documents Only"

    ],

    horizontal=True,

    key="assistant_mode"
)


# Convert UI mode into backend mode.

api_mode = (

    "smart"

    if assistant_mode == "🧠 Smart Assistant"

    else "documents_only"

)


# Reset chat when assistant mode changes.

if (
    st.session_state.previous_assistant_mode
    != api_mode
):

    st.session_state.messages = []

    st.session_state.previous_assistant_mode = api_mode


if api_mode == "smart":

    st.caption(
        "🧠 Uses uploaded documents when relevant. "
        "If no relevant information is found, "
        "it can answer using general Groq knowledge."
    )

else:

    st.caption(
        "📚 Answers strictly from uploaded documents. "
        "It will not use general knowledge as a fallback."
    )


st.divider()


# ============================================================
# 10. SIDEBAR
# ============================================================

with st.sidebar:

    st.header(
        "🧪 Testing Setup"
    )


    # --------------------------------------------------------
    # SAMPLE DOCUMENT MODE
    # --------------------------------------------------------

    if testing_mode == "🎬 Try Sample Movie Document":

        st.markdown(
            "### Default Sample"
        )

        st.write(
            "Use the built-in Top Movies document. "
            "Load it once, then ask questions about "
            "The Dark Knight, Inception, Interstellar and more."
        )

        st.download_button(

            label="⬇️ Download Sample TXT",

            data=SAMPLE_TEXT.strip(),

            file_name=SAMPLE_FILE_NAME,

            mime="text/plain",

            use_container_width=True

        )


        if st.button(

            "🚀 Load Sample Document",

            use_container_width=True,

            disabled=st.session_state.sample_loaded

        ):

            try:

                with st.spinner(
                    "Sending sample document to FastAPI and indexing..."
                ):

                    result = load_sample_document()

                st.success(
                    result.get(
                        "message",
                        "Sample document processed successfully."
                    )
                )

                st.rerun()

            except Exception as error:

                st.error(
                    f"Could not load sample document: {error}"
                )


        if st.session_state.sample_loaded:

            st.success(
                "✅ Top Movies sample loaded through FastAPI."
            )

        st.caption(
            "Try asking: Who directed Inception? "
            "Which movie features Neo?"
        )


    # --------------------------------------------------------
    # USER DOCUMENT UPLOAD MODE
    # --------------------------------------------------------

    else:

        st.markdown("### Upload Your Files")

        uploaded_files = st.file_uploader(
        "Choose your documents",
        type=SUPPORTED_FORMATS,
        accept_multiple_files=True,
        help="Supported formats: TXT, PDF, DOCX, CSV, XLSX and JSON."
    )

        if st.button(
            "🚀 Process Documents",
            use_container_width=True,
        disabled=not uploaded_files
    ):

            process_user_documents(uploaded_files)


    # --------------------------------------------------------
    # PROCESSED DOCUMENTS
    # --------------------------------------------------------

    st.divider()

    st.subheader(
        "📁 Processed Documents"
    )


    if st.session_state.processed_files:

        for file_name in st.session_state.processed_files:

            st.markdown(
                f"📄 **{file_name}**"
            )

    else:

        st.caption(
            "No documents processed in this session yet."
        )


    # --------------------------------------------------------
    # SYSTEM INFORMATION
    # --------------------------------------------------------

    st.divider()

    st.subheader(
        "⚙️ System Information"
    )

    st.write("**Frontend:** Streamlit")

    st.write("**Backend API:** FastAPI")

    st.write("**LLM:** Groq API")

    st.write("**Vector DB:** ChromaDB")

    st.write("**Embeddings:** MiniLM-L6-v2")

    st.write("**Retrieval:** Hybrid Search")

    st.write("**Keyword Search:** BM25")

    st.write("**Ranking:** Reciprocal Rank Fusion")

    st.write("**Agent Framework:** LangGraph")

    st.write("**Image Search:** SerpAPI")

    st.write("**LLM Framework:** LangChain")


# ============================================================
# 11. MODE STATUS AND CHAT READINESS
# ============================================================

if testing_mode == "🎬 Try Sample Movie Document":

    document_ready = st.session_state.sample_loaded

    if document_ready:

        st.success(
            "🎬 Top Movies sample is loaded."
        )

    else:

        st.info(
            "Sample document is not loaded yet."
        )


else:

    document_ready = st.session_state.user_documents_loaded

    if document_ready:

        st.success(
            "📁 Your documents have been processed."
        )

    else:

        st.info(
            "No user documents have been uploaded in this session."
        )


# Smart Assistant works even without documents.

if api_mode == "smart":

    st.info(
        "🧠 Smart Assistant is ready. "
        "You can ask questions even without uploading documents."
    )

else:

    st.info(
        "📚 Documents Only mode is active. "
        "Answers will only be generated when relevant "
        "document information is available."
    )


# ============================================================
# 12. DISPLAY CHAT HISTORY
# ============================================================

for message in st.session_state.messages:

    with st.chat_message(
        message["role"]
    ):

        st.markdown(
            message["content"]
        )

        if message["role"] == "assistant":

            display_sources(
                message.get("sources", [])
            )

            display_images(
                message.get("images", [])
            )


# ============================================================
# 13. CHAT INPUT
# ============================================================

# Chat input is always enabled.
# Smart Assistant does not require uploaded documents.

question = st.chat_input(
    "Ask your question..."
)


# ============================================================
# 14. AGENTIC RAG QUESTION PROCESSING
# ============================================================

if question:


    # --------------------------------------------------------
    # SAVE USER QUESTION
    # --------------------------------------------------------

    st.session_state.messages.append({

        "role": "user",

        "content": question

    })


    with st.chat_message("user"):

        st.markdown(
            question
        )


    # --------------------------------------------------------
    # BUILD CONVERSATION HISTORY
    # --------------------------------------------------------

    # Exclude the current question because it is
    # already being passed separately.

    chat_history = [

        {

            "role": message["role"],

            "content": message["content"]

        }

        for message in st.session_state.messages[:-1]

        if message["role"] in [
            "user",
            "assistant"
        ]

    ]


    # --------------------------------------------------------
    # SEND REQUEST TO FASTAPI
    # --------------------------------------------------------

    with st.chat_message("assistant"):

        with st.spinner(
            "🤖 Agentic RAG is processing your question..."
        ):

            try:

                result = ask_question_api(

                    question=question,

                    mode=api_mode,

                    chat_history=chat_history

                )


                # ------------------------------------------------
                # EXTRACT RESPONSE
                # ------------------------------------------------

                answer = result.get(

                    "answer",

                    "No answer was generated."

                )

                sources = result.get(

                    "sources",

                    []

                )

                images = result.get(

                    "images",

                    []

                )


                # ------------------------------------------------
                # DISPLAY ANSWER
                # ------------------------------------------------

                st.markdown(
                    answer
                )


                # ------------------------------------------------
                # DISPLAY DOCUMENT SOURCES
                # ------------------------------------------------

                display_sources(
                    sources
                )


                # ------------------------------------------------
                # DISPLAY IMAGE RESULTS
                # ------------------------------------------------

                display_images(
                    images
                )


                # ------------------------------------------------
                # SAVE ASSISTANT RESPONSE
                # ------------------------------------------------

                st.session_state.messages.append({

                    "role": "assistant",

                    "content": answer,

                    "sources": sources,

                    "images": images

                })


            except Exception as error:

                error_message = (

                    "Something went wrong while communicating "

                    f"with the FastAPI backend: {error}"

                )

                st.error(
                    error_message
                )


                # Save error message in chat history.

                st.session_state.messages.append({

                    "role": "assistant",

                    "content": error_message,

                    "sources": [],

                    "images": []

                })
