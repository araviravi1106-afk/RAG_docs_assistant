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
SAMPLE_FILE_NAME = "Top_Movies_Sample.txt"
SAMPLE_FILE_PATH = os.path.join(UPLOAD_FOLDER, SAMPLE_FILE_NAME)

SUPPORTED_FORMATS = ["txt", "pdf", "docx", "csv", "xlsx", "json"]

os.makedirs(UPLOAD_FOLDER, exist_ok=True)


# ==========================================
# 3. DEFAULT SAMPLE DOCUMENT
# ==========================================

SAMPLE_TEXT = r"""
TOP MOVIES DATABASE - SAMPLE DOCUMENT

This document contains information about popular
Hollywood movies for testing the RAG Document Assistant.

==================================================
1. THE DARK KNIGHT (2008)
==================================================

Genre: Action, Crime, Drama
Director: Christopher Nolan
Release Year: 2008
Main Cast: Christian Bale, Heath Ledger,
Aaron Eckhart, Michael Caine

Story:
Batman faces his greatest challenge when the Joker
creates chaos across Gotham City. The Joker tests
Batman's moral principles and pushes the city into
a state of fear and disorder.

Interesting Fact:
Heath Ledger received a posthumous Academy Award
for Best Supporting Actor for his performance
as the Joker.

==================================================
2. INCEPTION (2010)
==================================================

Genre: Science Fiction, Action, Thriller
Director: Christopher Nolan
Release Year: 2010
Main Cast: Leonardo DiCaprio, Joseph Gordon-Levitt,
Elliot Page, Tom Hardy

Story:
Dom Cobb is a skilled thief who enters people's
dreams to steal valuable secrets. He receives a
mission to plant an idea inside someone's mind,
a process called inception.

Interesting Fact:
The movie explores dreams, subconscious thoughts
and different levels of reality.

==================================================
3. INTERSTELLAR (2014)
==================================================

Genre: Science Fiction, Adventure, Drama
Director: Christopher Nolan
Release Year: 2014
Main Cast: Matthew McConaughey, Anne Hathaway,
Jessica Chastain, Michael Caine

Story:
As Earth becomes increasingly uninhabitable,
a group of astronauts travels through a wormhole
to search for a new home for humanity.

Interesting Fact:
The film explores black holes, time dilation,
gravity and the relationship between time and space.

==================================================
4. AVENGERS: ENDGAME (2019)
==================================================

Genre: Action, Adventure, Science Fiction
Director: Anthony Russo and Joe Russo
Release Year: 2019
Main Cast: Robert Downey Jr., Chris Evans,
Chris Hemsworth, Scarlett Johansson,
Mark Ruffalo, Jeremy Renner

Story:
After Thanos eliminates half of all life in
the universe, the remaining Avengers attempt
to reverse his actions and restore the universe.

Interesting Fact:
Avengers: Endgame is the conclusion of the
Infinity Saga in the Marvel Cinematic Universe.

==================================================
5. THE MATRIX (1999)
==================================================

Genre: Science Fiction, Action
Director: Lana Wachowski and Lilly Wachowski
Release Year: 1999
Main Cast: Keanu Reeves, Laurence Fishburne,
Carrie-Anne Moss, Hugo Weaving

Story:
Thomas Anderson, a computer programmer known
as Neo, discovers that the world he lives in
is a simulated reality controlled by machines.

Interesting Fact:
The movie popularized the visual effect known
as bullet time.

==================================================
6. JOKER (2019)
==================================================

Genre: Crime, Drama, Thriller
Director: Todd Phillips
Release Year: 2019
Main Cast: Joaquin Phoenix, Robert De Niro,
Zazie Beetz

Story:
Arthur Fleck is a struggling comedian who faces
social rejection and personal difficulties.
His experiences gradually transform him into
the criminal figure known as the Joker.

Interesting Fact:
Joaquin Phoenix won the Academy Award for
Best Actor for this performance.

==================================================
7. AVATAR (2009)
==================================================

Genre: Science Fiction, Adventure, Action
Director: James Cameron
Release Year: 2009
Main Cast: Sam Worthington, Zoe Saldaña,
Sigourney Weaver, Stephen Lang

Story:
A former Marine named Jake Sully travels to
Pandora, where he becomes involved with the
Na'vi people and their struggle to protect
their home from human exploitation.

Interesting Fact:
The film is famous for its visual effects
and motion-capture technology.

==================================================
8. SPIDER-MAN: NO WAY HOME (2021)
==================================================

Genre: Action, Adventure, Science Fiction
Director: Jon Watts
Release Year: 2021
Main Cast: Tom Holland, Zendaya,
Benedict Cumberbatch, Jacob Batalon

Story:
After Peter Parker's identity is revealed,
he asks Doctor Strange for help. A spell
goes wrong and brings visitors from
different universes into his world.

Interesting Fact:
The movie explores the concept of the
multiverse in the Marvel Cinematic Universe.

==================================================
9. GLADIATOR (2000)
==================================================

Genre: Action, Adventure, Drama
Director: Ridley Scott
Release Year: 2000
Main Cast: Russell Crowe, Joaquin Phoenix,
Connie Nielsen

Story:
Maximus is a respected Roman general who
is betrayed and forced into slavery.
He becomes a gladiator and seeks justice
against the emperor who destroyed his life.

Interesting Fact:
Russell Crowe won the Academy Award for
Best Actor for his performance.

==================================================
10. THE SHAWSHANK REDEMPTION (1994)
==================================================

Genre: Drama
Director: Frank Darabont
Release Year: 1994
Main Cast: Tim Robbins, Morgan Freeman,
Bob Gunton

Story:
Andy Dufresne is imprisoned for a crime
he claims he did not commit. Inside prison,
he develops a friendship with Ellis Boyd
Redding and holds on to hope for freedom.

Interesting Fact:
The movie is widely appreciated for its
themes of friendship, patience and hope.

==================================================
SAMPLE QUESTIONS FOR RAG TESTING
==================================================

1. Who directed Inception?
2. Which movie features the character Neo?
3. Who played the Joker in the 2019 movie?
4. List all movies directed by Christopher Nolan.
5. Which movie explores the concept of a multiverse?
6. What is the story of Interstellar?
7. Which actor played Maximus in Gladiator?
8. Which movie features the character Andy Dufresne?
9. Compare the genres of Inception and The Matrix.
10. Which movies in this document belong to the
    Science Fiction genre?

END OF TOP MOVIES DATABASE
"""


# ==========================================
# 4. SESSION STATE
# ==========================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "processed_files" not in st.session_state:
    st.session_state.processed_files = {}

if "sample_loaded" not in st.session_state:
    st.session_state.sample_loaded = False

if "user_documents_loaded" not in st.session_state:
    st.session_state.user_documents_loaded = False

if "previous_testing_mode" not in st.session_state:
    st.session_state.previous_testing_mode = None


# ==========================================
# 5. HELPER FUNCTIONS
# ==========================================

def display_sources(sources):
    """Display the documents used to generate an answer."""

    if not sources:
        return

    with st.expander("📄 Retrieved Document Sources"):
        for index, source in enumerate(sources, start=1):
            metadata = source.get("metadata", {})

            st.markdown(f"### Source {index}")
            st.write("**Document:**", os.path.basename(
                str(metadata.get("source", "Unknown document"))
            ))

            access_mode = str(metadata.get("access_mode", "private")).lower()
            if access_mode == "public":
                st.success("🌐 Public document")
            else:
                st.info("🔒 Private document")

            score = source.get("hybrid_score", 0)
            try:
                st.caption(f"Hybrid Score: {float(score):.5f}")
            except (TypeError, ValueError):
                st.caption(f"Hybrid Score: {score}")

            st.write(source.get("content", ""))
            st.divider()


def display_images(images):
    """Display images returned by the image-search function."""

    if not images:
        return

    st.subheader("🖼️ Relevant Web Images")
    columns = st.columns(min(len(images), 3))

    for index, image in enumerate(images):
        with columns[index % len(columns)]:
            image_url = image.get("image_url")

            if image_url:
                try:
                    st.image(
                        image_url,
                        caption=image.get("title", "Relevant image"),
                        use_container_width=True
                    )
                except Exception:
                    st.warning("Unable to display this image.")

            source_url = image.get("source_url")
            if source_url:
                st.markdown(f"[View original source]({source_url})")


def load_sample_document():
    """Write and ingest the built-in Top Movies sample TXT file."""

    with open(SAMPLE_FILE_PATH, "w", encoding="utf-8") as file:
        file.write(SAMPLE_TEXT.strip())

    ingest_document(
        file_path=SAMPLE_FILE_PATH,
        access_mode="public"
    )

    st.session_state.sample_loaded = True
    st.session_state.processed_files[SAMPLE_FILE_NAME] = {
        "access_mode": "public",
        "status": "Processed",
        "mode": "sample"
    }


def process_user_documents(uploaded_files, access_modes):
    """Save and ingest all selected user documents."""

    successful_files = []
    failed_files = []

    progress_bar = st.progress(0)
    status_text = st.empty()
    total_files = len(uploaded_files)

    for index, uploaded_file in enumerate(uploaded_files):
        file_name = os.path.basename(uploaded_file.name)
        file_path = os.path.join(UPLOAD_FOLDER, file_name)

        status_text.write(f"Processing {file_name}...")

        try:
            with open(file_path, "wb") as file:
                file.write(uploaded_file.getvalue())

            access_mode = access_modes[index].lower()

            ingest_document(
                file_path=file_path,
                access_mode=access_mode
            )

            successful_files.append(file_name)
            st.session_state.processed_files[file_name] = {
                "access_mode": access_mode,
                "status": "Processed",
                "mode": "user"
            }

        except Exception as error:
            failed_files.append({
                "file": file_name,
                "error": str(error)
            })

        progress_bar.progress((index + 1) / total_files)

    status_text.empty()
    progress_bar.empty()

    if successful_files:
        st.session_state.user_documents_loaded = True
        st.success(
            f"Successfully processed {len(successful_files)} document(s)."
        )

    if failed_files:
        st.error(f"Failed to process {len(failed_files)} document(s).")
        for item in failed_files:
            st.write(f"**{item['file']}:** {item['error']}")

    if successful_files:
        st.rerun()


# ==========================================
# 6. APPLICATION HEADER AND MODE SELECTION
# ==========================================

st.title("📚 RAG Document Assistant")
st.caption(
    "Test document question answering with a built-in sample or your own files."
)

st.subheader("Choose Your Testing Mode")

testing_mode = st.radio(
    "How would you like to test the assistant?",
    options=[
        "🎬 Try Sample Movie Document",
        "📁 Upload Your Own Documents"
    ],
    horizontal=True,
    key="testing_mode"
)

# Clear previous conversation when switching modes so the chat history
# does not visually carry over from the other testing mode.
if st.session_state.previous_testing_mode != testing_mode:
    st.session_state.messages = []
    st.session_state.previous_testing_mode = testing_mode

st.divider()


# ==========================================
# 7. SIDEBAR - SELECTED TESTING MODE
# ==========================================

with st.sidebar:
    st.header("🧪 Testing Setup")

    if testing_mode == "🎬 Try Sample Movie Document":
        st.markdown("### Default Sample")
        st.write(
            "Use our built-in Top Movies document. "
            "Load it once, then ask questions about the movies.""THE DARK KNIGHT, Inception, Interstellar, and more."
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
                with st.spinner("Loading and indexing the movie sample..."):
                    load_sample_document()
                st.success("Top Movies sample is ready. You can start chatting!")
                st.rerun()
            except Exception as error:
                st.error(f"Could not load sample document: {error}")

        if st.session_state.sample_loaded:
            st.success("✅ Top Movies sample loaded")

        st.caption(
            "Tip: Try asking who directed Inception or which movie features Neo."
        )

    else:
        st.markdown("### Upload Your Files")
        uploaded_files = st.file_uploader(
            "Choose your documents",
            type=SUPPORTED_FORMATS,
            accept_multiple_files=True,
            help="Supported formats: TXT, PDF, DOCX, CSV, XLSX and JSON."
        )

        st.caption("Choose an access mode separately for each document.")
        access_modes = {}

        if uploaded_files:
            st.subheader("🔐 Document Access")

            for index, uploaded_file in enumerate(uploaded_files):
                file_name = os.path.basename(uploaded_file.name)
                st.markdown(f"**{file_name}**")

                access_modes[index] = st.radio(
                    f"Access mode for {file_name}",
                    options=["Private", "Public"],
                    index=0,
                    horizontal=True,
                    key=f"access_{index}_{file_name}"
                )
                st.divider()

        if st.button(
            "🚀 Process Documents",
            use_container_width=True,
            disabled=not uploaded_files
        ):
            process_user_documents(uploaded_files, access_modes)

    # Processed document list
    st.divider()
    st.subheader("📁 Processed Documents")

    if st.session_state.processed_files:
        for file_name, details in st.session_state.processed_files.items():
            if details.get("access_mode") == "public":
                st.markdown(f"🌐 **{file_name}**")
            else:
                st.markdown(f"🔒 **{file_name}**")
    else:
        st.caption("No documents processed in this session yet.")

    # System information
    st.divider()
    st.subheader("⚙️ System Information")
    st.write("**LLM:** Groq API")
    st.write("**Vector DB:** ChromaDB")
    st.write("**Embeddings:** MiniLM-L6-v2")
    st.write("**Retrieval:** Hybrid Search")
    st.write("**Keyword Search:** BM25")
    st.write("**Ranking:** RRF")
    st.write("**Image Search:** SerpApi")
    st.write("**Framework:** LangChain + Streamlit")


# ==========================================
# 8. MODE STATUS AND CHAT READINESS
# ==========================================

if testing_mode == "🎬 Try Sample Movie Document":
    document_ready = st.session_state.sample_loaded
    if document_ready:
        st.success("🎬 Top Movies sample is loaded. Ask a question below.")
    else:
        st.info(
            "Start by clicking **Load Sample Document** in the sidebar. "
            "You can also download the sample TXT file there."
        )
else:
    document_ready = st.session_state.user_documents_loaded
    if document_ready:
        st.success("📁 Your documents have been processed. Ask a question below.")
    else:
        st.info("Upload and process at least one document from the sidebar to begin.")


# ==========================================
# 9. DISPLAY CHAT HISTORY
# ==========================================

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message["role"] == "assistant":
            display_sources(message.get("sources", []))
            display_images(message.get("images", []))


# ==========================================
# 10. CHAT INPUT AND ANSWER GENERATION
# ==========================================

if document_ready:
    question = st.chat_input("Ask something about your selected documents...")
else:
    question = None

if question:
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching documents and generating answer..."):
            try:
                result = generate_answer(question)

                answer = result.get("answer", "No answer generated.")
                sources = result.get("sources", [])
                images = result.get("images", [])

                st.markdown(answer)
                display_sources(sources)
                display_images(images)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                    "images": images
                })

            except Exception as error:
                error_message = f"Something went wrong: {error}"
                st.error(error_message)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_message,
                    "sources": [],
                    "images": []
                })
