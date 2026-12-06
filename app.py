"""CampusGuide - Streamlit user interface.  Run:  streamlit run app.py"""
import os
from pathlib import Path
import streamlit as st
from campusguide.pipeline import CampusGuide

st.set_page_config(page_title="CampusGuide", page_icon="🎓", layout="wide")

LIBRARY_PATH = Path(os.environ.get(
    "CAMPUSGUIDE_LIBRARY_PATH", Path(__file__).resolve().parent / "data" / "library.sqlite3"
))
if "library_guide" not in st.session_state:
    st.session_state.library_guide = CampusGuide(library_path=LIBRARY_PATH)
    st.session_state.history = []
guide: CampusGuide = st.session_state.library_guide

with st.sidebar:
    st.header("Document library")
    library_status = st.empty()
    with st.expander("Add documents", expanded=not guide.documents):
        files = st.file_uploader("Choose college documents",
                                 type=["pdf", "docx", "txt", "md"], accept_multiple_files=True)
        st.caption("Saving a file with the same name replaces the saved copy.")
        save = st.button("Save to library", type="primary", disabled=not files)
        upload_status = st.empty()

    with st.expander("Answer settings"):
        guide.use_embeddings = st.checkbox(
            "Semantic search", help="Requires sentence-transformers and its embedding model."
        )
        guide.api_key = st.text_input(
            "Anthropic API key (optional)", type="password",
            help="With a key, Claude writes answers from the retrieved excerpts."
        ).strip() or None

    if save:
        with st.spinner("Reading and saving documents… Scanned PDFs may take longer."):
            try:
                guide.add_documents([(file.name, file.getvalue()) for file in files])
                upload_status.success("Saved to the shared library.")
            except Exception as error:
                upload_status.error(f"Could not save documents: {error}")
    guide.refresh_library()

    count = len(guide.documents)
    library_status.caption(f"{count} saved document{'s' if count != 1 else ''} · Shared across sessions")
    if count:
        with st.expander("Browse saved documents", expanded=True):
            for name, pages in sorted(guide.documents.items(), key=lambda item: item[0].casefold()):
                st.text(name)
                st.caption(f"{pages} searchable page{'s' if pages != 1 else ''}")
    if st.session_state.history and st.button("Clear chat"):
        st.session_state.history = []

st.markdown("""
<style>
.campus-hero {
    margin: .25rem 0 1.75rem;
    padding: clamp(1.5rem, 5vw, 3rem);
    border: 1px solid #35566c;
    border-radius: 1.25rem;
    color: #fff;
    background: radial-gradient(ellipse at top right, #1b655c 0%, #18384d 46%, #101e32 85%);
}
.campus-hero h1 {
    color: inherit;
    font-size: clamp(2.4rem, 6vw, 4.25rem);
    letter-spacing: -.055em;
    line-height: 1.05;
    padding: 0 0 .65rem;
}
.campus-hero p {
    margin: 0;
    color: #e1edf2;
    font-size: 1.05rem;
    max-width: 42ch;
}
</style>
<header class="campus-hero">
    <h1>CampusGuide</h1>
    <p>Ask about your college’s policies, syllabi, and notices. Check the source and page with each cited answer.</p>
</header>
""", unsafe_allow_html=True)

def render(ans):
    st.markdown(ans.text)
    if ans.sources:
        with st.expander(f"Sources ({len(ans.sources)})"):
            for chunk, score in ans.sources:
                st.markdown(f"**{chunk.source}** — page **{chunk.page}** · relevance {score:.2f}")
                st.caption(chunk.text)
    if ans.mode != "none":
        st.caption("Claude answer" if ans.mode == "claude" else "Extracted from saved documents")


st.subheader("Ask a question")
if not guide.documents:
    st.info("Save a college document from the sidebar to start asking questions.")
elif not st.session_state.history:
    st.caption("Try asking about an exam deadline, an attendance requirement, or a rule from a saved notice.")

for q, a in st.session_state.history:
    st.chat_message("user").write(q)
    with st.chat_message("assistant"):
        render(a)

if question := st.chat_input("Ask about a saved document…", disabled=not guide.documents):
    st.chat_message("user").write(question)
    with st.chat_message("assistant"):
        ans = guide.ask(question)
        render(ans)
    st.session_state.history.append((question, ans))
