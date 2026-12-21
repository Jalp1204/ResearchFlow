import streamlit as st

def render_sidebar():
    with st.sidebar:
        st.subheader("Workspace settings")
        st.divider()

        # Model selection
        model = st.selectbox(
            "Groq Model",
            options=["openai/gpt-oss-20b", "openai/gpt-oss-120b"],
            index=0
        )

        # Language selection
        language = st.selectbox(
            "Target Language",
            options=[
                "Hindi", "Gujarati", "Spanish", "French", "German",
                "Chinese", "Japanese", "Arabic", "Portuguese", "Italian",
                "Korean", "Russian", "Dutch", "Turkish", "Bengali"
            ],
            index=0
        )

        # Retrieval settings
        st.subheader("Retrieval")
        n_results = st.slider(
            "Chunks to retrieve",
            min_value=2,
            max_value=10,
            value=5,
            help="More chunks = more context but slower response"
        )

        chunk_size = st.slider(
            "Chunk size",
            min_value=200,
            max_value=1000,
            value=500,
            step=50,
            help="Characters per chunk when processing PDF"
        )

        st.divider()

        papers = st.session_state.get("processed_papers", [])
        st.subheader(f"Session papers · {len(papers)}")
        for paper in papers:
            st.text(paper)
        if not papers:
            st.caption("Upload a PDF in Library or import one from Discover.")

        st.caption("ResearchFlow")
        st.caption("Powered by Groq + ChromaDB")

    return {
        "model": model,
        "language": language,
        "n_results": n_results,
        "chunk_size": chunk_size
    }
