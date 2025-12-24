import os
import streamlit as st
import pandas as pd

from rag import (
    load_vector_store,
    get_all_sources,
    query_rag,
    process_uploaded_files,
)

st.set_page_config(
    page_title="RAG Assistant for PDF Documents",
    layout="wide",
    initial_sidebar_state="expanded",
)

OPENAI_MODELS = [
    "gpt-4o-mini",
    "gpt-3.5-turbo",
    "o4-mini",
    "o3-mini",
    "text-embedding-3-small",
    "text-embedding-3-large",
]


def main() -> None:
    st.title("RAG Assistant for PDF Documents")

    api_key_available = "OPENAI_API_KEY" in os.environ
    st.write("OpenAI API key detected:", api_key_available)

    vector_store, ready = load_vector_store()

    tab_search, tab_docs = st.tabs(
        ["Query documents", "Document management"]
    )

    # ---------------- Search tab ----------------
    with tab_search:
        st.subheader("Ask a question")
        query = st.text_area("Query", height=120)

        k = st.sidebar.slider(
            "Number of retrieved chunks",
            min_value=5,
            max_value=1000,
            value=5,
            help="Top-k document chunks used for retrieval",
        )

        temperature = st.sidebar.slider(
            "LLM temperature",
            min_value=0.0,
            max_value=1.0,
            value=0.1,
            step=0.1,
        )

        model = st.sidebar.selectbox(
            "LLM model",
            OPENAI_MODELS,
            index=0,
        )

        sources = ["All documents"]
        if ready:
            all_sources = get_all_sources(vector_store)
            sources = st.sidebar.multiselect(
                "Filter by document",
                options=all_sources,
                default=["All documents"],
            )

        if st.button("Run query") and query and ready:
            with st.spinner("Running retrieval and generation..."):
                answer, docs, elapsed = query_rag(
                    query,
                    vector_store,
                    k=k,
                    model=model,
                    temp=temperature,
                    selected_sources=sources,
                )

            st.markdown("### Answer")
            st.markdown(answer, unsafe_allow_html=True)

            st.markdown("### Cited sources")
            cited = [
                f"- {d.metadata.get('source', '')}, page {d.metadata.get('page', 'N/A')}"
                for d in docs
            ]
            for src in sorted(set(cited)):
                st.markdown(src)

            c1, c2, c3 = st.columns(3)
            c1.metric("Elapsed time (s)", f"{elapsed:.2f}")
            c2.metric(
                "Documents used",
                len({d.metadata.get("source", "") for d in docs}),
            )
            c3.metric("Chunks retrieved", len(docs))

            details = pd.DataFrame(
                [
                    {
                        "Document": d.metadata.get("source", ""),
                        "Page": d.metadata.get("page", "N/A"),
                        "Excerpt": d.page_content[:150].replace("\n", " ") + "...",
                        "Score": d.metadata.get("score"),
                    }
                    for d in docs
                ]
            )

            st.markdown("### Retrieved chunks")
            st.dataframe(details, use_container_width=True)

    # ---------------- Document management tab ----------------
    with tab_docs:
        st.subheader("Upload PDF documents")

        uploaded_files = st.file_uploader(
            "Select PDF files",
            type=["pdf"],
            accept_multiple_files=True,
        )

        if uploaded_files and st.button("Process documents"):
            with st.spinner("Indexing documents..."):
                vector_store, n_added = process_uploaded_files(
                    uploaded_files, vector_store
                )

            st.success(f"{n_added} chunks added to the index.")


if __name__ == "__main__":
    main()
