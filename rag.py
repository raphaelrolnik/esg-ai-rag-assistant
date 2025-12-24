import os
import time
from dotenv import load_dotenv
import fitz

from langchain.embeddings import OpenAIEmbeddings
from langchain.chat_models import ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain.text_splitter import RecursiveCharacterTextSplitter, MarkdownHeaderTextSplitter
from langchain.schema import Document
from langchain.prompts import PromptTemplate

# ─── Configuration ───────────────────────────────────────────────────
load_dotenv(".env")
INDEX_FOLDER = os.path.join(os.getcwd(), "FAISS_index")

def load_vector_store():
    embeddings = OpenAIEmbeddings(model=os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"))
    try:
        vs = FAISS.load_local(INDEX_FOLDER, embeddings, allow_dangerous_deserialization=True)
        return vs, True
    except Exception:
        return None, False

def get_all_sources(vector_store):
    try:
        docs = vector_store.docstore._dict.values()
        sources = { os.path.basename(d.metadata.get("source","")) for d in docs if d.metadata.get("source") }
        return ["Tous les documents"] + sorted(sources)
    except:
        return ["Tous les documents"]

def query_rag(query: str, vector_store, k: int=5, model: str=None, temp: float=0.1, selected_sources=None):
    model = model or os.getenv("COMPLETION_MODEL", "gpt-4o-mini")
    if model.startswith("gpt-4o"):
        llm = ChatOpenAI(model=model)
    else:
        llm = ChatOpenAI(model=model, temperature=temp)

    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k}
    )
    if selected_sources and "Tous les documents" not in selected_sources:
        def filter_fn(docs):
            return [d for d in docs if os.path.basename(d.metadata.get("source","")) in selected_sources]
        retriever.search_kwargs["filter_fn"] = filter_fn

    # On demande explicitement de citer ses sources inline
    prompt_template = """
You are a RAG-based assistant. Use ONLY the context below to answer the question.
Cite each piece of information with its source document and page number in square brackets,
for example: [DocumentName.pdf, Page 12].

QUESTION: {question}

CONTEXT:
{context}

=== Answer coherently, quoting your sources inline ===
"""
    STUFF_PROMPT = PromptTemplate(template=prompt_template, input_variables=["context","question"])

    qa = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",                  
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": STUFF_PROMPT}
    )

    start = time.time()
    result = qa({"query": query})
    elapsed = time.time() - start

    return result["result"], result["source_documents"], elapsed

def process_uploaded_files(uploaded_files, vector_store):
    if not uploaded_files:
        return vector_store, 0

    import tempfile, shutil
    temp_dir = tempfile.mkdtemp()
    new_chunks = []

    for up in uploaded_files:
        path = os.path.join(temp_dir, up.name)
        with open(path, "wb") as f:
            f.write(up.getbuffer())

    splitter = RecursiveCharacterTextSplitter(chunk_size=350, chunk_overlap=50, length_function=len)

    for pdf_path in os.listdir(temp_dir):
        full_path = os.path.join(temp_dir, pdf_path)
        try:
            doc = fitz.open(full_path)
            text = ""
            for i, page in enumerate(doc):
                text += f"# Page {i+1}\n" + page.get_text("text") + "\n\n"

            header_s = MarkdownHeaderTextSplitter(headers_to_split_on=[("#","header1"),("##","header2")])
            splits = header_s.split_text(text)
            for s in splits:
                subchunks = splitter.split_text(s.page_content)
                for sc in subchunks:
                    meta = {"source": pdf_path, **s.metadata}
                    new_chunks.append(Document(page_content=sc, metadata=meta))
        except Exception as e:
            print(f"Erreur traitement {pdf_path}: {e}")

    if new_chunks:
        embeddings = OpenAIEmbeddings(model=os.getenv("EMBEDDING_MODEL","text-embedding-3-small"))
        if vector_store is None:
            vector_store = FAISS.from_documents(new_chunks, embeddings)
        else:
            vector_store.add_documents(new_chunks)
        vector_store.save_local(INDEX_FOLDER)

    shutil.rmtree(temp_dir)
    return vector_store, len(new_chunks)


