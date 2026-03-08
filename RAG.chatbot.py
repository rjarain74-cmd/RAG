# import (python built-ins)
import os
import tempfile
import streamlit as st
from dotenv import load_dotenv
## imports langchain
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# setup : env + streamlit page
load_dotenv()    
st.set_page_config(page_title=" 📝 RAG Q&A ", layout="wide")
st.title("📝 RAG Q&A with Multiple PDFs + Chat History")

# Sidebar config: Groq API Key input
with st.sidebar:
    st.header("⚙️ Config")
    api_key_input = st.text_input("Groq API Key", type="password")
    st.caption("Upload PDFs -> Ask questions -> Get Answers")

# Accept key from input or .env
api_key = api_key_input or os.getenv("GROQ_API_KEY")

if not api_key:
    st.warning(" Please enter your Groq API Key (or set GROQ_API_KEY in .env) ")
    st.stop()

# ── Cache: Embeddings, LLM, TextSplitter ──────────────────────────────────────
@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        encode_kwargs={"normalize_embeddings": True}
    )

@st.cache_resource
def load_llm(_api_key):
    return ChatGroq(groq_api_key=_api_key, model_name="llama-3.3-70b-versatile")

embeddings = load_embeddings()
llm = load_llm(api_key)

# ── Text Splitter (defined before use) ────────────────────────────────────────
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1200,
    chunk_overlap=120
)

# ── Upload PDFs (multiple) ────────────────────────────────────────────────────
uploaded_files = st.file_uploader(
    " 📚 Upload PDF files",
    type="pdf",
    accept_multiple_files=True
)

if not uploaded_files:
    st.info("Please upload one or more PDFs to begin")
    st.stop()

uploaded_names = [f.name for f in uploaded_files]
INDEX_DIR = "chroma_index"

# ── PDF Loading + Chunking + Vectorstore (only when new files uploaded) ───────
if "loaded_files" not in st.session_state or st.session_state.get("loaded_files") != uploaded_names:
    all_docs = []
    tmp_paths = []

    for pdf in uploaded_files:
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
        tmp.write(pdf.getvalue())
        tmp.close()
        tmp_paths.append(tmp.name)

        loader = PyPDFLoader(tmp.name)
        docs = loader.load()

        for d in docs:
            d.metadata["source_file"] = pdf.name

        all_docs.extend(docs)

    # Cleanup temp files
    for p in tmp_paths:
        try:
            os.unlink(p)
        except Exception:
            pass

    st.success(f"✅ Loaded {len(all_docs)} pages from {len(uploaded_files)} PDFs")

    # Chunking
    splits = text_splitter.split_documents(all_docs)

    if not splits:
        st.error("⚠️ PDF se koi content extract nahi hua. Dobara upload karein.")
        st.stop()

    # Vectorstore
    st.session_state.vectorstore = Chroma.from_documents(
        splits, embeddings, persist_directory=INDEX_DIR
    )
    st.session_state.splits_count = len(splits)
    st.session_state.loaded_files = uploaded_names  # ✅ Save karo

else:
    st.success(f"✅ {len(uploaded_files)} PDF(s) already loaded — session se use ho raha hai")

# ── Retriever ─────────────────────────────────────────────────────────────────
retriever = st.session_state.vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 5, "fetch_k": 20}
)

st.sidebar.write(f"🔍 Indexed {st.session_state.get('splits_count', 0)} chunks for retrieval")

# ── Helper: format docs for stuffing ─────────────────────────────────────────
def _join_docs(docs, max_chars=7000):
    chunks, total = [], 0
    for d in docs:
        piece = d.page_content
        if total + len(piece) > max_chars:
            break
        chunks.append(piece)
        total += len(piece)
    return "\n\n---\n\n".join(chunks)

# ── Prompts ───────────────────────────────────────────────────────────────────
contextualize_q_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "Rewrite the user's latest question into a standalone search query using the chat history for the context."
     "Return only the rewritten query, no extra text."),
     MessagesPlaceholder("chat_history"),
     ("human", "{input}")
])

qa_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are a STRICT RAG assistant. You must answer using ONLY the provided context.\n"
     "If the context does NOT contain the answer, reply exactly:\n"
     "'Out of scope - not found in provided documents.'\n"
     "Do NOT use outside knowledge. \n\n"
     "Context:\n{context}"),
     MessagesPlaceholder("chat_history"),
     ("human", "{input}")
])

# ── Session state for chat history ───────────────────────────────────────────
if "chathistory" not in st.session_state:
    st.session_state.chathistory = {}

def get_history(session_id: str):
    if session_id not in st.session_state.chathistory:
        st.session_state.chathistory[session_id] = ChatMessageHistory()
    return st.session_state.chathistory[session_id]

# ── Chat UI ───────────────────────────────────────────────────────────────────
session_id = st.text_input(" 🆔 Session ID ", value="default_session")
user_q = st.chat_input("💬 Ask a question...")

if user_q:
    history = get_history(session_id)

    # 1) Rewrite question with history
    rewrite_msgs = contextualize_q_prompt.format_messages(
        chat_history=history.messages,
        input=user_q
    )
    standalone_q = llm.invoke(rewrite_msgs).content.strip()

    # 2) Retrieve chunks
    docs = retriever.invoke(standalone_q)

    if not docs:
        answer = "Out of scope — not found in provided documents."
        st.chat_message("user").write(user_q)
        st.chat_message("assistant").write(answer)
        history.add_user_message(user_q)
        history.add_ai_message(answer)
        st.stop()

    # 3) Build context string
    context_str = _join_docs(docs)

    # 4) Final answer
    qa_msgs = qa_prompt.format_messages(
        chat_history=history.messages,
        input=user_q,
        context=context_str
    )
    answer = llm.invoke(qa_msgs).content

    st.chat_message("user").write(user_q)
    st.chat_message("assistant").write(answer)

    history.add_user_message(user_q)
    history.add_ai_message(answer)

    # Debug panels
    with st.expander("🧪 Debug: Rewritten Query & Retrieval"):
        st.write("**Rewritten (standalone) query:**")
        st.code(standalone_q or "(empty)", language="text")
        st.write(f"**Retrieved {len(docs)} chunk(s).**")

    with st.expander("📑 Retrieved Chunks"):
        for i, doc in enumerate(docs, 1):
            st.markdown(f"**{i}. {doc.metadata.get('source_file','Unknown')} (p{doc.metadata.get('page','?')})**")
            st.write(doc.page_content[:500] + ("..." if len(doc.page_content) > 500 else ""))
