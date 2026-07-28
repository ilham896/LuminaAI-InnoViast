"""
Lumina AI — Retrieval-Augmented Knowledge Assistant
InnoViast Internship · Week 4 · AI Development Track · Assignment 4

A RAG chatbot that answers questions grounded in uploaded/predefined documents.
Pipeline: ingestion -> chunking -> embeddings -> vector retrieval -> grounded generation -> source display -> fallback
"""

import os
import re
import glob
import numpy as np
import streamlit as st
from pypdf import PdfReader

# ----------------------------------------------------------------------------
# PAGE CONFIG
# ----------------------------------------------------------------------------
st.set_page_config(page_title="Lumina AI · Knowledge Assistant", page_icon="🌤️", layout="wide")

# ----------------------------------------------------------------------------
# STYLE — light pastel theme
# ----------------------------------------------------------------------------
st.markdown("""
<style>
    .stApp { background: linear-gradient(180deg, #FDFBFF 0%, #F6F8FF 100%); color: #2B2B3A; }
    section[data-testid="stSidebar"] { background: #FFFFFF; border-right: 1px solid #EFEAFB; }
    section[data-testid="stSidebar"] * { color: #2B2B3A; }
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    [data-testid="stSidebarCollapsedControl"] {
        visibility: visible !important;
        display: flex !important;
    }
    [data-testid="stSidebarCollapsedControl"] svg {
        fill: #6C4FD0 !important;
    }
    .hero {
        background: linear-gradient(120deg, #E9D9FF 0%, #D6E9FF 50%, #D9FFF1 100%);
        border-radius: 22px; padding: 36px 30px; text-align: center; margin-bottom: 22px;
        box-shadow: 0 8px 24px rgba(150, 130, 220, 0.15);
    }
    .hero h1 { font-size: 2.2rem; margin-bottom: 4px; color: #3B2A66; }
    .hero p { color: #5B4A80; font-size: 1rem; margin: 4px 0; }
    .stat-card {
        background: #FFFFFF; border-radius: 16px; padding: 12px 8px; text-align: center;
        border: 1px solid #F0EBFB; box-shadow: 0 2px 10px rgba(150,130,220,0.08);
    }
    .stat-card .num { font-size: 1.2rem; font-weight: 700; color: #6C4FD0; }
    .stat-card .label { font-size: 0.68rem; color: #9089A8; text-transform: uppercase; letter-spacing: 0.5px; }
    .doc-row {
        display: flex; align-items: center; justify-content: space-between;
        background: #FAF8FF; border: 1px solid #F0EBFB; border-radius: 10px;
        padding: 8px 12px; margin-bottom: 6px; font-size: 0.85rem;
    }
    div.stButton > button {
        background: #FFFFFF; border: 1px solid #E4DBFA; border-radius: 12px;
        color: #4B3A78; font-size: 0.85rem; padding: 10px 14px;
    }
    div.stButton > button:hover { background: #F1E9FF; border-color: #C9B6F5; color: #3B2A66; }
    .chat-user {
        background: #EFE6FF; border-radius: 14px 14px 2px 14px; padding: 10px 14px;
        margin: 6px 0; max-width: 85%; margin-left: auto; color: #3B2A66; font-size: 0.92rem;
    }
    .chat-bot {
        background: #E6F6FF; border-radius: 14px 14px 14px 2px; padding: 10px 14px;
        margin: 6px 0; max-width: 85%; color: #1F3B57; font-size: 0.92rem;
    }
    .source-box {
        background: #FFFDF4; border: 1px solid #F3EAC7; border-radius: 10px;
        padding: 8px 10px; margin-top: 6px; font-size: 0.75rem; color: #6B5E3C;
    }
    .fallback-box {
        background: #FFF3F0; border: 1px solid #F5D3CC; border-radius: 10px;
        padding: 10px 14px; color: #8A3B2B; font-size: 0.85rem;
    }

    /* ---- force light theme on native widgets that ignore .stApp overrides ---- */
    [data-testid="stChatInput"],
    [data-testid="stChatInput"] textarea,
    [data-testid="stFileUploaderDropzone"],
    [data-testid="stFileUploader"] section,
    .stTextInput input,
    .stTextInput > div > div {
        background-color: #FFFFFF !important;
        color: #2B2B3A !important;
        border: 1px solid #E4DBFA !important;
    }
    [data-testid="stChatInput"] textarea::placeholder {
        color: #A79BC4 !important;
    }
    [data-testid="stFileUploaderDropzone"] * {
        color: #6B5E80 !important;
    }
    [data-testid="stBottomBlockContainer"] {
        background: #FDFBFF !important;
    }
</style>
""", unsafe_allow_html=True)

DATA_DIR = "data"
CHUNK_SIZE = 700
CHUNK_OVERLAP = 100
TOP_K = 3
SIMILARITY_THRESHOLD = 0.18  # below this, trigger fallback

# ----------------------------------------------------------------------------
# EMBEDDINGS — via Ollama's embeddings API (no torch, no local ML libs required,
# so this works even under strict Application Control / Device Guard policies
# that block DLLs like torch's from loading inside Python)
# ----------------------------------------------------------------------------
def ollama_embed(texts, model, base_url):
    import requests
    vectors = []
    for t in texts:
        resp = requests.post(
            f"{base_url.rstrip('/')}/api/embeddings",
            json={"model": model, "prompt": t},
            timeout=60,
        )
        resp.raise_for_status()
        vectors.append(resp.json()["embedding"])
    return np.array(vectors, dtype=float)


def normalize_rows(mat):
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1
    return mat / norms



# ----------------------------------------------------------------------------
# DOCUMENT LOADING + CHUNKING
# ----------------------------------------------------------------------------
def read_pdf(file_obj_or_path):
    reader = PdfReader(file_obj_or_path)
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def read_txt(file_obj_or_path):
    if hasattr(file_obj_or_path, "read"):
        return file_obj_or_path.read().decode("utf-8", errors="ignore")
    with open(file_obj_or_path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Simple recursive-ish splitter: split on paragraphs first, then hard-wrap oversized ones."""
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk.strip())
        start = end - overlap
    return [c for c in chunks if len(c) > 20]


def load_default_knowledge_base():
    """Load predefined sample documents shipped in /data on first run."""
    docs = {}
    for path in sorted(glob.glob(os.path.join(DATA_DIR, "*"))):
        name = os.path.basename(path)
        if name.lower().endswith(".pdf"):
            docs[name] = read_pdf(path)
        elif name.lower().endswith(".txt"):
            docs[name] = read_txt(path)
    return docs


# ----------------------------------------------------------------------------
# SESSION STATE INIT
# ----------------------------------------------------------------------------
if "kb_docs" not in st.session_state:
    st.session_state.kb_docs = load_default_knowledge_base()  # {filename: raw_text}
if "chat" not in st.session_state:
    st.session_state.chat = []  # list of (role, text, sources)
if "questions_asked" not in st.session_state:
    st.session_state.questions_asked = 0
if "index_built" not in st.session_state:
    st.session_state.index_built = False
if "ollama_url" not in st.session_state:
    st.session_state.ollama_url = "http://localhost:11434"
if "embed_model" not in st.session_state:
    st.session_state.embed_model = "nomic-embed-text"
if "ollama_model" not in st.session_state:
    st.session_state.ollama_model = "llama3.2"
if "index_error" not in st.session_state:
    st.session_state.index_error = None


def build_index():
    """(Re)build chunk list + embedding matrix from all documents currently in the KB,
    using Ollama's embeddings API."""
    chunk_records = []  # list of dicts: {"doc": name, "text": chunk}
    for name, raw_text in st.session_state.kb_docs.items():
        for chunk in chunk_text(raw_text):
            chunk_records.append({"doc": name, "text": chunk})

    if not chunk_records:
        st.session_state.chunk_records = []
        st.session_state.embeddings = None
        st.session_state.index_built = True
        st.session_state.index_error = None
        return

    texts = [c["text"] for c in chunk_records]
    try:
        embeddings = ollama_embed(texts, st.session_state.embed_model, st.session_state.ollama_url)
        st.session_state.chunk_records = chunk_records
        st.session_state.embeddings = normalize_rows(embeddings)
        st.session_state.index_error = None
    except Exception as e:
        st.session_state.chunk_records = []
        st.session_state.embeddings = None
        st.session_state.index_error = (
            f"Could not build embeddings via Ollama at {st.session_state.ollama_url} ({e}). "
            f"Make sure `ollama serve` is running and you've pulled the embedding model "
            f"(`ollama pull {st.session_state.embed_model}`)."
        )
    st.session_state.index_built = True


if not st.session_state.index_built:
    with st.spinner("Building knowledge base index..."):
        build_index()


# ----------------------------------------------------------------------------
# RETRIEVAL
# ----------------------------------------------------------------------------
def retrieve(query, top_k=TOP_K):
    if st.session_state.embeddings is None or len(st.session_state.chunk_records) == 0:
        return []
    q_vec = ollama_embed([query], st.session_state.embed_model, st.session_state.ollama_url)[0]
    norm = np.linalg.norm(q_vec)
    q_vec = q_vec / norm if norm else q_vec
    sims = st.session_state.embeddings @ q_vec  # cosine sim since normalized
    top_idx = np.argsort(sims)[::-1][:top_k]
    results = []
    for i in top_idx:
        results.append({
            "doc": st.session_state.chunk_records[i]["doc"],
            "text": st.session_state.chunk_records[i]["text"],
            "score": float(sims[i]),
        })
    return results


# ----------------------------------------------------------------------------
# GENERATION (grounded answer)
# ----------------------------------------------------------------------------
SYSTEM_PROMPT = (
    "You are a helpful study assistant. Answer the user's question using ONLY the "
    "context provided below. If the context does not contain enough information to "
    "answer, say so clearly instead of guessing or inventing facts. Be concise."
)


def generate_with_ollama(question, context, model, base_url):
    import requests
    resp = requests.post(
        f"{base_url.rstrip('/')}/api/chat",
        json={
            "model": model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
            ],
            "stream": False,
        },
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json()["message"]["content"]


def generate_with_claude(question, context, api_key):
    import anthropic
    client = anthropic.Anthropic(api_key=api_key)
    message = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=400,
        system=SYSTEM_PROMPT,
        messages=[{
            "role": "user",
            "content": f"Context:\n{context}\n\nQuestion: {question}"
        }]
    )
    return "".join(b.text for b in message.content if hasattr(b, "text"))


def generate_answer(question, retrieved_chunks, engine, engine_config):
    """Route generation to the selected engine: local Ollama, Claude API, or a
    plain extractive fallback so the app always works end-to-end."""
    context = "\n\n".join(f"[Source: {c['doc']}]\n{c['text']}" for c in retrieved_chunks)

    if engine == "Ollama (local)":
        try:
            return generate_with_ollama(
                question, context,
                model=engine_config["ollama_model"],
                base_url=engine_config["ollama_url"],
            )
        except Exception as e:
            return (
                f"⚠️ Could not reach Ollama at {engine_config['ollama_url']} ({e}). "
                f"Make sure `ollama serve` is running and the model is pulled "
                f"(`ollama pull {engine_config['ollama_model']}`). "
                f"Showing retrieved context instead:\n\n{retrieved_chunks[0]['text']}"
            )

    elif engine == "Claude API" and engine_config.get("api_key"):
        try:
            return generate_with_claude(question, context, engine_config["api_key"])
        except Exception as e:
            return f"⚠️ Could not reach Claude ({e}). Showing retrieved context instead:\n\n{retrieved_chunks[0]['text']}"

    else:
        # No engine configured -> extractive fallback
        best = retrieved_chunks[0]["text"]
        snippet = best[:400] + ("…" if len(best) > 400 else "")
        return (
            "*(No answer engine configured — showing the most relevant passage found in your "
            "documents instead of a generated answer.)*\n\n" + snippet
        )


def handle_question(question, engine, engine_config):
    st.session_state.chat.append(("user", question, []))
    results = retrieve(question)

    if not results or results[0]["score"] < SIMILARITY_THRESHOLD:
        answer = (
            "I couldn't find anything relevant to that question in the current knowledge base. "
            "Try rephrasing, or upload a document that covers this topic."
        )
        st.session_state.chat.append(("bot", answer, []))
    else:
        answer = generate_answer(question, results, engine, engine_config)
        st.session_state.chat.append(("bot", answer, results))

    st.session_state.questions_asked += 1


# ----------------------------------------------------------------------------
# SIDEBAR
# ----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🌤️ Lumina AI")

    engine = st.selectbox(
        "Answer engine",
        ["Ollama (local)", "Claude API", "Extractive only (no LLM)"],
        help="Ollama runs a model on your own machine — no API key, no cost, no data leaving your computer."
    )

    st.session_state.ollama_url = st.text_input(
        "Ollama server URL", value=st.session_state.ollama_url,
        help="Used for embeddings, and for generation if 'Ollama (local)' is selected above."
    )
    st.session_state.embed_model = st.text_input(
        "Ollama embedding model", value=st.session_state.embed_model,
        help="Must be pulled first, e.g. `ollama pull nomic-embed-text`. Used to build the knowledge base index regardless of which answer engine you pick."
    )

    engine_config = {"ollama_url": st.session_state.ollama_url}
    if engine == "Ollama (local)":
        st.session_state.ollama_model = st.text_input(
            "Ollama chat model", value=st.session_state.ollama_model,
            help="Must already be pulled, e.g. `ollama pull llama3.2`"
        )
        engine_config["ollama_model"] = st.session_state.ollama_model
    elif engine == "Claude API":
        engine_config["api_key"] = st.text_input("Claude API key", type="password")

    if st.session_state.index_error:
        st.error(st.session_state.index_error)

    st.markdown("---")
    st.markdown("### 📚 Knowledge Base")
    n_chunks = len(st.session_state.get("chunk_records", []))
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f'<div class="stat-card"><div class="num">{len(st.session_state.kb_docs)}</div><div class="label">Docs</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="stat-card"><div class="num">{n_chunks}</div><div class="label">Chunks</div></div>', unsafe_allow_html=True)
    st.markdown(f'<div class="stat-card" style="margin-top:8px;"><div class="num">{st.session_state.questions_asked}</div><div class="label">Questions Asked</div></div>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### ⬆️ Add Document")
    uploaded = st.file_uploader("PDF or TXT", type=["pdf", "txt"], label_visibility="collapsed")
    if uploaded is not None:
        if uploaded.name not in st.session_state.kb_docs:
            if uploaded.name.lower().endswith(".pdf"):
                text = read_pdf(uploaded)
            else:
                text = read_txt(uploaded)
            st.session_state.kb_docs[uploaded.name] = text
            build_index()
            st.success(f"Indexed {uploaded.name}")
            st.rerun()

    st.markdown("### 🗂️ Documents")
    for name in list(st.session_state.kb_docs.keys()):
        col_a, col_b = st.columns([5, 1])
        with col_a:
            st.markdown(f'<div class="doc-row">📄 {name}</div>', unsafe_allow_html=True)
        with col_b:
            if st.button("🗑️", key=f"del_{name}"):
                del st.session_state.kb_docs[name]
                build_index()
                st.rerun()

    st.markdown("---")
    if st.button("🔁 Rebuild Index", use_container_width=True):
        build_index()
        st.success("Index rebuilt from current documents.")
    if st.button("🧹 Clear Chat", use_container_width=True):
        st.session_state.chat = []
        st.rerun()

# ----------------------------------------------------------------------------
# MAIN — HERO
# ----------------------------------------------------------------------------
st.markdown("""
<div class="hero">
    <h1>🌤️ Lumina AI</h1>
    <p>Retrieval-Augmented Knowledge Assistant</p>
    <p style="font-size:0.8rem;color:#7A6AA0;">Answers are grounded in your uploaded documents, with sources shown for every response.</p>
</div>
""", unsafe_allow_html=True)

st.markdown("##### Try asking:")
quick_qs = [
    "What is Retrieval-Augmented Generation?",
    "What are the main types of machine learning?",
    "What skills are needed for an AI internship?",
    "What is prompt engineering?",
]
cols = st.columns(4)
for col, q in zip(cols, quick_qs):
    with col:
        if st.button(q, use_container_width=True, key=q):
            handle_question(q, engine, engine_config)
            st.rerun()

st.write("")

# ----------------------------------------------------------------------------
# CHAT DISPLAY
# ----------------------------------------------------------------------------
if st.session_state.chat:
    st.markdown("##### Conversation")
    for role, msg, sources in st.session_state.chat:
        if role == "user":
            st.markdown(f'<div class="chat-user">{msg}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="chat-bot">{msg}</div>', unsafe_allow_html=True)
            if sources:
                src_lines = "".join(
                    f"<div>📄 <b>{s['doc']}</b> — similarity {s['score']:.2f}</div>" for s in sources
                )
                st.markdown(f'<div class="source-box">Sources:<br>{src_lines}</div>', unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# CHAT INPUT
# ----------------------------------------------------------------------------
user_q = st.chat_input("Ask a question about your documents…")
if user_q:
    handle_question(user_q, engine, engine_config)
    st.rerun()

st.markdown(
    "<p style='text-align:center;color:#B0A8C9;font-size:0.75rem;margin-top:18px;'>"
    "Lumina AI · RAG prototype for InnoViast Week 4 Assignment</p>",
    unsafe_allow_html=True
)
