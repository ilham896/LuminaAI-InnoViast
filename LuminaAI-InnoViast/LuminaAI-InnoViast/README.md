# 🌤️ Lumina AI — Retrieval-Augmented Knowledge Assistant

**InnoViast Internship · Track 03 – AI Solutions Engineering · Week 4 · Assignment 4**

A RAG (Retrieval-Augmented Generation) chatbot that answers questions using only the content of uploaded or predefined documents, shows its sources, and clearly tells the user when an answer isn't in the knowledge base.

---

## Problem Statement

General-purpose language models can "hallucinate" — confidently stating facts that aren't true or that come from nowhere the user can verify. For a knowledge assistant to be trustworthy (e.g., for study notes, internal docs, or product manuals), its answers need to be **grounded** in real source material and **traceable** back to that source. Lumina AI solves this by retrieving relevant document chunks before generating an answer, and refusing to answer when nothing relevant is found.

## Features

- 📥 **Document ingestion** — upload PDF or TXT files, or use the bundled sample knowledge base
- ✂️ **Chunking** — documents are split into overlapping ~700-character chunks for precise retrieval
- 🧠 **Embeddings** — each chunk is embedded via Ollama's local embeddings API (e.g. `nomic-embed-text`) — no torch/PyTorch install required, which also means it works on machines with strict Application Control / Device Guard policies that block ML library DLLs
- 🔍 **Vector retrieval** — cosine similarity search over an in-memory embedding index returns the top-3 most relevant chunks per question
- ✨ **Context-aware generation** — retrieved chunks are passed to a language model, which is instructed to answer only from that context. Choose between:
  - **Ollama (local)** — runs a model on your own machine, free, no API key, no data leaves your computer
  - **Claude API** — cloud-hosted, requires your own API key
  - **Extractive only** — no LLM at all, just shows the top retrieved passage (useful for testing retrieval in isolation)
- 📄 **Source references** — every generated answer shows which document(s) it came from, with similarity scores
- 🚫 **Fallback handling** — if no chunk is relevant enough (similarity below threshold), the app clearly says it can't find an answer instead of guessing
- 🎨 Clean, light pastel UI built in Streamlit

## Architecture

```mermaid
flowchart TD
    A[User uploads PDF/TXT<br/>or uses sample docs] --> B[Document Ingestion]
    B --> C[Chunking<br/>700 chars, 100 overlap]
    C --> D[Ollama Embeddings API<br/>e.g. nomic-embed-text]
    D --> E[(In-memory<br/>Vector Index)]

    F[User Question] --> G[Embed Question<br/>via Ollama]
    G --> H[Cosine Similarity Search<br/>top-k = 3]
    E --> H
    H --> I{Best score ≥<br/>threshold?}
    I -- No --> J[Fallback message:<br/>'not found in knowledge base']
    I -- Yes --> K[Build Prompt:<br/>question + retrieved chunks]
    K --> L{Selected Engine}
    L -- local --> L1[Ollama<br/>e.g. llama3.2]
    L -- cloud --> L2[Claude API<br/>claude-sonnet-4-6]
    L1 --> M[Grounded Answer]
    L2 --> M[Grounded Answer]
    M --> N[Display Answer<br/>+ Source Documents<br/>+ Similarity Scores]
    J --> N
```

## Tech Stack

| Layer | Choice |
|---|---|
| UI / App framework | Streamlit |
| Document parsing | pypdf |
| Embeddings | Ollama embeddings API (e.g. `nomic-embed-text`) — no torch required |
| Vector search | NumPy cosine similarity (in-memory) |
| Generation | Ollama (local model) or Claude API (`claude-sonnet-4-6`) |
| Language | Python 3.10+ |

> **Note on scale**: the in-memory NumPy index is intentionally simple for a demo-sized knowledge base (a handful of documents). For a production knowledge base, swap this layer for a persistent vector database such as **Chroma**, **Pinecone**, or **FAISS** — the chunking/embedding/retrieval interface would stay the same.

## Setup

1. Clone the repo and enter the folder:
   ```bash
   git clone https://github.com/<your-username>/LuminaAI-InnoViast.git
   cd LuminaAI-InnoViast
   ```
2. Create a virtual environment and install dependencies:
   ```bash
   python -m venv venv
   source venv/bin/activate   # Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. Run the app locally:
   ```bash
   streamlit run app.py
   ```
4. In the sidebar, pick an **Answer engine** and make sure Ollama has the models you need pulled:
   ```
   ollama pull nomic-embed-text
   ollama pull llama3.2
   ```
   The embedding model (`nomic-embed-text`) is used to build the knowledge base index **regardless of which answer engine you pick** — it powers retrieval, not just Ollama generation.
   - **Ollama (local)** — recommended if you have [Ollama](https://ollama.com) installed. Make sure it's running (`ollama serve`, or it's already running as a background service). Default URL is `http://localhost:11434` — change it if Ollama runs elsewhere.
   - **Claude API** — paste your own Anthropic API key. Note: you still need Ollama running locally for embeddings even in this mode.
   - **Extractive only** — no LLM for generation; just shows the top retrieved passage. Still needs Ollama running for embeddings.

## Deployment

Deployed on **Streamlit Community Cloud**: `<add your live deployment link here>`

> ⚠️ **Important**: because embeddings now run through Ollama (to avoid the torch/DLL dependency), the app needs to reach an Ollama server for **both** retrieval and generation. A Streamlit Cloud server cannot reach `localhost:11434` on your own laptop, so this setup runs best **locally** for development/demo purposes. For a fully cloud-deployed version, you'd need to either point `Ollama server URL` at a publicly reachable Ollama instance, or swap the embedding step back to a hosted embeddings API (e.g. Claude/OpenAI/Cohere embeddings) for the deployed build.

To deploy your own copy anyway (e.g. for the extractive-only or Claude-API generation modes, pointing at a reachable Ollama host for embeddings):
1. Push this repo to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io), connect your GitHub, and select this repo with `app.py` as the entry point.
3. (Optional) Add your Claude API key as a Streamlit secret instead of pasting it in the UI each time — never commit it to the repo.

## Sample Knowledge Base

Five sample documents are bundled in `/data`, covering: intro to AI, machine learning basics, what RAG is, prompt engineering, and AI career skills — enough to demonstrate multi-document retrieval and source attribution out of the box.

## Testing

See [`docs/evaluation_sheet.md`](docs/evaluation_sheet.md) for 10 test questions (in-scope, out-of-scope, and edge cases) used to verify retrieval accuracy and fallback behavior.

## Screenshots

*(Add 3–5 screenshots here: hero screen, a grounded answer with sources, the fallback message, document upload, and the sidebar knowledge base stats.)*

## Learning Outcomes

- Implemented a full RAG pipeline from scratch (ingestion → chunking → embedding → retrieval → grounded generation) rather than relying on a pre-built framework, to understand what LangChain/LlamaIndex abstract away.
- Learned why chunk size and overlap affect retrieval precision, and how a similarity threshold prevents hallucinated answers when no relevant content exists.
- Practiced designing a UI that makes AI-system trust visible to the user (showing sources and similarity scores rather than just a black-box answer).

## Repository Structure

```
LuminaAI-InnoViast/
├── app.py                    # Main Streamlit RAG application
├── requirements.txt
├── README.md
├── AI_USAGE.md
├── data/                     # Sample knowledge base documents
└── docs/
    └── evaluation_sheet.md   # Test questions + evaluation results
```
