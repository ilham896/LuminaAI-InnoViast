# AI Usage Disclosure

This document explains how AI tools were used while building **Lumina AI**, per the assignment's working rules ("you may use AI tools for ideation, debugging, UI suggestions, and documentation, but you must understand and explain your own work").

## Where AI (Claude) was used

- **Ideation**: Discussing the overall RAG pipeline structure (ingestion → chunking → embedding → retrieval → generation → source display → fallback) and how it maps to the assignment's professional scope.
- **Code scaffolding**: Generating the initial Streamlit app structure, including the sidebar layout, chunking function, retrieval logic, and the light pastel UI theme.
- **Debugging support**: Verifying chunking/retrieval logic against sample data and checking the app's Python syntax before deployment. Also diagnosed a Windows "Application Control policy" (Device Guard/WDAC) error that blocked `torch`'s DLLs from loading, and switched the embedding step from `sentence-transformers` (which depends on torch) to Ollama's local embeddings API, which avoids loading any ML library DLLs inside the Python process.
- **Documentation**: Drafting this file, the README, the evaluation sheet, and the sample knowledge base text documents.

## What was NOT auto-generated / requires your own understanding

- **You must review and be able to explain**: why chunk size/overlap were chosen (700 characters / 100 overlap), why embeddings are generated via Ollama's local API instead of a Python ML library (avoids the torch DLL being blocked by strict Application Control / Device Guard policies, and needs no separate large PyTorch install), why the similarity threshold (0.18) was set for the fallback trigger, and the tradeoffs of using an in-memory vector index instead of a persistent vector database like Chroma or Pinecone.
- **You are responsible for**: testing the deployed app against the evaluation sheet, tuning the threshold/top-k if retrieval quality is poor on your final document set, and writing your own reflections for any submission fields that ask about your learning process.
- **Before submitting**, you should be able to explain in your own words:
  1. Why RAG reduces hallucination compared to asking a language model a question with no context.
  2. Why documents are split into chunks instead of embedding whole documents.
  3. What the similarity score means and why a threshold is needed for the fallback.
  4. What would need to change to scale this from 5 sample documents to a large real-world knowledge base (e.g., swapping the in-memory index for Chroma/Pinecone/FAISS with persistent storage).

## Model used for generation

The app supports two generation backends, selected in the sidebar:
- **Ollama (local)** — sends the prompt to a locally running Ollama server (default `http://localhost:11434`), using whatever model the user has pulled (e.g. `llama3.2`). No data leaves the user's machine and no API key is required.
- **Claude API** — calls the Claude API (`claude-sonnet-4-6`) at runtime, using an API key supplied by the user in the sidebar.

No API key is hardcoded or committed to this repository in either case.
