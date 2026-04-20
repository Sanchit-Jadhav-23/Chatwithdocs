import os
import uuid
import json
import requests
import numpy as np
import faiss
from flask import Flask, request, jsonify, render_template
from docx import Document
from pypdf import PdfReader
from pptx import Presentation
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max upload

# ── NVIDIA NIM Configuration ──────────────────────────────────────────────
NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY_1")
NIM_BASE_URL = "https://integrate.api.nvidia.com/v1"
LLM_MODEL = "stepfun-ai/step-3.5-flash"
EMBED_MODEL = "nvidia/llama-3.2-nv-embedqa-1b-v2"
EMBED_DIM = 2048  # dimension for nv-embedqa-1b-v2

# ── In-Memory Storage ────────────────────────────────────────────────────
documents = {}       # id -> { name, chunks: [str] }
chunk_index = []     # flat list of (doc_id, chunk_text)
faiss_index = None   # FAISS index


def get_headers():
    return {
        "Authorization": f"Bearer {NVIDIA_API_KEY}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }


# ── Text Extraction & Chunking ───────────────────────────────────────────
def extract_text_from_docx(file_storage):
    """Extract all text from a .docx file."""
    doc = Document(file_storage)
    paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    return "\n\n".join(paragraphs)


def extract_text_from_pdf(file_storage):
    """Extract all text from a .pdf file."""
    reader = PdfReader(file_storage)
    text = ""
    for page in reader.pages:
        content = page.extract_text()
        if content:
            text += content + "\n\n"
    return text


def extract_text_from_pptx(file_storage):
    """Extract all text from a .pptx file."""
    prs = Presentation(file_storage)
    text = ""
    for slide in prs.slides:
        for shape in slide.shapes:
            if hasattr(shape, "text"):
                text += shape.text + "\n"
        text += "\n"
    return text


def extract_text_from_plain(file_storage):
    """Extract text from .txt or .md files."""
    return file_storage.read().decode("utf-8", errors="ignore")


def chunk_text(text, chunk_size=500, overlap=50):
    """Split text into overlapping chunks by character count."""
    words = text.split()
    chunks = []
    current_chunk = []
    current_len = 0

    for word in words:
        current_chunk.append(word)
        current_len += len(word) + 1
        if current_len >= chunk_size:
            chunks.append(" ".join(current_chunk))
            # Keep last `overlap` words for context continuity
            overlap_words = current_chunk[-overlap:] if len(current_chunk) > overlap else current_chunk
            current_chunk = list(overlap_words)
            current_len = sum(len(w) + 1 for w in current_chunk)

    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks


# ── NVIDIA NIM API Calls ─────────────────────────────────────────────────
def get_embeddings(texts, input_type="passage"):
    """Get embeddings from NVIDIA NIM embedding API."""
    all_embeddings = []
    batch_size = 10  # API might have limits

    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        payload = {
            "input": batch,
            "model": EMBED_MODEL,
            "input_type": input_type,
            "encoding_format": "float",
            "truncate": "END",
        }
        resp = requests.post(
            f"{NIM_BASE_URL}/embeddings",
            headers=get_headers(),
            json=payload,
            timeout=60,
        )
        resp.raise_for_status()
        data = resp.json()
        for item in sorted(data["data"], key=lambda x: x["index"]):
            all_embeddings.append(item["embedding"])

    return np.array(all_embeddings, dtype=np.float32)


def chat_completion(messages, temperature=0.3, max_tokens=1024):
    """Call NVIDIA NIM chat completion with Step 3.5 Flash."""
    payload = {
        "model": LLM_MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    resp = requests.post(
        f"{NIM_BASE_URL}/chat/completions",
        headers=get_headers(),
        json=payload,
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


# ── FAISS Index Management ───────────────────────────────────────────────
def rebuild_index():
    """Rebuild the FAISS index from all stored chunks."""
    global faiss_index, chunk_index

    chunk_index = []
    for doc_id, doc_data in documents.items():
        for chunk in doc_data["chunks"]:
            chunk_index.append((doc_id, chunk))

    if not chunk_index:
        faiss_index = None
        return

    texts = [c[1] for c in chunk_index]
    embeddings = get_embeddings(texts, input_type="passage")

    faiss_index = faiss.IndexFlatIP(embeddings.shape[1])  # Inner product (cosine after normalization)
    # Normalize for cosine similarity
    faiss.normalize_L2(embeddings)
    faiss_index.add(embeddings)


def search_chunks(query, top_k=5):
    """Search the FAISS index for the most relevant chunks."""
    if faiss_index is None or faiss_index.ntotal == 0:
        return []

    query_embedding = get_embeddings([query], input_type="query")
    faiss.normalize_L2(query_embedding)

    scores, indices = faiss_index.search(query_embedding, min(top_k, faiss_index.ntotal))

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx >= 0:
            doc_id, chunk_text = chunk_index[idx]
            results.append({
                "doc_id": doc_id,
                "doc_name": documents[doc_id]["name"],
                "text": chunk_text,
                "score": float(score),
            })
    return results


# ── Routes ───────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload():
    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400

    file = request.files["file"]
    if not file.filename:
        return jsonify({"error": "No file selected"}), 400

    ext = file.filename.lower().split(".")[-1]
    supported_exts = ["docx", "pdf", "pptx", "txt", "md"]
    if ext not in supported_exts:
        return jsonify({"error": f"Unsupported file type. Supported: {', '.join(supported_exts)}"}), 400

    try:
        if ext == "docx":
            text = extract_text_from_docx(file)
        elif ext == "pdf":
            text = extract_text_from_pdf(file)
        elif ext == "pptx":
            text = extract_text_from_pptx(file)
        elif ext in ["txt", "md"]:
            text = extract_text_from_plain(file)
        else:
            return jsonify({"error": "Unsupported file type"}), 400

        if not text.strip():
            return jsonify({"error": "The document appears to be empty"}), 400

        chunks = chunk_text(text)
        doc_id = str(uuid.uuid4())[:8]

        documents[doc_id] = {
            "name": file.filename,
            "chunks": chunks,
            "char_count": len(text),
        }

        rebuild_index()

        return jsonify({
            "id": doc_id,
            "name": file.filename,
            "chunks": len(chunks),
            "characters": len(text),
        })
    except Exception as e:
        return jsonify({"error": f"Failed to process document: {str(e)}"}), 500


@app.route("/documents", methods=["GET"])
def list_documents():
    docs = []
    for doc_id, doc_data in documents.items():
        docs.append({
            "id": doc_id,
            "name": doc_data["name"],
            "chunks": len(doc_data["chunks"]),
            "characters": doc_data["char_count"],
        })
    return jsonify(docs)


@app.route("/documents/<doc_id>", methods=["DELETE"])
def delete_document(doc_id):
    if doc_id not in documents:
        return jsonify({"error": "Document not found"}), 404

    del documents[doc_id]
    if documents:
        rebuild_index()
    else:
        global faiss_index, chunk_index
        faiss_index = None
        chunk_index = []

    return jsonify({"success": True})


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json()
    if not data or "message" not in data:
        return jsonify({"error": "No message provided"}), 400

    user_message = data["message"]
    chat_history = data.get("history", [])

    if not documents:
        return jsonify({"error": "Please upload a document first"}), 400

    try:
        # Retrieve relevant chunks
        results = search_chunks(user_message, top_k=5)

        # Build context from retrieved chunks
        context_parts = []
        for i, r in enumerate(results, 1):
            context_parts.append(f"[Source: {r['doc_name']}]\n{r['text']}")
        context = "\n\n---\n\n".join(context_parts)

        # Build messages for the LLM
        system_prompt = (
            "You are a helpful document assistant. Answer the user's questions based on the "
            "provided document context. If the answer is not found in the context, say so clearly. "
            "Always be accurate, concise, and cite which document the information comes from when possible.\n\n"
            f"## Document Context\n\n{context}"
        )

        messages = [{"role": "system", "content": system_prompt}]

        # Include recent chat history for conversational context
        for msg in chat_history[-6:]:  # last 3 exchanges
            messages.append({"role": msg["role"], "content": msg["content"]})

        messages.append({"role": "user", "content": user_message})

        answer = chat_completion(messages)

        # Return answer with sources
        sources = list({r["doc_name"] for r in results})
        return jsonify({
            "answer": answer,
            "sources": sources,
            "chunks_used": len(results),
        })
    except Exception as e:
        return jsonify({"error": f"Chat failed: {str(e)}"}), 500


if __name__ == "__main__":
    print("\n🚀 RAG Document Chat starting on http://localhost:5000\n")
    app.run(debug=True, port=5000)
