# DocChat — RAG Document Assistant

A premium RAG (Retrieval-Augmented Generation) system built with Flask and NVIDIA NIM API.

## Features
- **Multi-Format Support**: Upload PDF, DOCX, PPTX, TXT, and MD files.
- **NVIDIA NIM Integration**:
  - LLM: `stepfun-ai/step-3.5-flash`
  - Embeddings: `nvidia/llama-3.2-nv-embedqa-1b-v2`
- **Vector Search**: Powered by FAISS for fast and relevant context retrieval.
- **Premium UI**: Modern dark theme with glassmorphism, animations, and responsive design.

## Setup

1. **Clone the repository**:
   ```bash
   git clone https://github.com/Sanchit-Jadhav-23/Chatwithdocs.git
   cd Chatwithdocs
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure API Keys**:
   Create a `.env` file in the root directory:
   ```env
   NVIDIA_API_KEY_1=your_api_key_here
   ```

4. **Run the application**:
   ```bash
   python app.py
   ```
   Open `http://localhost:5000` in your browser.

## How it Works
1. **Indexing**: Documents are parsed, chunked, and converted into embeddings using NVIDIA's embedding models. These are stored in a FAISS vector index.
2. **Retrieval**: When you ask a question, the query is embedded and the most relevant chunks are retrieved from the FAISS index.
3. **Generation**: The retrieved chunks are provided as context to the Step 3.5 Flash model, which generates a grounded response.
