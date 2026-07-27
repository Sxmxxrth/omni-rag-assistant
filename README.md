# 📚 OmniRAG Assistant (100% Local & Free)

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![LangChain](https://img.shields.io/badge/LangChain-0.1+-green.svg)
![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector_Store-orange.svg)
![Ollama](https://img.shields.io/badge/Ollama-Local_LLM-black.svg)

An enterprise-grade Retrieval-Augmented Generation (RAG) pipeline that allows you to chat with your PDF documents. The entire pipeline runs **100% locally** on your machine—no API keys required and no data leaves your computer.

## 🚀 Features
- **Local Embeddings**: Uses `sentence-transformers` (`all-MiniLM-L6-v2`) via HuggingFace to embed document chunks into vectors without relying on OpenAI.
- **Vector Database**: Uses **ChromaDB** to store and perform semantic similarity searches on the document chunks.
- **Local Generation**: Uses **Ollama** to serve powerful open-source models (like Llama 3 or Mistral) locally for the generation step.
- **Citation System**: The Streamlit UI expands to show you exactly which chunks of the PDF the LLM used to construct its answer.

## 🛠️ Installation & Setup

1. **Install Ollama**
   To run the LLM locally, you must install [Ollama](https://ollama.com/) and pull a model:
   ```bash
   # In a separate terminal
   ollama run llama3
   ```

2. **Clone the repository**:
   ```bash
   git clone https://github.com/Sxmxxrth/omni-rag-assistant.git
   cd omni-rag-assistant
   ```

3. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the Application**:
   ```bash
   streamlit run app.py
   ```

## 🧠 Architecture
1. **Ingestion**: `PyPDFLoader` extracts text from the uploaded PDF.
2. **Chunking**: `RecursiveCharacterTextSplitter` breaks the text into manageable 1000-character chunks with a 200-character overlap to preserve context.
3. **Retrieval**: User queries are embedded and compared against the ChromaDB vector store using Cosine Similarity to fetch the top 3 most relevant chunks.
4. **Generation**: The retrieved chunks are stuffed into a LangChain prompt and sent to the local Llama 3 model to generate a concise, grounded answer.



## 📁 Production Directory Structure

```text
📁 omni-rag-assistant/
├── 📄 README.md
├── 📄 app.py
├── 📁 config/
│   └── 📄 settings.yaml
├── 📄 requirements.txt
├── 📁 src/
│   ├── 📄 __init__.py
│   ├── 📄 engine.py
│   ├── 📄 parser.py
│   └── 📄 vector_store.py
└── 📁 tests/
    ├── 📄 __init__.py
    └── 📄 test_smoke.py
```

## 🧪 Running Automated Tests

To run the automated production test suite, execute:

```bash
pytest tests/  # or python -m unittest discover -s tests
```
## 📝 License
MIT License
