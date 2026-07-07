import streamlit as st
import os
import tempfile
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.llms import Ollama
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

st.set_page_config(page_title="OmniRAG Assistant", page_icon="📚", layout="wide")

st.title("📚 OmniRAG Assistant (100% Local & Free)")
st.markdown("Upload a PDF document and ask questions about it. This system uses **ChromaDB** for vector storage and **Ollama (Llama 3)** for generation, ensuring all your data stays strictly on your machine.")

# Sidebar for configuration
with st.sidebar:
    st.header("⚙️ Settings")
    st.markdown("Ensure you have [Ollama](https://ollama.com/) installed and running locally with the `llama3` model (`ollama run llama3`).")
    model_name = st.selectbox("Select Local Model", ["llama3", "mistral", "gemma"])
    
    st.markdown("---")
    uploaded_file = st.file_uploader("Upload a PDF Document", type="pdf")

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if uploaded_file is not None and st.session_state.vector_store is None:
    with st.spinner("Processing PDF (Extracting, Chunking, Embedding)..."):
        # Save temp file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            tmp_path = tmp_file.name
            
        # Load PDF
        loader = PyPDFLoader(tmp_path)
        docs = loader.load()
        
        # Split Text
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        splits = text_splitter.split_documents(docs)
        
        # Embeddings (Local via SentenceTransformers)
        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        
        # Vector Store (Chroma)
        vector_store = Chroma.from_documents(documents=splits, embedding=embeddings)
        st.session_state.vector_store = vector_store
        
        os.unlink(tmp_path)
        st.success(f"Successfully processed {len(docs)} pages into {len(splits)} chunks!")

# Chat Interface
if st.session_state.vector_store is not None:
    st.markdown("### Chat with your Document")
    
    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # React to user input
    if prompt := st.chat_input("Ask a question about the uploaded document..."):
        # Display user message
        st.chat_message("user").markdown(prompt)
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        # RAG Pipeline
        try:
            llm = Ollama(model=model_name)
            retriever = st.session_state.vector_store.as_retriever(search_kwargs={"k": 3})
            
            system_prompt = (
                "You are an assistant for question-answering tasks. "
                "Use the following pieces of retrieved context to answer the question. "
                "If you don't know the answer, say that you don't know. "
                "Use three sentences maximum and keep the answer concise."
                "\\n\\n"
                "{context}"
            )
            
            prompt_template = ChatPromptTemplate.from_messages([
                ("system", system_prompt),
                ("human", "{input}"),
            ])
            
            question_answer_chain = create_stuff_documents_chain(llm, prompt_template)
            rag_chain = create_retrieval_chain(retriever, question_answer_chain)
            
            with st.spinner("Thinking..."):
                response = rag_chain.invoke({"input": prompt})
                answer = response["answer"]
                
            # Display assistant response
            with st.chat_message("assistant"):
                st.markdown(answer)
                # Show citations
                with st.expander("View Source Documents"):
                    for i, doc in enumerate(response["context"]):
                        st.write(f"**Source {i+1}** (Page {doc.metadata.get('page', 'Unknown')}):")
                        st.write(doc.page_content)
                        st.markdown("---")
                        
            st.session_state.messages.append({"role": "assistant", "content": answer})
            
        except Exception as e:
            st.error(f"Error communicating with local LLM. Is Ollama running? Details: {e}")
else:
    st.info("Please upload a PDF document in the sidebar to get started.")
