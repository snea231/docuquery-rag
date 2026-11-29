import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

INDEX_DIR = "faiss_index"
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


def load_and_chunk(path: str):
    docs = PyPDFLoader(path).load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    return splitter.split_documents(docs)


def add_document(path: str) -> int:
    """Chunk a PDF and add it to the FAISS index. Returns the number of chunks."""
    chunks = load_and_chunk(path)
    if os.path.exists(INDEX_DIR):
        store = FAISS.load_local(INDEX_DIR, embeddings, allow_dangerous_deserialization=True)
        store.add_documents(chunks)
    else:
        store = FAISS.from_documents(chunks, embeddings)
    store.save_local(INDEX_DIR)
    return len(chunks)


def load_store():
    if not os.path.exists(INDEX_DIR):
        return None
    return FAISS.load_local(INDEX_DIR, embeddings, allow_dangerous_deserialization=True)