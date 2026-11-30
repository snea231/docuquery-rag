import os
import streamlit as st
from ingest import add_document
from rag import answer

st.set_page_config(page_title="DocuQuery RAG", page_icon="📄")
st.title("📄 DocuQuery RAG")
st.caption("Upload a PDF and ask questions. Answers come only from your documents.")

os.makedirs("Data", exist_ok=True)

with st.sidebar:
    st.header("Upload a document")
    f = st.file_uploader("PDF file", type="pdf")
    if f and st.button("Index document"):
        path = os.path.join("Data", f.name)
        with open(path, "wb") as out:
            out.write(f.getbuffer())
        with st.spinner("Indexing..."):
            n = add_document(path)
        st.success(f"Indexed {n} chunks from {f.name}")

if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.write(m["content"])
        if m.get("sources"):
            st.caption("Sources: " + m["sources"])

q = st.chat_input("Ask a question about your documents")
if q:
    st.session_state.messages.append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.write(q)
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            ans, src = answer(q)
        pages = sorted({(s["file"], s["page"]) for s in src})
        src_text = ", ".join(f"{fn} p.{pg}" for fn, pg in pages)
        st.write(ans)
        if src_text:
            st.caption("Sources: " + src_text)
    st.session_state.messages.append(
        {"role": "assistant", "content": ans, "sources": src_text}
    )