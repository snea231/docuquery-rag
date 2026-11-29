import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from ingest import load_store

load_dotenv()

llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0)

PROMPT = """You are a helpful assistant. Answer ONLY using the context below.
If the answer is not in the context, say "I don't know based on the uploaded documents."

Context:
{context}

Question: {question}

Answer:"""


def answer(question: str, k: int = 4):
    store = load_store()
    if store is None:
        return "No documents uploaded yet.", []

    docs = store.as_retriever(search_kwargs={"k": k}).invoke(question)
    context = "\n\n".join(d.page_content for d in docs)
    resp = llm.invoke(PROMPT.format(context=context, question=question))

    sources = [
        {
            "file": os.path.basename(d.metadata.get("source", "")),
            "page": d.metadata.get("page", 0) + 1,
        }
        for d in docs
    ]
    return resp.content, sources


if __name__ == "__main__":
    # Quick terminal test: python rag.py
    q = input("Ask a question: ")
    ans, src = answer(q)
    print("\nAnswer:", ans)
    print("Sources:", src)