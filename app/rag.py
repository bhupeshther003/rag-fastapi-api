"""
rag.py — LangChain RAG chain using ChromaDB retriever + GPT-4o
"""

import os
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain.chains import RetrievalQAWithSourcesChain
from langchain.prompts import PromptTemplate

CHROMA_DIR = "./chroma_store"
COLLECTION  = "rag_docs"

PROMPT_TEMPLATE = """You are a helpful assistant. Answer the question using ONLY the context provided.
If the answer is not in the context, say "I don't have enough information."

Context:
{summaries}

Question: {question}
Answer:"""

_prompt = PromptTemplate(
    template=PROMPT_TEMPLATE,
    input_variables=["summaries", "question"],
)


def _get_chain(k: int = 4):
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vectorstore = Chroma(
        collection_name=COLLECTION,
        embedding_function=embeddings,
        persist_directory=CHROMA_DIR,
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": k})
    llm = ChatOpenAI(model="gpt-4o", temperature=0)
    chain = RetrievalQAWithSourcesChain.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        chain_type_kwargs={"prompt": _prompt},
        return_source_documents=True,
    )
    return chain


def query_rag(question: str, k: int = 4) -> dict:
    """Run RAG chain and return answer + sources."""
    chain = _get_chain(k)
    result = chain.invoke({"question": question})
    sources = list({
        doc.metadata.get("source", "Unknown")
        for doc in result.get("source_documents", [])
    })
    return {
        "answer": result.get("answer", ""),
        "sources": sources,
        "tokens_used": result.get("usage", {}).get("total_tokens", 0),
    }
