"""
ingest.py — PDF ingestion: load → split → embed → store in ChromaDB
"""

import io
import os
from langchain_community.document_loaders import PyMuPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
import tempfile

CHROMA_DIR  = "./chroma_store"
COLLECTION  = "rag_docs"
CHUNK_SIZE  = int(os.getenv("CHUNK_SIZE", 500))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 50))


def ingest_pdf(pdf_bytes: bytes, filename: str) -> int:
    """
    Ingest a PDF:
      1. Write to temp file (PyMuPDFLoader needs a path)
      2. Split into chunks
      3. Embed + store in ChromaDB
    Returns: number of chunks created
    """
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp.write(pdf_bytes)
        tmp_path = tmp.name

    loader = PyMuPDFLoader(tmp_path)
    documents = loader.load()

    # Tag each doc with its original filename as source
    for doc in documents:
        doc.metadata["source"] = filename

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
    )
    chunks = splitter.split_documents(documents)

    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION,
        persist_directory=CHROMA_DIR,
    )

    os.unlink(tmp_path)
    return len(chunks)
