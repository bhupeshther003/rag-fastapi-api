"""
Production RAG API — main.py
FastAPI entry point with OAuth2 auth, upload & query endpoints.
"""

from fastapi import FastAPI, UploadFile, File, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordRequestForm
from fastapi.middleware.cors import CORSMiddleware
import time

from app.auth import authenticate_user, create_access_token, get_current_user
from app.ingest import ingest_pdf
from app.rag import query_rag
from app.schemas import QueryResponse, TokenResponse, HealthResponse

app = FastAPI(
    title="Production RAG API",
    description="LangChain + ChromaDB + FastAPI — by Bhupesh V. Ther",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Auth ─────────────────────────────────────────────────────────────
@app.post("/auth/token", response_model=TokenResponse, tags=["Auth"])
async def login(form_data: OAuth2PasswordRequestForm = Depends()):
    user = authenticate_user(form_data.username, form_data.password)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid credentials",
            headers={"WWW-Authenticate": "Bearer"},
        )
    token = create_access_token(data={"sub": user["username"]})
    return {"access_token": token, "token_type": "bearer"}


# ── Upload ───────────────────────────────────────────────────────────
@app.post("/upload", tags=["RAG"])
async def upload_document(
    file: UploadFile = File(...),
    current_user: dict = Depends(get_current_user),
):
    """Ingest a PDF into the ChromaDB vector store."""
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files supported.")
    contents = await file.read()
    num_chunks = ingest_pdf(contents, filename=file.filename)
    return {
        "message": f"✅ Ingested '{file.filename}'",
        "chunks_created": num_chunks,
        "user": current_user["username"],
    }


# ── Query ────────────────────────────────────────────────────────────
@app.get("/query", response_model=QueryResponse, tags=["RAG"])
async def query(
    q: str,
    k: int = 4,
    current_user: dict = Depends(get_current_user),
):
    """Ask a question against ingested documents."""
    start = time.perf_counter()
    result = query_rag(question=q, k=k)
    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    return {
        "question": q,
        "answer": result["answer"],
        "sources": result["sources"],
        "latency_ms": latency_ms,
        "tokens_used": result.get("tokens_used", 0),
    }


# ── Health ───────────────────────────────────────────────────────────
@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health():
    return {"status": "ok", "version": "1.0.0"}
