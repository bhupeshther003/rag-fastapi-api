"""schemas.py — Pydantic response models"""
from typing import List
from pydantic import BaseModel


class TokenResponse(BaseModel):
    access_token: str
    token_type: str


class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: List[str]
    latency_ms: float
    tokens_used: int


class HealthResponse(BaseModel):
    status: str
    version: str
