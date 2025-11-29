"""RAG state definition for LangGraph"""
from typing import List, Dict
from pydantic import BaseModel
from langchain_core.documents import Document


class RAGState(BaseModel):
    """State object for RAG workflow"""
    
    question: str
    retrieved_docs: List[Document] = []
    answer: str = ""
    session_id: str = "default"
    conversation_history: str = ""