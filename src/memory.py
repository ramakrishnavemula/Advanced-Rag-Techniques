"""ChromaDB-based Persistent Conversation Memory"""

import chromadb
from chromadb.config import Settings
from datetime import datetime
from typing import List, Dict, Optional
import uuid


class ConversationMemory:
    """Manages persistent conversation history using ChromaDB"""
    
    def __init__(self, persist_directory: str = "./chroma_memory"):
        """
        Initialize ChromaDB client for conversation memory
        
        Args:
            persist_directory: Directory to store ChromaDB data
        """
        self.client = chromadb.PersistentClient(
            path=persist_directory,
            settings=Settings(
                anonymized_telemetry=False,
                allow_reset=True
            )
        )
        
        # Get or create collection for conversations
        self.collection = self.client.get_or_create_collection(
            name="conversation_history",
            metadata={"description": "Stores conversation Q&A pairs"}
        )
    
    def save_conversation(
        self,
        session_id: str,
        question: str,
        answer: str,
        retrieved_docs: Optional[List[str]] = None
    ) -> str:
        """
        Save a conversation turn to ChromaDB
        
        Args:
            session_id: Unique session identifier
            question: User's question
            answer: Assistant's answer
            retrieved_docs: Optional list of retrieved document snippets
            
        Returns:
            Unique ID for this conversation entry
        """
        conversation_id = str(uuid.uuid4())
        timestamp = datetime.now().isoformat()
        
        # Prepare metadata
        metadata = {
            "session_id": session_id,
            "timestamp": timestamp,
            "question": question[:500],  # Store truncated version in metadata
            "has_docs": bool(retrieved_docs)
        }
        
        # Prepare document text (combines question and answer for semantic search)
        doc_text = f"Q: {question}\nA: {answer}"
        if retrieved_docs:
            doc_text += f"\nSources: {len(retrieved_docs)} documents"
        
        # Add to ChromaDB
        self.collection.add(
            ids=[conversation_id],
            documents=[doc_text],
            metadatas=[metadata]
        )
        
        return conversation_id
    
    def get_conversation_history(
        self,
        session_id: str,
        limit: int = 10
    ) -> List[Dict[str, str]]:
        """
        Retrieve conversation history for a session
        
        Args:
            session_id: Session identifier
            limit: Maximum number of messages to retrieve
            
        Returns:
            List of conversation turns (newest first)
        """
        try:
            results = self.collection.get(
                where={"session_id": session_id},
                limit=limit
            )
            
            if not results["ids"]:
                return []
            
            # Parse conversations from documents
            conversations = []
            for doc, metadata in zip(results["documents"], results["metadatas"]):
                # Parse Q&A from document text
                parts = doc.split("\nA: ", 1)
                question = parts[0].replace("Q: ", "")
                answer = parts[1].split("\nSources:", 1)[0] if len(parts) > 1 else ""
                
                conversations.append({
                    "question": question,
                    "answer": answer,
                    "timestamp": metadata.get("timestamp", "")
                })
            
            # Sort by timestamp (newest first)
            conversations.sort(key=lambda x: x["timestamp"], reverse=True)
            
            return conversations[:limit]
        
        except Exception as e:
            print(f"⚠️ Error retrieving conversation history: {e}")
            return []
    
    def get_session_history(
        self,
        session_id: str,
        format_for_llm: bool = True
    ) -> str:
        """
        Get formatted conversation history for LLM context
        
        Args:
            session_id: Session identifier
            format_for_llm: If True, format as conversation context for LLM
            
        Returns:
            Formatted conversation history string
        """
        conversations = self.get_conversation_history(session_id, limit=5)
        
        if not conversations:
            return ""
        
        if format_for_llm:
            # Format for LLM context (oldest first)
            history_text = "Previous conversation:\n"
            for conv in reversed(conversations):  # Reverse to get chronological order
                history_text += f"User: {conv['question']}\n"
                history_text += f"Assistant: {conv['answer']}\n\n"
            return history_text
        else:
            # Raw format
            return str(conversations)
    
    def clear_history(self, session_id: str) -> bool:
        """
        Clear conversation history for a specific session
        
        Args:
            session_id: Session identifier to clear
            
        Returns:
            True if successful
        """
        try:
            # Get all IDs for this session
            results = self.collection.get(
                where={"session_id": session_id}
            )
            
            if results["ids"]:
                self.collection.delete(ids=results["ids"])
                print(f"✅ Cleared {len(results['ids'])} messages for session {session_id}")
            
            return True
        except Exception as e:
            print(f"⚠️ Error clearing history: {e}")
            return False
    
    def get_all_sessions(self) -> List[str]:
        """Get list of all session IDs"""
        try:
            results = self.collection.get()
            sessions = set()
            
            for metadata in results["metadatas"]:
                if "session_id" in metadata:
                    sessions.add(metadata["session_id"])
            
            return sorted(list(sessions))
        except Exception as e:
            print(f"⚠️ Error getting sessions: {e}")
            return []
    
    def reset_all(self) -> bool:
        """Clear all conversation history (use with caution)"""
        try:
            self.client.delete_collection("conversation_history")
            self.collection = self.client.get_or_create_collection(
                name="conversation_history",
                metadata={"description": "Stores conversation Q&A pairs"}
            )
            print("✅ All conversation history cleared")
            return True
        except Exception as e:
            print(f"⚠️ Error resetting: {e}")
            return False
