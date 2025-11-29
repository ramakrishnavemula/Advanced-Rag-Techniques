"""Cached RAG with Semantic Cache using ChromaDB"""

from langgraph.graph import StateGraph, END
from src.states import RAGState
from src.nodes.reAct import RAGNodes
from src.memory import ConversationMemory
from src.vectorstore import VectorStore
import hashlib
import chromadb
from chromadb.config import Settings
from typing import Optional, Dict


class SemanticCache:
    """Semantic cache using ChromaDB for similar query matching"""
    
    def __init__(self, persist_directory: str = "./chroma_cache", similarity_threshold: float = 0.85):
        """
        Initialize semantic cache with ChromaDB
        
        Args:
            persist_directory: Directory to store cache data
            similarity_threshold: Minimum similarity score to consider a cache hit (0-1)
        """
        self.similarity_threshold = similarity_threshold
        self.client = chromadb.PersistentClient(
            path=persist_directory,
            settings=Settings(
                anonymized_telemetry=False,
                allow_reset=True
            )
        )
        
        # Get or create cache collection
        self.collection = self.client.get_or_create_collection(
            name="query_cache",
            metadata={"description": "Semantic cache for RAG queries"}
        )
    
    def _normalize_query(self, query: str) -> str:
        """Normalize query for consistent matching"""
        return query.lower().strip()
    
    def lookup(self, query: str) -> Optional[Dict]:
        """
        Look up similar cached queries
        
        Args:
            query: User query
            
        Returns:
            Cached result if found, None otherwise
        """
        normalized_query = self._normalize_query(query)
        
        try:
            # Search for similar queries
            results = self.collection.query(
                query_texts=[normalized_query],
                n_results=1
            )
            
            if results["ids"] and len(results["ids"][0]) > 0:
                # Check similarity (ChromaDB returns distance, lower is better)
                distance = results["distances"][0][0]
                similarity = 1 - distance  # Convert distance to similarity
                
                if similarity >= self.similarity_threshold:
                    # Cache hit!
                    cached_data = results["metadatas"][0][0]
                    print(f"✅ Cache HIT! Similarity: {similarity:.2f}")
                    return {
                        "answer": cached_data.get("answer"),
                        "query": cached_data.get("original_query"),
                        "similarity": similarity
                    }
            
            print(f"❌ Cache MISS - Generating new answer")
            return None
            
        except Exception as e:
            print(f"⚠️ Cache lookup error: {e}")
            return None
    
    def write(self, query: str, answer: str, retrieved_docs: list = None):
        """
        Write query-answer pair to cache
        
        Args:
            query: User query
            answer: Generated answer
            retrieved_docs: Optional list of retrieved documents
        """
        normalized_query = self._normalize_query(query)
        cache_id = hashlib.md5(normalized_query.encode()).hexdigest()
        
        try:
            metadata = {
                "original_query": query,
                "answer": answer[:1000],  # Store truncated answer in metadata
                "has_docs": bool(retrieved_docs)
            }
            
            # Add to cache
            self.collection.upsert(
                ids=[cache_id],
                documents=[normalized_query],
                metadatas=[metadata]
            )
            print(f"💾 Cached query: '{query[:50]}...'")
            
        except Exception as e:
            print(f"⚠️ Cache write error: {e}")


class CachedRAG:
    """RAG with semantic caching and conversation memory"""
    
    def __init__(
        self, 
        retriever, 
        llm, 
        memory: ConversationMemory = None,
        cache: SemanticCache = None,
        vectorstore: VectorStore = None
    ):
        """
        Initialize Cached RAG system
        
        Args:
            retriever: Document retriever
            llm: Language model
            memory: Conversation memory (optional)
            cache: Semantic cache (optional)
            vectorstore: Vector store instance (optional)
        """
        self.retriever = retriever
        self.llm = llm
        self.vectorstore = vectorstore
        self.nodes = RAGNodes(retriever, llm)
        self.graph = None
        self.memory = memory or ConversationMemory()
        self.cache = cache or SemanticCache()
    
    def build(self):
        """Build the RAG workflow graph with caching"""
        builder = StateGraph(RAGState)
        
        # Add nodes
        builder.add_node("normalize_query", self._normalize_query_node)
        builder.add_node("semantic_cache_lookup", self._cache_lookup_node)
        builder.add_node("retrieve", self.nodes.retrieve_docs)
        builder.add_node("generate", self.nodes.generate_answer)
        builder.add_node("cache_write", self._cache_write_node)
        builder.add_node("respond_from_cache", self._respond_from_cache_node)
        
        # Set entry point
        builder.set_entry_point("normalize_query")
        
        # Add edges
        builder.add_edge("normalize_query", "semantic_cache_lookup")
        
        # Conditional edge from cache lookup
        builder.add_conditional_edges(
            "semantic_cache_lookup",
            self._should_use_cache,
            {
                "cache_hit": "respond_from_cache",
                "cache_miss": "retrieve"
            }
        )
        
        builder.add_edge("retrieve", "generate")
        builder.add_edge("generate", "cache_write")
        builder.add_edge("cache_write", END)
        builder.add_edge("respond_from_cache", END)
        
        # Compile graph
        self.graph = builder.compile()
        return self.graph
    
    def _normalize_query_node(self, state: RAGState) -> RAGState:
        """Normalize query (first step)"""
        # Just pass through - normalization happens in cache lookup
        return state
    
    def _cache_lookup_node(self, state: RAGState) -> RAGState:
        """Look up query in semantic cache"""
        cached_result = self.cache.lookup(state.question)
        
        if cached_result:
            # Store cached answer in state for later use
            state.answer = cached_result["answer"]
        
        return state
    
    def _should_use_cache(self, state: RAGState) -> str:
        """Decide whether to use cache or generate new answer"""
        if state.answer:  # Cache hit
            return "cache_hit"
        return "cache_miss"
    
    def _respond_from_cache_node(self, state: RAGState) -> RAGState:
        """Return cached response"""
        print("🚀 Returning cached response (FAST)")
        return state
    
    def _cache_write_node(self, state: RAGState) -> RAGState:
        """Write generated answer to cache"""
        self.cache.write(
            query=state.question,
            answer=state.answer,
            retrieved_docs=state.retrieved_docs
        )
        return state
    
    def run(self, question: str, session_id: str = "default"):
        """
        Run the cached RAG workflow
        
        Args:
            question: User query
            session_id: Session identifier for conversation memory
            
        Returns:
            Result with answer and metadata
        """
        if self.graph is None:
            raise ValueError("Graph not built. Call build() first.")
        
        # Load conversation history
        conversation_history = self.memory.get_session_history(session_id, format_for_llm=True)
        
        initial_state = RAGState(
            question=question,
            retrieved_docs=[],
            answer="",
            session_id=session_id,
            conversation_history=conversation_history
        )
        
        result = self.graph.invoke(initial_state)
        
        # Save conversation to memory (only if not from cache)
        if result.get('answer'):
            self.memory.save_conversation(
                session_id=session_id,
                question=question,
                answer=result['answer'],
                retrieved_docs=[doc.page_content[:200] for doc in result.get('retrieved_docs', [])]
            )
        
        return result
