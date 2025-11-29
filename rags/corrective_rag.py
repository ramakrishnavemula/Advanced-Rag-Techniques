"""Corrective RAG (CRAG) with Document Grading and Query Rewriting

Workflow (based on image):
Question -> Retrieve (Vector DB) -> Grade Documents (LLM) -> 
  If relevant: Answer
  If irrelevant: Re-write Query -> Web Search -> Answer
"""

from langgraph.graph import StateGraph, END
from typing import List, Dict, Literal
from pydantic import BaseModel, Field
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.tools.tavily_search import TavilySearchResults

from src.states import RAGState
from src.memory import ConversationMemory
from src.vectorstore import VectorStore
import os


class CorrectiveState(BaseModel):
    """State for Corrective RAG workflow"""
    question: str
    session_id: str = "default"
    conversation_history: str = ""
    
    # Retrieval
    retrieved_docs: List[Document] = Field(default_factory=list)
    
    # Grading
    relevant_docs: List[Document] = Field(default_factory=list)
    irrelevant_docs: List[Document] = Field(default_factory=list)
    relevance_score: float = 0.0
    
    # Query rewriting
    rewritten_query: str = ""
    
    # Web search
    web_results: List[str] = Field(default_factory=list)
    
    # Answer
    answer: str = ""


class CorrectiveRAG:
    """Corrective RAG with document grading and adaptive retrieval"""
    
    def __init__(
        self, 
        retriever, 
        llm, 
        memory: ConversationMemory = None,
        vectorstore: VectorStore = None,
        relevance_threshold: float = 0.5
    ):
        """
        Initialize Corrective RAG
        
        Args:
            retriever: Document retriever
            llm: Language model
            memory: Conversation memory
            vectorstore: Vector store instance
            relevance_threshold: Minimum ratio of relevant docs (0-1)
        """
        self.retriever = retriever
        self.llm = llm
        self.vectorstore = vectorstore
        self.memory = memory or ConversationMemory()
        self.relevance_threshold = relevance_threshold
        self.graph = None
        
        # Initialize web search if available
        self.web_search = None
        if os.getenv("TAVILY_API_KEY"):
            try:
                self.web_search = TavilySearchResults(max_results=3)
            except Exception as e:
                print(f"⚠️ Web search not available: {e}")
    
    def build(self):
        """Build the Corrective RAG workflow graph"""
        builder = StateGraph(CorrectiveState)
        
        # Add nodes
        builder.add_node("retrieve", self._retrieve_node)
        builder.add_node("grade_documents", self._grade_documents_node)
        builder.add_node("rewrite_query", self._rewrite_query_node)
        builder.add_node("web_search", self._web_search_node)
        builder.add_node("generate_answer", self._generate_answer_node)
        
        # Set entry point
        builder.set_entry_point("retrieve")
        
        # Build the flow
        builder.add_edge("retrieve", "grade_documents")
        
        # Conditional edge after grading
        builder.add_conditional_edges(
            "grade_documents",
            self._decide_next_step,
            {
                "relevant": "generate_answer",
                "irrelevant": "rewrite_query"
            }
        )
        
        builder.add_edge("rewrite_query", "web_search")
        builder.add_edge("web_search", "generate_answer")
        builder.add_edge("generate_answer", END)
        
        self.graph = builder.compile()
        return self.graph
    
    def _retrieve_node(self, state: CorrectiveState) -> Dict:
        """Step 1: Retrieve documents from vector DB"""
        print("📚 Step 1: Retrieve from Vector DB")
        
        docs = self.retriever.invoke(state.question)
        
        print(f"   Retrieved {len(docs)} documents")
        
        return {"retrieved_docs": docs}
    
    def _grade_documents_node(self, state: CorrectiveState) -> Dict:
        """Step 2: Grade retrieved documents for relevance"""
        print("\n📊 Step 2: Grade Documents (LLM)")
        
        relevant_docs = []
        irrelevant_docs = []
        
        # Grade each document
        for i, doc in enumerate(state.retrieved_docs, 1):
            grade = self._grade_document(state.question, doc)
            
            if grade == "relevant":
                relevant_docs.append(doc)
                print(f"   Doc {i}: ✓ RELEVANT")
            else:
                irrelevant_docs.append(doc)
                print(f"   Doc {i}: ✗ IRRELEVANT")
        
        # Calculate relevance score
        total_docs = len(state.retrieved_docs)
        relevance_score = len(relevant_docs) / total_docs if total_docs > 0 else 0.0
        
        print(f"   Relevance Score: {relevance_score:.2%} ({len(relevant_docs)}/{total_docs})")
        
        return {
            "relevant_docs": relevant_docs,
            "irrelevant_docs": irrelevant_docs,
            "relevance_score": relevance_score
        }
    
    def _grade_document(self, question: str, doc: Document) -> Literal["relevant", "irrelevant"]:
        """Grade a single document using LLM"""
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a document grader. Evaluate if the document is relevant to the question.

Respond with ONLY one word:
- "relevant" - if the document contains information that helps answer the question
- "irrelevant" - if the document is off-topic or doesn't help answer the question

Be strict - only mark as relevant if it actually helps."""),
            ("user", """Question: {question}

Document:
{document}

Grade:""")
        ])
        
        response = self.llm.invoke(prompt.format_messages(
            question=question,
            document=doc.page_content[:1000]  # Limit for token efficiency
        ))
        
        grade = response.content.strip().lower()
        return "relevant" if "relevant" in grade else "irrelevant"
    
    def _decide_next_step(self, state: CorrectiveState) -> Literal["relevant", "irrelevant"]:
        """Decide whether to use retrieved docs or search web"""
        
        if state.relevance_score >= self.relevance_threshold:
            print(f"   → Routing to: GENERATE ANSWER (sufficient relevant docs)")
            return "relevant"
        else:
            print(f"   → Routing to: REWRITE QUERY (insufficient relevant docs)")
            return "irrelevant"
    
    def _rewrite_query_node(self, state: CorrectiveState) -> Dict:
        """Step 3: Rewrite query for better web search"""
        print("\n✍️ Step 3: Re-write Query (Corrective Action)")
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a query rewriter. The original query didn't retrieve good results from the vector database.
Rewrite it to be more effective for web search:
- Make it more specific and detailed
- Add key terms that would appear in relevant web pages
- Keep it as a question or search query
- Don't add extra explanation, just return the rewritten query"""),
            ("user", """Original Question: {question}

Documents retrieved were not relevant. Rewrite the query for better web search:""")
        ])
        
        response = self.llm.invoke(prompt.format_messages(question=state.question))
        rewritten_query = response.content.strip()
        
        print(f"   Original: {state.question}")
        print(f"   Rewritten: {rewritten_query}")
        
        return {"rewritten_query": rewritten_query}
    
    def _web_search_node(self, state: CorrectiveState) -> Dict:
        """Step 4: Perform web search with rewritten query"""
        print("\n🌐 Step 4: Web Search")
        
        web_results = []
        
        if self.web_search:
            try:
                query = state.rewritten_query or state.question
                print(f"   Searching web for: {query}")
                
                results = self.web_search.invoke({"query": query})
                
                # Parse results (format depends on Tavily response)
                if isinstance(results, list):
                    web_results = [str(r) for r in results]
                elif isinstance(results, str):
                    web_results = [results]
                else:
                    web_results = [str(results)]
                
                print(f"   Retrieved {len(web_results)} web results")
                
            except Exception as e:
                print(f"   ⚠️ Web search error: {e}")
                web_results = ["Web search unavailable"]
        else:
            print("   ⚠️ Web search not configured (TAVILY_API_KEY missing)")
            web_results = ["Web search not available - no Tavily API key"]
        
        return {"web_results": web_results}
    
    def _generate_answer_node(self, state: CorrectiveState) -> Dict:
        """Step 5: Generate answer from relevant docs or web results"""
        print("\n💬 Step 5: Generate Answer")
        
        # Prepare context
        if state.relevance_score >= self.relevance_threshold:
            # Use relevant vector DB documents
            print(f"   Using {len(state.relevant_docs)} relevant documents from vector DB")
            context = "\n\n".join([
                f"Document {i+1}:\n{doc.page_content[:500]}"
                for i, doc in enumerate(state.relevant_docs[:5])
            ])
            source = "vector database"
        else:
            # Use web search results
            print(f"   Using {len(state.web_results)} web search results")
            context = "\n\n".join([
                f"Web Result {i+1}:\n{result[:500]}"
                for i, result in enumerate(state.web_results[:5])
            ])
            source = "web search"
        
        # Add conversation history
        full_context = state.conversation_history + "\n\n" if state.conversation_history else ""
        full_context += f"Current question: {state.question}\n\nContext from {source}:\n{context}"
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a helpful assistant. Answer the question using the provided context.
If using web results, cite that the information comes from web sources.
Be clear, accurate, and comprehensive."""),
            ("user", "{context}\n\nProvide a detailed answer:")
        ])
        
        response = self.llm.invoke(prompt.format_messages(context=full_context))
        answer = response.content
        
        print(f"   Generated answer ({len(answer)} chars)")
        
        return {"answer": answer}
    
    def run(self, question: str, session_id: str = "default"):
        """
        Run the Corrective RAG workflow
        
        Args:
            question: User query
            session_id: Session identifier for conversation memory
            
        Returns:
            Result with answer and metadata
        """
        if self.graph is None:
            raise ValueError("Graph not built. Call build() first.")
        
        print(f"\n{'='*80}")
        print(f"🔧 Starting Corrective RAG (CRAG) Pipeline")
        print(f"{'='*80}\n")
        
        # Load conversation history
        conversation_history = self.memory.get_session_history(session_id, format_for_llm=True)
        
        initial_state = CorrectiveState(
            question=question,
            session_id=session_id,
            conversation_history=conversation_history
        )
        
        result = self.graph.invoke(initial_state)
        
        # Combine relevant docs and convert web results to documents
        all_docs = result.get('relevant_docs', [])
        for web_result in result.get('web_results', []):
            all_docs.append(Document(page_content=web_result, metadata={"source": "web"}))
        
        # Save to memory
        self.memory.save_conversation(
            session_id=session_id,
            question=question,
            answer=result['answer'],
            retrieved_docs=[doc.page_content[:200] for doc in all_docs]
        )
        
        print(f"\n{'='*80}")
        print(f"✅ Corrective RAG Pipeline Completed")
        print(f"   Relevance Score: {result.get('relevance_score', 0):.2%}")
        print(f"   Source: {'Vector DB' if result.get('relevance_score', 0) >= self.relevance_threshold else 'Web Search'}")
        print(f"{'='*80}\n")
        
        # Return in compatible format
        return {
            "question": question,
            "answer": result['answer'],
            "retrieved_docs": all_docs,
            "session_id": session_id,
            "conversation_history": conversation_history,
            "metadata": {
                "relevance_score": result.get('relevance_score', 0),
                "relevant_docs_count": len(result.get('relevant_docs', [])),
                "irrelevant_docs_count": len(result.get('irrelevant_docs', [])),
                "used_web_search": result.get('relevance_score', 1.0) < self.relevance_threshold,
                "rewritten_query": result.get('rewritten_query', '')
            }
        }
