from langgraph.graph import StateGraph, END
from src.states import RAGState
from src.nodes.reAct import RAGNodes
from src.memory import ConversationMemory

class StandardRAG:
    def __init__(self, retriever, llm, memory: ConversationMemory = None):
        self.retriever = retriever
        self.llm = llm
        self.nodes = RAGNodes(retriever, llm)
        self.graph = None
        self.memory = memory or ConversationMemory()

    def build(self):
        """Build the RAG workflow graph"""
        builder = StateGraph(RAGState)

        # Add nodes
        builder.add_node("retriever", self.nodes.retrieve_docs)
        builder.add_node("responder", self.nodes.generate_answer)

        # Set entry point
        builder.set_entry_point("retriever")

        # Add edges
        builder.add_edge("retriever", "responder")
        builder.add_edge("responder", END)

        # Compile graph
        self.graph = builder.compile()
        return self.graph
    
    def run(self, question: str, session_id: str = "default"):
        """Run the RAG workflow with conversation memory"""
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
        
        # Save conversation to memory
        self.memory.save_conversation(
            session_id=session_id,
            question=question,
            answer=result['answer'],
            retrieved_docs=[doc.page_content[:200] for doc in result.get('retrieved_docs', [])]
        )
        
        return result
