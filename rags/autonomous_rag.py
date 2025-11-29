"""Autonomous RAG with Advanced Reasoning Pipeline

Query Flow:
Query -> Query Planning & Decomposition -> Chain of Thoughts -> ReAct -> 
Iterative Retrieval -> Answer Synthesis -> Self Reflection -> End/Iterate
"""

from langgraph.graph import StateGraph, END
from typing import List, Dict, Literal
from pydantic import BaseModel, Field
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate

from src.states import RAGState
from src.nodes.reAct import RAGNodes
from src.memory import ConversationMemory
from src.vectorstore import VectorStore


class AutonomousState(BaseModel):
    """Enhanced state for autonomous RAG workflow"""
    question: str
    session_id: str = "default"
    conversation_history: str = ""
    
    # Query decomposition
    sub_questions: List[str] = Field(default_factory=list)
    
    # Chain of thoughts
    reasoning_steps: List[str] = Field(default_factory=list)
    
    # Retrieval
    retrieved_docs: List[Document] = Field(default_factory=list)
    retrieval_iteration: int = 0
    
    # Answer synthesis
    draft_answer: str = ""
    answer: str = ""
    
    # Self reflection
    reflection_score: float = 0.0
    reflection_feedback: str = ""
    needs_refinement: bool = False
    max_iterations: int = 3


class AutonomousRAG:
    """Advanced autonomous RAG with multi-stage reasoning"""
    
    def __init__(
        self, 
        retriever, 
        llm, 
        memory: ConversationMemory = None,
        vectorstore: VectorStore = None
    ):
        self.retriever = retriever
        self.llm = llm
        self.vectorstore = vectorstore
        self.react_nodes = RAGNodes(retriever, llm)
        self.memory = memory or ConversationMemory()
        self.graph = None
    
    def build(self):
        """Build the autonomous RAG workflow graph"""
        builder = StateGraph(AutonomousState)
        
        # Add all nodes in the pipeline
        builder.add_node("query_planning", self._query_planning)
        builder.add_node("chain_of_thoughts", self._chain_of_thoughts)
        builder.add_node("react_agent", self._react_agent)
        builder.add_node("iterative_retrieval", self._iterative_retrieval)
        builder.add_node("answer_synthesis", self._answer_synthesis)
        builder.add_node("self_reflection", self._self_reflection)
        
        # Set entry point
        builder.set_entry_point("query_planning")
        
        # Build the pipeline
        builder.add_edge("query_planning", "chain_of_thoughts")
        builder.add_edge("chain_of_thoughts", "react_agent")
        builder.add_edge("react_agent", "iterative_retrieval")
        builder.add_edge("iterative_retrieval", "answer_synthesis")
        builder.add_edge("answer_synthesis", "self_reflection")
        
        # Conditional edge from reflection
        builder.add_conditional_edges(
            "self_reflection",
            self._should_iterate,
            {
                "refine": "iterative_retrieval",
                "end": END
            }
        )
        
        self.graph = builder.compile()
        return self.graph
    
    def _query_planning(self, state: AutonomousState) -> Dict:
        """Step 1: Decompose complex query into sub-questions"""
        print("🧩 Step 1: Query Planning & Decomposition")
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a query planner. Break down complex questions into 2-4 focused sub-questions.
Each sub-question should be self-contained and help answer the main question.
Return ONLY the sub-questions, one per line, numbered."""),
            ("user", "Main question: {question}")
        ])
        
        response = self.llm.invoke(prompt.format_messages(question=state.question))
        
        # Parse sub-questions
        sub_questions = [
            line.strip() 
            for line in response.content.split("\n") 
            if line.strip() and any(c.isdigit() for c in line[:3])
        ]
        
        # Fallback if parsing fails
        if not sub_questions:
            sub_questions = [state.question]
        
        print(f"   Generated {len(sub_questions)} sub-questions")
        for i, sq in enumerate(sub_questions, 1):
            print(f"   {i}. {sq}")
        
        return {"sub_questions": sub_questions}
    
    def _chain_of_thoughts(self, state: AutonomousState) -> Dict:
        """Step 2: Generate reasoning steps for solving the query"""
        print("\n💭 Step 2: Chain of Thoughts Reasoning")
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a logical reasoner. Create a step-by-step thinking process to answer the question.
Focus on: What information is needed? What order to process it? How to combine insights?
Return 3-5 concise reasoning steps, numbered."""),
            ("user", "Question: {question}\nSub-questions: {sub_questions}")
        ])
        
        response = self.llm.invoke(prompt.format_messages(
            question=state.question,
            sub_questions="\n".join(state.sub_questions)
        ))
        
        reasoning_steps = [
            line.strip() 
            for line in response.content.split("\n") 
            if line.strip() and any(c.isdigit() for c in line[:3])
        ]
        
        print(f"   Generated {len(reasoning_steps)} reasoning steps")
        for step in reasoning_steps:
            print(f"   → {step}")
        
        return {"reasoning_steps": reasoning_steps}
    
    def _react_agent(self, state: AutonomousState) -> Dict:
        """Step 3: Use ReAct agent for tool-based reasoning"""
        print("\n🤖 Step 3: ReAct Agent (Reasoning + Acting)")
        
        # Build enhanced context
        context = f"""Main Question: {state.question}

Sub-questions to address:
{chr(10).join(f'{i}. {sq}' for i, sq in enumerate(state.sub_questions, 1))}

Reasoning approach:
{chr(10).join(state.reasoning_steps)}

{state.conversation_history}"""
        
        # Use ReAct agent
        rag_state = RAGState(
            question=context,
            session_id=state.session_id,
            conversation_history=state.conversation_history,
            retrieved_docs=[],
            answer=""
        )
        
        result = self.react_nodes.generate_answer(rag_state)
        
        print(f"   ReAct agent completed reasoning")
        
        return {
            "retrieved_docs": result.retrieved_docs,
            "draft_answer": result.answer
        }
    
    def _iterative_retrieval(self, state: AutonomousState) -> Dict:
        """Step 4: Perform iterative retrieval for each sub-question"""
        print(f"\n🔍 Step 4: Iterative Retrieval (Iteration {state.retrieval_iteration + 1})")
        
        all_docs = list(state.retrieved_docs)  # Start with existing docs
        
        # Retrieve for each sub-question
        for i, sub_q in enumerate(state.sub_questions, 1):
            print(f"   Retrieving for sub-question {i}: {sub_q[:50]}...")
            docs = self.retriever.invoke(sub_q)
            all_docs.extend(docs)
        
        # Deduplicate by content
        unique_docs = []
        seen_content = set()
        for doc in all_docs:
            content_hash = hash(doc.page_content[:200])
            if content_hash not in seen_content:
                seen_content.add(content_hash)
                unique_docs.append(doc)
        
        print(f"   Retrieved {len(unique_docs)} unique documents")
        
        return {
            "retrieved_docs": unique_docs,
            "retrieval_iteration": state.retrieval_iteration + 1
        }
    
    def _answer_synthesis(self, state: AutonomousState) -> Dict:
        """Step 5: Synthesize comprehensive answer from all gathered information"""
        print("\n✍️ Step 5: Answer Synthesis")
        
        # Prepare context from retrieved documents
        doc_context = "\n\n".join([
            f"Document {i+1}:\n{doc.page_content[:500]}"
            for i, doc in enumerate(state.retrieved_docs[:10])
        ])
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are an expert answer synthesizer. Create a comprehensive, accurate answer using:
1. The reasoning steps provided
2. The draft answer from ReAct agent
3. The retrieved documents

Your answer should be:
- Well-structured and clear
- Grounded in the provided documents
- Address all sub-questions
- Include specific details and examples"""),
            ("user", """Main Question: {question}

Sub-questions:
{sub_questions}

Reasoning Steps:
{reasoning_steps}

Draft Answer from ReAct:
{draft_answer}

Retrieved Documents:
{documents}

Provide a comprehensive final answer:""")
        ])
        
        response = self.llm.invoke(prompt.format_messages(
            question=state.question,
            sub_questions="\n".join(state.sub_questions),
            reasoning_steps="\n".join(state.reasoning_steps),
            draft_answer=state.draft_answer,
            documents=doc_context
        ))
        
        answer = response.content
        print(f"   Synthesized answer ({len(answer)} chars)")
        
        return {"answer": answer}
    
    def _self_reflection(self, state: AutonomousState) -> Dict:
        """Step 6: Reflect on answer quality with binary scoring"""
        print("\n🪞 Step 6: Self Reflection (Binary Scoring)")
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a critical evaluator using binary scoring. Evaluate if the answer is acceptable.

Binary Evaluation Criteria:
✓ PASS (1) if ALL of these are satisfied:
  - Addresses the main question completely
  - Grounded in provided documents (no hallucinations)
  - Clear and coherent structure
  - Includes specific evidence/details

✗ FAIL (0) if ANY of these apply:
  - Missing key information
  - Contains unsupported claims
  - Unclear or confusing
  - Doesn't actually answer the question

Respond ONLY in this format:
BINARY_SCORE: 0 or 1
REASONING: Brief explanation of the score
MISSING: What's missing if score is 0 (or "N/A" if score is 1)"""),
            ("user", """Question: {question}

Answer to evaluate:
{answer}

Available context: {num_docs} documents

Evaluate:""")
        ])
        
        response = self.llm.invoke(prompt.format_messages(
            question=state.question,
            answer=state.answer,
            num_docs=len(state.retrieved_docs)
        ))
        
        # Parse binary reflection
        reflection_text = response.content
        binary_score = 0  # Default to fail-safe
        feedback = "No evaluation provided"
        missing_info = ""
        
        for line in reflection_text.split("\n"):
            line = line.strip()
            if line.startswith("BINARY_SCORE:"):
                try:
                    score_text = line.split(":")[1].strip()
                    binary_score = 1 if "1" in score_text else 0
                except:
                    pass
            elif line.startswith("REASONING:"):
                feedback = line.split(":", 1)[1].strip()
            elif line.startswith("MISSING:"):
                missing_info = line.split(":", 1)[1].strip()
        
        # Convert binary score to 0-10 scale for compatibility
        score = 10.0 if binary_score == 1 else 3.0
        
        # Decide if refinement needed
        needs_refinement = (binary_score == 0 and state.retrieval_iteration < state.max_iterations)
        
        print(f"   Binary Score: {'✓ PASS (1)' if binary_score == 1 else '✗ FAIL (0)'}")
        print(f"   Reasoning: {feedback[:100]}...")
        if missing_info and missing_info != "N/A":
            print(f"   Missing: {missing_info[:100]}...")
        print(f"   Needs refinement: {needs_refinement}")
        
        return {
            "reflection_score": score,
            "reflection_feedback": f"Binary: {'PASS' if binary_score == 1 else 'FAIL'} | {feedback}",
            "needs_refinement": needs_refinement
        }
    
    def _should_iterate(self, state: AutonomousState) -> Literal["refine", "end"]:
        """Decide whether to refine or finish"""
        if state.needs_refinement and state.retrieval_iteration < state.max_iterations:
            print("   → Routing to: REFINE (iterative retrieval)")
            return "refine"
        else:
            print("   → Routing to: END")
            return "end"
    
    def run(self, question: str, session_id: str = "default", max_iterations: int = 3):
        """
        Run the autonomous RAG workflow
        
        Args:
            question: User query
            session_id: Session identifier
            max_iterations: Maximum refinement iterations
            
        Returns:
            Final result with answer and metadata
        """
        if self.graph is None:
            raise ValueError("Graph not built. Call build() first.")
        
        print(f"\n{'='*80}")
        print(f"🚀 Starting Autonomous RAG Pipeline")
        print(f"{'='*80}\n")
        
        # Load conversation history
        conversation_history = self.memory.get_session_history(session_id, format_for_llm=True)
        
        initial_state = AutonomousState(
            question=question,
            session_id=session_id,
            conversation_history=conversation_history,
            max_iterations=max_iterations
        )
        
        result = self.graph.invoke(initial_state)
        
        # Save to memory
        self.memory.save_conversation(
            session_id=session_id,
            question=question,
            answer=result['answer'],
            retrieved_docs=[doc.page_content[:200] for doc in result.get('retrieved_docs', [])]
        )
        
        print(f"\n{'='*80}")
        print(f"✅ Autonomous RAG Pipeline Completed")
        print(f"   Final Score: {result.get('reflection_score', 0)}/10")
        print(f"   Iterations: {result.get('retrieval_iteration', 0)}")
        print(f"{'='*80}\n")
        
        # Return in RAGState format for compatibility
        return {
            "question": question,
            "answer": result['answer'],
            "retrieved_docs": result.get('retrieved_docs', []),
            "session_id": session_id,
            "conversation_history": conversation_history,
            "metadata": {
                "sub_questions": result.get('sub_questions', []),
                "reasoning_steps": result.get('reasoning_steps', []),
                "reflection_score": result.get('reflection_score', 0),
                "reflection_feedback": result.get('reflection_feedback', ''),
                "iterations": result.get('retrieval_iteration', 0)
            }
        }
