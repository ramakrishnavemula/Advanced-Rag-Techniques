"""LangGraph nodes for RAG workflow with ReAct Agent implementation"""

import os
from typing import List
from typing_extensions import Annotated
from typing import Sequence, TypedDict
from langchain_core.documents import Document
from langchain_core.tools import Tool
from langchain_core.messages import HumanMessage, ToolMessage, BaseMessage
from langchain_core.runnables import RunnableConfig
from langchain_community.utilities import WikipediaAPIWrapper, ArxivAPIWrapper
from langchain_community.tools import WikipediaQueryRun, ArxivQueryRun
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages

from src.states import RAGState


class AgentState(TypedDict):
    """State object for ReAct agent workflow"""
    messages: Annotated[Sequence[BaseMessage], add_messages]
    number_of_steps: int


class RAGNodes:
    """Contains node functions for RAG workflow with integrated ReAct agent"""

    def __init__(self, retriever, llm):
        self.retriever = retriever
        self.llm = llm
        self._agent = None  # lazy-init agent
        self._tools_by_name = {}

    def retrieve_docs(self, state: RAGState) -> RAGState:
        """Classic retriever node - fetch relevant documents"""
        docs = self.retriever.invoke(state.question)
        return RAGState(
            question=state.question,
            retrieved_docs=docs
        )

    def _build_tools(self) -> List[Tool]:
        """Build comprehensive tool suite: retriever + wikipedia + arxiv (tavily optional)"""

        def retriever_tool_fn(query: str) -> str:
            """Custom retriever tool that fetches from indexed corpus"""
            docs: List[Document] = self.retriever.invoke(query)
            if not docs:
                return "No documents found in the indexed corpus."
            
            return "\n\n".join([
                f"[{i}] {d.metadata.get('title', d.metadata.get('source', f'doc_{i}'))}\n{d.page_content}"
                for i, d in enumerate(docs[:8], start=1)
            ])

        # Build tools list
        tools = [
            Tool(
                name="retriever",
                description="Fetch passages from the indexed document corpus. Use this first for user-provided documents.",
                func=retriever_tool_fn,
            ),
            WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper(
                top_k_results=3, 
                doc_content_chars_max=4000, 
                lang="en"
            )),
            ArxivQueryRun(api_wrapper=ArxivAPIWrapper(
                top_k_results=3, 
                doc_content_chars_max=4000
            ))
        ]
        
        # Create tool lookup dictionary
        self._tools_by_name = {tool.name: tool for tool in tools}
        return tools

    def _get_messages(self, state: AgentState) -> List[BaseMessage]:
        """Extract messages from state (handles both dict and object)"""
        return state["messages"] if isinstance(state, dict) else state.messages
    
    def _call_tool(self, state: AgentState) -> dict:
        """Tool execution node - processes tool calls from LLM"""
        messages = self._get_messages(state)
        last_message = messages[-1]
        
        if not hasattr(last_message, "tool_calls") or not last_message.tool_calls:
            return {"messages": []}
        
        outputs = []
        for tool_call in last_message.tool_calls:
            tool_name = tool_call["name"]
            args = tool_call["args"]
            print(f" Using tool: {tool_name} | Query: {args}")
            
            try:
                if tool_name in self._tools_by_name:
                    result = self._tools_by_name[tool_name].invoke(args)
                    outputs.append(
                        ToolMessage(
                            content=str(result),
                            name=tool_name,
                            tool_call_id=tool_call["id"],
                        )
                    )
                else:
                    outputs.append(
                        ToolMessage(
                            content=f"Error: Tool '{tool_name}' not found.",
                            name=tool_name,
                            tool_call_id=tool_call["id"],
                        )
                    )
            except Exception as e:
                outputs.append(
                    ToolMessage(
                        content=f"Error executing tool '{tool_name}': {str(e)}",
                        name=tool_name,
                        tool_call_id=tool_call["id"],
                    )
                )
        
        return {"messages": outputs}

    def _call_model(self, state: AgentState, config: RunnableConfig) -> dict:
        """Model reasoning node - LLM decides next action"""
        messages = self._get_messages(state)
        response = self.llm_with_tools.invoke(messages, config)
        return {"messages": [response]}

    def _should_continue(self, state: AgentState) -> str:
        """Conditional edge - decide whether to continue or stop"""
        messages = self._get_messages(state)
        last_message = messages[-1]
        return "continue" if hasattr(last_message, "tool_calls") and last_message.tool_calls else "end"

    def _build_agent(self):
        """Build ReAct agent graph with LangGraph"""
        tools = self._build_tools()
        self.llm_with_tools = self.llm.bind_tools(tools)
        
        workflow = StateGraph(AgentState)
        workflow.add_node("llm", self._call_model)
        workflow.add_node("tools", self._call_tool)
        workflow.set_entry_point("llm")
        workflow.add_conditional_edges("llm", self._should_continue, {"continue": "tools", "end": END})
        workflow.add_edge("tools", "llm")
        
        self._agent = workflow.compile()

    def generate_answer(self, state: RAGState) -> RAGState:
        """Generate answer using ReAct agent with multiple tools and conversation history"""
        if self._agent is None:
            self._build_agent()

        # Build context with conversation history
        context = state.question
        if state.conversation_history:
            context = f"{state.conversation_history}\nCurrent question: {state.question}"

        result = self._agent.invoke({
            "messages": [HumanMessage(content=context)],
            "number_of_steps": 0
        })

        # Extract final answer
        messages = result.get("messages", [])
        answer = messages[-1].content if messages else "Could not generate answer."

        return RAGState(
            question=state.question,
            retrieved_docs=state.retrieved_docs,
            answer=answer,
            session_id=state.session_id,
            conversation_history=state.conversation_history
        )