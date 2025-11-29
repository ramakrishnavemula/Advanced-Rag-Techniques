"""Streamlit UI for Agentic RAG System with Persistent Memory"""

import streamlit as st
from pathlib import Path
import sys
import time
import uuid

# Add src to path
sys.path.append(str(Path(__file__).parent))

from config import Config
from src.document_ingestion import DocumentProcessor
from src.vectorstore import VectorStore
from rags.Standard_rag import StandardRAG
from rags.cache_rag import CachedRAG, SemanticCache
from rags.autonomous_rag import AutonomousRAG
from rags.corrective_rag import CorrectiveRAG
from src.memory import ConversationMemory

# Page configuration
st.set_page_config(
    page_title="🤖 RAG Search",
    page_icon="🔍",
    layout="centered"
)

# Simple CSS
st.markdown("""
    <style>
    .stButton > button {
        width: 100%;
        background-color: #4CAF50;
        color: white;
        font-weight: bold;
    }
    </style>
""", unsafe_allow_html=True)

def init_session_state():
    """Initialize session state variables"""
    if 'rag_system' not in st.session_state:
        st.session_state.rag_system = None
    if 'initialized' not in st.session_state:
        st.session_state.initialized = False
    if 'session_id' not in st.session_state:
        # Generate unique session ID for this browser session
        st.session_state.session_id = str(uuid.uuid4())
    if 'memory' not in st.session_state:
        st.session_state.memory = ConversationMemory()
    if 'rag_mode' not in st.session_state:
        st.session_state.rag_mode = "Standard RAG"
    if 'cache_stats' not in st.session_state:
        st.session_state.cache_stats = {"hits": 0, "misses": 0}

@st.cache_resource
def initialize_rag(mode: str = "Standard RAG"):
    """Initialize the RAG system (cached)"""
    try:
        # Initialize components
        llm = Config.get_llm()
        doc_processor = DocumentProcessor(
            chunk_size=Config.CHUNK_SIZE,
            chunk_overlap=Config.CHUNK_OVERLAP
        )
        vector_store = VectorStore()
        memory = ConversationMemory()
        
        # Use default URLs
        urls = Config.DEFAULT_URLS
        
        # Process documents
        documents = doc_processor.process_urls(urls)
        
        # Create vector store
        vector_store.create_vectorstore(documents)
        
        # Build graph based on selected mode
        if mode == "Cached RAG":
            cache = SemanticCache()
            graph_builder = CachedRAG(
                retriever=vector_store.get_retriever(),
                llm=llm,
                memory=memory,
                cache=cache,
                vectorstore=vector_store
            )
        elif mode == "Autonomous RAG":
            graph_builder = AutonomousRAG(
                retriever=vector_store.get_retriever(),
                llm=llm,
                memory=memory,
                vectorstore=vector_store
            )
        elif mode == "Corrective RAG":
            graph_builder = CorrectiveRAG(
                retriever=vector_store.get_retriever(),
                llm=llm,
                memory=memory,
                vectorstore=vector_store,
                relevance_threshold=0.5
            )
        else:
            graph_builder = StandardRAG(
                retriever=vector_store.get_retriever(),
                llm=llm,
                memory=memory
            )
        
        graph_builder.build()
        
        return graph_builder, len(documents), memory, mode
    except Exception as e:
        st.error(f"Failed to initialize: {str(e)}")
        return None, 0, None, mode

def main():
    """Main application"""
    init_session_state()
    
    # Title
    st.title("🔍 RAG Document Search")
    
    # RAG Mode Selector
    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown(f"**Session ID:** `{st.session_state.session_id[:8]}...`")
    with col2:
        mode = st.selectbox(
            "RAG Mode:",
            ["Standard RAG", "Cached RAG", "Autonomous RAG", "Corrective RAG"],
            index=["Standard RAG", "Cached RAG", "Autonomous RAG", "Corrective RAG"].index(st.session_state.rag_mode) if st.session_state.rag_mode in ["Standard RAG", "Cached RAG", "Autonomous RAG", "Corrective RAG"] else 0,
            key="mode_selector"
        )
        
        # Reinitialize if mode changed
        if mode != st.session_state.rag_mode:
            st.session_state.rag_mode = mode
            st.session_state.initialized = False
            st.rerun()
    
    # Initialize system
    if not st.session_state.initialized:
        with st.spinner(f"Loading {st.session_state.rag_mode}..."):
            rag_system, num_chunks, memory, active_mode = initialize_rag(st.session_state.rag_mode)
            if rag_system:
                st.session_state.rag_system = rag_system
                st.session_state.memory = memory
                st.session_state.initialized = True
                mode_emoji = "🚀" if active_mode == "Cached RAG" else "📚"
                st.success(f"✅ {mode_emoji} {active_mode} ready! ({num_chunks} document chunks loaded)")
    
    # Sidebar for conversation management
    with st.sidebar:
        st.header("💬 Conversation")
        
        # Show RAG mode badge
        if st.session_state.rag_mode == "Cached RAG":
            st.info("🚀 **Cached RAG Mode** - Faster responses with semantic cache")
        elif st.session_state.rag_mode == "Autonomous RAG":
            st.info("🧠 **Autonomous RAG Mode** - Advanced reasoning pipeline")
        elif st.session_state.rag_mode == "Corrective RAG":
            st.info("🔧 **Corrective RAG Mode** - Document grading with web fallback")
        else:
            st.info("📚 **Standard RAG Mode** - Always fresh answers")
        
        # Show conversation history
        history = st.session_state.memory.get_conversation_history(
            st.session_state.session_id, 
            limit=10
        )
        
        st.metric("Messages", len(history))
        
        # Clear history button
        if st.button("🗑️ Clear History", type="secondary"):
            st.session_state.memory.clear_history(st.session_state.session_id)
            st.rerun()
        
        # New session button
        if st.button("🆕 New Session", type="secondary"):
            st.session_state.session_id = str(uuid.uuid4())
            st.rerun()
        
        # Display history in sidebar
        if history:
            st.markdown("---")
            st.subheader("Recent Messages")
            for i, conv in enumerate(history[:3], 1):
                with st.expander(f"Q{i}: {conv['question'][:30]}..."):
                    st.markdown(f"**Q:** {conv['question']}")
                    st.markdown(f"**A:** {conv['answer'][:200]}...")
    
    st.markdown("---")
    
    # Search interface
    with st.form("search_form"):
        question = st.text_input(
            "Enter your question:",
            placeholder="What would you like to know?"
        )
        submit = st.form_submit_button("🔍 Search")
    
    # Process search
    if submit and question:
        if st.session_state.rag_system:
            with st.spinner("Searching..."):
                start_time = time.time()
                
                # Get answer with conversation context
                result = st.session_state.rag_system.run(
                    question, 
                    session_id=st.session_state.session_id
                )
                
                elapsed_time = time.time() - start_time
                
                # Display answer
                st.markdown("### 💡 Answer")
                st.success(result['answer'])
                
                # Show Autonomous RAG metadata if available
                if st.session_state.rag_mode == "Autonomous RAG" and 'metadata' in result:
                    metadata = result['metadata']
                    
                    # Show metrics in columns
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Reflection Score", 
                                 "✓ PASS" if metadata.get('reflection_score', 0) >= 8 else "✗ FAIL",
                                 delta=f"{metadata.get('reflection_score', 0)}/10")
                    with col2:
                        st.metric("Iterations", metadata.get('iterations', 0))
                    with col3:
                        st.metric("Sub-questions", len(metadata.get('sub_questions', [])))
                
                # Show Corrective RAG metadata if available
                elif st.session_state.rag_mode == "Corrective RAG" and 'metadata' in result:
                    metadata = result['metadata']
                    
                    # Show metrics in columns
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Relevance Score", 
                                 f"{metadata.get('relevance_score', 0):.0%}",
                                 delta="Relevant" if metadata.get('relevance_score', 0) >= 0.5 else "Low")
                    with col2:
                        st.metric("Relevant Docs", metadata.get('relevant_docs_count', 0))
                    with col3:
                        st.metric("Source", "Web" if metadata.get('used_web_search') else "Vector DB")
                    
                    # Show corrective actions in expander
                    if metadata.get('used_web_search'):
                        with st.expander("🔧 Corrective Actions Taken"):
                            st.markdown("**Why Correction Needed:**")
                            st.warning(f"Only {metadata.get('relevant_docs_count', 0)}/{metadata.get('relevant_docs_count', 0) + metadata.get('irrelevant_docs_count', 0)} documents were relevant (threshold: 50%)")
                            
                            if metadata.get('rewritten_query'):
                                st.markdown("**Query Rewritten:**")
                                st.code(metadata.get('rewritten_query'))
                            
                            st.markdown("**Action:** Performed web search for better results")
                    
                    # Show reasoning pipeline in expander
                    if st.session_state.rag_mode == "Autonomous RAG":
                        with st.expander("🧠 Autonomous Reasoning Pipeline"):
                            st.markdown("**Sub-questions Generated:**")
                            for i, sq in enumerate(metadata.get('sub_questions', []), 1):
                                st.markdown(f"{i}. {sq}")
                            
                            st.markdown("\n**Reasoning Steps:**")
                            for i, step in enumerate(metadata.get('reasoning_steps', []), 1):
                                st.markdown(f"→ {step}")
                            
                            st.markdown(f"\n**Reflection Feedback:**")
                            st.info(metadata.get('reflection_feedback', 'N/A'))
                
                # Show retrieved docs in expander
                with st.expander("📄 Source Documents"):
                    for i, doc in enumerate(result['retrieved_docs'], 1):
                        st.text_area(
                            f"Document {i}",
                            doc.page_content[:300] + "...",
                            height=100,
                            disabled=True
                        )
                
                st.caption(f"⏱️ Response time: {elapsed_time:.2f} seconds")
    
    # Show persistent conversation history
    if st.session_state.memory:
        history = st.session_state.memory.get_conversation_history(
            st.session_state.session_id,
            limit=5
        )
        
        if history:
            st.markdown("---")
            st.markdown("### 📜 Conversation History")
            
            for item in reversed(history):
                with st.container():
                    st.markdown(f"**Q:** {item['question']}")
                    st.markdown(f"**A:** {item['answer']}")
                    st.caption(f"🕒 {item['timestamp']}")
                    st.markdown("")

if __name__ == "__main__":
    main()