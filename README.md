# 🚀 Advanced RAG Techniques

A comprehensive implementation of multiple Retrieval-Augmented Generation (RAG) techniques with a user-friendly Streamlit interface.

## 📋 Overview

This project implements **4 different RAG approaches**, each optimized for specific use cases. All modes include persistent conversation memory powered by ChromaDB.

---

## 🎯 RAG Modes

### 1. 📚 Standard RAG
**The Classic Approach**

Simple and straightforward retrieval + generation pipeline.

**How it works:**
- Retrieves relevant documents from vector database
- Passes them to LLM for answer generation
- Always generates fresh answers

**Best for:**
- General Q&A
- When you need consistent, reliable responses
- Simple use cases without complex requirements

**Pros:**
- Fast and simple
- Predictable behavior
- Works well for most queries

**Cons:**
- No optimization for repeated queries
- No quality validation

---

### 2. 🚀 Cached RAG
**Smart Caching for Speed**

Uses semantic similarity to cache and reuse previous answers.

**How it works:**
1. Checks if a similar question was asked before (semantic matching)
2. If cache hit (>85% similarity): Returns cached answer instantly
3. If cache miss: Generates new answer and stores in cache

**Best for:**
- Applications with repeated or similar questions
- Reducing LLM API costs
- Improving response time for common queries

**Pros:**
- Instant responses for cached queries
- Significant cost savings
- Semantic matching (not just exact string match)

**Cons:**
- Cached answers may become outdated
- Requires cache management

---

### 3. 🧠 Autonomous RAG
**Advanced Reasoning Pipeline**

Multi-step reasoning process with self-reflection and iterative refinement.

**How it works:**
1. **Query Planning**: Breaks complex questions into sub-questions
2. **Chain of Thoughts**: Creates step-by-step reasoning plan
3. **ReAct Agent**: Uses tools (Wikipedia, Arxiv, retriever) to gather info
4. **Iterative Retrieval**: Fetches documents for each sub-question
5. **Answer Synthesis**: Combines all information into comprehensive answer
6. **Self-Reflection**: Binary scoring (PASS/FAIL) with refinement loop

**Best for:**
- Complex, multi-faceted questions
- Research and analysis tasks
- When answer quality is critical

**Pros:**
- Handles complex queries excellently
- Transparent reasoning process
- Self-correcting with quality validation
- Uses multiple information sources

**Cons:**
- Slower than other modes
- Higher LLM API costs
- May be overkill for simple questions

**Unique Features:**
- Binary reflection scoring (✓ PASS / ✗ FAIL)
- Up to 3 refinement iterations
- Full reasoning pipeline visibility in UI

---

### 4. 🔧 Corrective RAG (CRAG)
**Adaptive Retrieval with Fallback**

Evaluates document quality and automatically corrects with web search if needed.

**How it works:**
1. **Retrieve**: Gets documents from vector database
2. **Grade**: LLM evaluates each document as "relevant" or "irrelevant"
3. **Decision**: 
   - If ≥50% docs relevant → Generate answer from vector DB
   - If <50% docs relevant → Corrective action:
     - Rewrites query for better results
     - Searches the web (Tavily API)
     - Generates answer from web results

**Best for:**
- Queries outside your document corpus
- When vector DB might not have good answers
- Applications needing external knowledge

**Pros:**
- Adaptive and self-correcting
- Accesses fresh web information
- Quality-aware retrieval
- Works even when local docs insufficient

**Cons:**
- Requires web search API (Tavily)
- Slower when correction needed
- Document grading adds LLM calls

**Unique Features:**
- Per-document relevance grading
- Automatic query rewriting
- Web search fallback
- Shows corrective actions in UI

---

## 🛠️ Tech Stack

- **LangChain** - LLM framework
- **LangGraph** - Workflow orchestration
- **OpenAI GPT-4** - Language model
- **FAISS** - Vector similarity search
- **ChromaDB** - Persistent memory and caching
- **Streamlit** - Web interface
- **Tavily** - Web search (optional, for Corrective RAG)

---

## 📦 Installation

### Prerequisites
- Python 3.11+
- OpenAI API key
- (Optional) Tavily API key for Corrective RAG

### Setup

1. **Clone the repository**
```bash
git clone https://github.com/ramakrishnavemula/Advanced-Rag-Techniques.git
cd Advanced-Rag-Techniques
```

2. **Create virtual environment**
```bash
python -m venv .venv
.venv\Scripts\activate  # Windows
# or
source .venv/bin/activate  # Linux/Mac
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Set up environment variables**

Create a `.env` file:
```env
OPENAI_API_KEY=your_openai_api_key_here
TAVILY_API_KEY=your_tavily_api_key_here  # Optional
```

5. **Run the application**
```bash
streamlit run app.py
```

Access the app at: http://localhost:8501

---

## 🎮 Usage

1. **Select RAG Mode** from dropdown (top-right)
2. **Enter your question** in the search box
3. **View results:**
   - Answer with source documents
   - Metadata (iterations, scores, reasoning)
   - Conversation history

### Sidebar Features
- **Session Management**: New session or clear history
- **Conversation History**: View recent messages
- **Mode Indicators**: Shows active RAG mode

---

## 📊 Feature Comparison

| Feature | Standard | Cached | Autonomous | Corrective |
|---------|----------|--------|------------|------------|
| Speed | Fast | Instant (cached) | Slow | Medium |
| Cost | Low | Very Low | High | Medium |
| Quality | Good | Good | Excellent | Very Good |
| Complex Queries | Limited | Limited | Excellent | Good |
| Web Access | ❌ | ❌ | ❌ | ✅ |
| Self-Correction | ❌ | ❌ | ✅ | ✅ |
| Caching | ❌ | ✅ | ❌ | ❌ |
| Reasoning Pipeline | ❌ | ❌ | ✅ | ❌ |

---

## 📁 Project Structure

```
Advanced-Rag-Techniques/
├── app.py                      # Streamlit UI
├── config.py                   # Configuration
├── requirements.txt            # Dependencies
├── .env                        # Environment variables (not in repo)
├── data/
│   └── url.txt                # Default document URLs
├── src/
│   ├── document_ingestion.py  # Document processing
│   ├── vectorstore.py         # FAISS vector store
│   ├── memory.py              # ChromaDB conversation memory
│   ├── states.py              # State definitions
│   └── nodes/
│       ├── reAct.py           # ReAct agent implementation
│       └── basic_node.py      # Basic RAG nodes
└── rags/
    ├── Standard_rag.py        # Standard RAG
    ├── cache_rag.py           # Cached RAG
    ├── autonomous_rag.py      # Autonomous RAG
    └── corrective_rag.py      # Corrective RAG
```

---

## 🎯 When to Use Each Mode

### Use **Standard RAG** when:
- You need simple, reliable answers
- Speed is important
- Questions are straightforward

### Use **Cached RAG** when:
- Users ask similar questions repeatedly
- Cost optimization is important
- Instant responses are needed

### Use **Autonomous RAG** when:
- Questions are complex or multi-faceted
- You need transparent reasoning
- Quality is more important than speed
- Research and analysis tasks

### Use **Corrective RAG** when:
- Your document corpus might be incomplete
- Questions may require external knowledge
- You want adaptive, self-correcting behavior
- Web access adds value

---

## 🔧 Configuration

Edit `config.py` to customize:
- LLM model (default: gpt-4o)
- Chunk size and overlap
- Default document URLs
- Embedding model

---

## 🚀 Advanced Features

### Persistent Conversation Memory
All modes maintain conversation context using ChromaDB:
- Conversations persist across sessions
- Session-based isolation
- Clear history or start new session anytime

### Binary Scoring (Autonomous RAG)
- ✓ PASS (1): Answer accepted, pipeline ends
- ✗ FAIL (0): Triggers iterative refinement
- Up to 3 refinement iterations

### Document Grading (Corrective RAG)
- Per-document relevance evaluation
- 50% relevance threshold
- Automatic web fallback

---

## 📝 Example Use Cases

**Standard RAG:**
- "What is the transformer architecture?"
- "Explain attention mechanism"

**Cached RAG:**
- FAQ systems
- Customer support bots
- Repeated documentation queries

**Autonomous RAG:**
- "Compare and contrast the benefits and drawbacks of different attention mechanisms in transformers"
- "How has the transformer architecture evolved since the original paper?"

**Corrective RAG:**
- "What are the latest developments in transformer models?" (needs web)
- "Explain [topic not in your documents]"

---

## 🤝 Contributing

Contributions are welcome! Feel free to:
- Report bugs
- Suggest features
- Submit pull requests

---

## 📄 License

MIT License - feel free to use this project for learning and development.

---

## 👤 Author

**Ramakrishna Vemula**

GitHub: [@ramakrishnavemula](https://github.com/ramakrishnavemula)

---

## 🙏 Acknowledgments

- LangChain & LangGraph teams
- OpenAI for GPT models
- Streamlit for the amazing framework
- ChromaDB for vector database

---

## 📚 Learn More

For detailed explanations of RAG techniques:
- [Standard RAG](https://python.langchain.com/docs/tutorials/rag/)
- [CRAG Paper](https://arxiv.org/abs/2401.15884)
- [ReAct Pattern](https://arxiv.org/abs/2210.03629)

---

**⭐ If you find this project helpful, please star the repository!**
