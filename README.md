# 🤖 Agentic AI Course Assistant

## 📌 Overview
This project is an **Agentic AI system** designed as a domain-specific assistant for an Agentic AI course.  
It integrates **Retrieval-Augmented Generation (RAG)**, **LangGraph-based orchestration**, **memory**, and **tool usage** to deliver accurate, context-aware, and interactive responses.

---

## 🚀 Key Features

### 🔍 Retrieval-Augmented Generation (RAG)
- Uses **ChromaDB** for vector storage and semantic search  
- Retrieves relevant knowledge before generating responses  
- Reduces hallucination and improves factual accuracy  

### 🧠 Conversational Memory
- Remembers user-specific data (e.g., name, preferences)  
- Maintains multi-turn context using `thread_id`  

### 💡 Dynamic Fact Memory
- Stores custom user-defined facts  
- Example:
  - Input: `AK is amazing`
  - Query: `How is AK?`
  - Output: `AK is amazing`  

### 🔀 Intelligent Routing
- Automatically routes queries to:
  - Knowledge retrieval (RAG)
  - Tool usage
  - Memory-based responses  

### 🛠 Tool Integration
- Built-in **datetime tool**
- Enables real-time responses  

### 📊 Evaluation System
- Performs faithfulness check on generated responses  
- Ensures alignment with retrieved knowledge  

### 🌐 Streamlit Interface
- Interactive chat-based UI  
- Real-time response rendering  

---

## 🏗 System Architecture

```
User Input
   ↓
Memory Node
   ↓
Router Node
   ↓
Retrieve / Tool / Skip
   ↓
Answer Node
   ↓
Evaluation Node
   ↓
Save Node
```

---

## 🛠 Tech Stack

- Python  
- LangGraph  
- Groq API (LLaMA 3.1)  
- ChromaDB  
- Sentence Transformers  
- Streamlit  

---

## 📂 Project Structure

```
agentic_ai_capstone/
├── day13_capstone.ipynb
├── agent.py
├── capstone_streamlit.py
├── kb_docs.json
├── requirements.txt
├── README.md
└── .env (not included)
```

---

## ⚙️ Installation & Setup

> Required only if someone wants to run this project locally

### 1. Install dependencies
```
pip install -r requirements.txt
```

### 2. Create `.env` file
```
GROQ_API_KEY=your_api_key_here
```

---

## ▶️ Run the Project

```
streamlit run capstone_streamlit.py
```

---

## 🧪 Example Usage

### Memory
```
My name is Rudra
What is my name?
→ Your name is Rudra
```

### Fact Memory
```
New Delhi is the capital of India
What is the capital of India?
→ New Delhi is the capital of India
```

### RAG
```
What is LangGraph?
```

### Tool
```
What is the current time?
```

---

## 🔐 Security & Limitations

- Does not answer outside knowledge base  
- Prevents prompt injection attempts  
- Uses rule-based memory (extendable)  

---

## 🚀 Future Enhancements

- Advanced memory architecture  
- Multi-tool integration  
- Improved evaluation metrics  
- Deployment on cloud  

---

## 👨‍💻 Author

**Rudra Parashar**  
B.Tech CSE | Aspiring Software Engineer & Data Scientist  

---

## ⭐ Acknowledgement

This project was developed as part of an **Agentic AI Capstone Project**, demonstrating modern AI system design using RAG, memory, and orchestration.
