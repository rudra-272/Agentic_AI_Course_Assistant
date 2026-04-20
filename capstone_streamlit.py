import streamlit as st
import uuid
from agent import ask

st.set_page_config(page_title="Agentic AI Course Assistant", page_icon="🤖", layout="wide")

if "messages" not in st.session_state:
    st.session_state.messages = []

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

st.title("🤖 Agentic AI Course Assistant")

with st.sidebar:
    st.header("Project Info")
    st.write("Domain: Agentic AI Course Assistant")
    st.write("Topics: LangGraph, RAG, ChromaDB, MemorySaver, Tools, Evaluation, Streamlit")

    if st.button("New Conversation"):
        st.session_state.messages = []
        st.session_state.thread_id = str(uuid.uuid4())
        st.rerun()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

user_input = st.chat_input("Ask a question about Agentic AI...")

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})

    with st.chat_message("user"):
        st.markdown(user_input)

    result = ask(user_input, thread_id=st.session_state.thread_id)
    answer = result["answer"]

    st.session_state.messages.append({"role": "assistant", "content": answer})

    with st.chat_message("assistant"):
        st.markdown(answer)