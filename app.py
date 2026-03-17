import streamlit as st
from rag_engine import RAGEngine
import os
from dotenv import load_dotenv

load_dotenv()

# Page config
st.set_page_config(
    page_title="GitLab Handbook Chatbot",
    page_icon="🦊",
    layout="centered"
)

# Custom CSS for premium look
st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #1d1d1f 0%, #2c3e50 100%);
        color: #ffffff;
    }
    .chat-bubble {
        padding: 15px;
        border-radius: 15px;
        margin-bottom: 10px;
        max-width: 80%;
    }
    .user-bubble {
        background-color: #3498db;
        align-self: flex-end;
        margin-left: auto;
    }
    .bot-bubble {
        background-color: #2c3e50;
        border: 1px solid #7f8c8d;
    }
    .source-link {
        font-size: 0.8rem;
        color: #bdc3c7;
        text-decoration: none;
    }
    .source-link:hover {
        color: #ecf0f1;
    }
</style>
""", unsafe_allow_html=True)

st.title("🦊 GitLab Handbook Chatbot")
st.markdown("Ask anything about GitLab's handbook, values, or direction.")

# Initialize RAG Engine
@st.cache_resource
def get_rag_engine():
    if not os.path.exists("chroma_db"):
        st.error("Vector database not found. Please run `data_loader.py` first.")
        return None
    return RAGEngine()

engine = get_rag_engine()

# Chat interface
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User input
if prompt := st.chat_input("How does GitLab embody its values?"):
    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate response
    with st.chat_message("assistant"):
        if engine:
            with st.spinner("Retrieving information..."):
                try:
                    response, sources = engine.query(prompt)
                    st.markdown(response)
                    if sources:
                        st.markdown("**Sources:**")
                        for src in sources:
                            st.markdown(f"- [{src}]({src})", unsafe_allow_html=True)
                    st.session_state.messages.append({"role": "assistant", "content": response})
                except Exception as e:
                    st.error(f"An error occurred: {e}")
        else:
            st.warning("Chatbot engine is not ready.")

# Sidebar info
st.sidebar.title("About")
st.sidebar.info(
    "This chatbot is built to foster transparency and help you navigate the GitLab handbook. "
    "It uses RAG (Retrieval-Augmented Generation) with Google's Gemini models."
)
st.sidebar.markdown("---")
st.sidebar.write("Built with ❤️ using Streamlit & LangChain")
