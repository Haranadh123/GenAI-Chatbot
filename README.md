# GitLab Handbook GenAI Chatbot

An interactive AI-powered chatbot designed to help GitLab employees and candidates navigate the Handbook and Direction pages with transparency and ease.

## Features
- **Retrieval-Augmented Generation (RAG):** Uses LangChain and Google Gemini to provide accurate answers based on GitLab's actual handbook.
- **Source Citations:** Every answer includes links back to the original handbook pages for verification (Transparency).
- **Premium UI:** Built with Streamlit, featuring a modern dark-themed chat interface.
- **Guardrailing:** The bot is instructed to only answer based on the handbook context.

## Setup Instructions

### 1. Prerequisites
- Python 3.9+
- A Google AI Studio API Key (Get it from [aistudio.google.com](https://aistudio.google.com))

### 2. Installation & Virtual Environment
Clone the repository and set up a virtual environment:

```powershell or command prompt
# Create a virtual environment
python -m venv .venv

# Activate the virtual environment
# On Windows:
.\.venv\Scripts\activate
# On macOS/Linux:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Environment Configuration
Add your `GOOGLE_API_KEY` to the `.env` file.

### 4. Data Ingestion (Initial Setup)
Populate the vector database by scraping the handbook. This step is required before running the app for the first time:
```powershell or command prompt
python data_loader.py
```
> [!NOTE]
> This script implements rate limiting to stay within the free tier quota. It will take a few minutes to complete.

### 5. Running the App
Launch the Streamlit interface:
```powershell or command prompt
streamlit run app.py
```

## Technical Choices
- **LLM:** Google Gemini 1.5 Flash (Efficient and high performance).
- **Embeddings:** Google Generative AI Embeddings (`models/gemini-embedding-001`).
- **Vector Store:** Chroma (Using `langchain-chroma` for local storage).
- **Frontend:** Streamlit (Clean, interactive dark-themed UI).
