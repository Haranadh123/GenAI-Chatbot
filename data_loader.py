import os
import requests
from bs4 import BeautifulSoup
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv

load_dotenv()

# Configuration
CHROMA_PATH = "chroma_db"
HANDBOOK_URLS = [
    "https://handbook.gitlab.com/handbook/values/",
    "https://handbook.gitlab.com/handbook/company/strategy/",
    "https://handbook.gitlab.com/handbook/company/direction/",
]

def load_documents(urls):
    """Load documents from specific URLs."""
    loader = WebBaseLoader(urls)
    return loader.load()

def split_text(documents):
    """Split documents into chunks."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100,
        length_function=len,
        add_start_index=True,
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Split {len(documents)} documents into {len(chunks)} chunks.")
    return chunks

def save_to_chroma(chunks):
    """Save chunks to Chroma vector store."""
    if os.path.exists(CHROMA_PATH):
        print(f"Clearing existing database at {CHROMA_PATH}")
        # In a real scenario, we might want to update instead of clear
        import shutil
        try:
            shutil.rmtree(CHROMA_PATH)
        except PermissionError:
            print(f"Error: Could not clear {CHROMA_PATH} because it is in use by another process (likely the Streamlit app).")
            print("Please stop the application and try running this script again.")
            return

    # Note: Requires GOOGLE_API_KEY in environment
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    
    # Initialize Chroma
    db = Chroma(
        persist_directory=CHROMA_PATH, 
        embedding_function=embeddings
    )
    
    # Add documents in batches to avoid rate limits (100 RPM for free tier)
    batch_size = 20
    import time
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        print(f"Adding batch {i//batch_size + 1}/{ (len(chunks) + batch_size - 1) // batch_size} ({len(batch)} chunks)...")
        try:
            db.add_documents(batch)
        except Exception as e:
            if "429" in str(e):
                print("Rate limit hit even with batching. Waiting 90 seconds...")
                time.sleep(90)
                db.add_documents(batch)  # Retry once
            else:
                raise e
                
        if i + batch_size < len(chunks):
            print("Waiting 45 seconds to stay within free tier quota...")
            time.sleep(45)
            
    print(f"Successfully saved {len(chunks)} chunks to {CHROMA_PATH}.")

def main():
    if not os.getenv("GOOGLE_API_KEY"):
        print("Error: GOOGLE_API_KEY not found in .env")
        return

    print("Loading documents...")
    documents = load_documents(HANDBOOK_URLS)
    
    print("Splitting documents...")
    chunks = split_text(documents)
    
    print("Saving to Chroma...")
    save_to_chroma(chunks)
    print("Done!")

if __name__ == "__main__":
    main()
