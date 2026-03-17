import os
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv

load_dotenv()

CHROMA_PATH = "chroma_db"

PROMPT_TEMPLATE = """
As a GitLab Ambassador, answer the following question based on the provided GitLab Handbook context:

{context}

---

Question: {question}

Answer with transparency and in a helpful tone. If the context doesn't contain the answer, politely state that you can only answer questions based on the GitLab Handbook and Direction pages. 
Always include the source links if available in the context metadata.
"""

class RAGEngine:
    def __init__(self):
        self.embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
        self.db = Chroma(persist_directory=CHROMA_PATH, embedding_function=self.embeddings)
        self.model = ChatGoogleGenerativeAI(model="gemini-flash-latest", temperature=0.3)


    def query(self, query_text):
        # Search DB
        results = self.db.similarity_search_with_relevance_scores(query_text, k=3)
        
        if len(results) == 0 or results[0][1] < 0.5:
            return "I'm sorry, but I couldn't find relevant information in the GitLab Handbook to answer that. Could you try rephrasing or asking something else? Or check [GitLab Handbook](https://handbook.gitlab.com/)", []

        context_text = "\n\n---\n\n".join([doc.page_content for doc, _score in results])
        sources = list(set([doc.metadata.get("source", "N/A") for doc, _score in results]))
        
        prompt_template = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
        prompt = prompt_template.format(context=context_text, question=query_text)

        response = self.model.invoke(prompt)
        content = response.content
        if isinstance(content, list):
            # Extract text from a list of content blocks (common in newer Gemini versions)
            text_parts = [part["text"] for part in content if isinstance(part, dict) and "text" in part]
            content = "".join(text_parts)
            
        return content, sources


if __name__ == "__main__":
    # Test query
    engine = RAGEngine()
    answer, sources = engine.query("What are GitLab's values?")
    print(f"Answer: {answer}")
    print(f"Sources: {sources}")
