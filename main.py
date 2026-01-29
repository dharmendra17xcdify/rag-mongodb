from src.data_loader import load_documents
from src.vector_store import create_vector_store
from src.search import RAGSearch

if __name__ == "__main__":
    # 1. Load Documents
    #docs = load_documents()
    
    # 2. Create Vector Store (Insert & Index)
    #create_vector_store(docs)

    rag_search = RAGSearch()
    response = rag_search.chat("What is the total revenue for the first quarter of fiscal 2025?")
    print(response)