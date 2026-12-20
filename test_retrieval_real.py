
from src.vectorstore.vector_store_service import vector_store_service
from src.retrieval.retrieval_service import retrieval_service

# Restore the previously saved FAISS index.
vector_store_service.load_index()

# Ask a real question about the HR policy.
query = "How many earned leave days are employees entitled to?"

results = retrieval_service.retrieve(query, top_k=5)
print("\nUser Question:", query)
print("\nRetrieved Results:", len(results))

for i, result in enumerate(results, start=1):
    print(f"\n--- Result {i} ---")
    print("Score:", result["score"])
    print("Source:", result["metadata"].get("source"))
    print("Page:", result["metadata"].get("page_number"))
    print("Content:", result["content"][:1000])
