
from src.vectorstore.vector_store_service import vector_store_service

vector_store_service.load_index()

print(
    "Restored FAISS vectors:",
    vector_store_service.vector_store.index.ntotal,
)

print(
    "Restored documents:",
    len(vector_store_service.vector_store.documents),
)

results = vector_store_service.vector_store.search(
    [1.0] * 384,
    top_k=1,
)

print("Search results:", len(results))
print("Retrieved document:", results[0]["document"]["page_content"] if results else "No results")
