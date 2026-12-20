
from src.vectorstore.vector_store_service import vector_store_service

count = vector_store_service.index_pdf("data/raw/HR_policy.pdf")

print("Indexed chunks:", count)
print("FAISS vectors:", vector_store_service.vector_store.index.ntotal)
print("Stored documents:", len(vector_store_service.vector_store.documents))
vector_store_service.save_index()
print("FAISS index saved successfully.")