from app.retrieval import Index
index = Index(rebuild=True)
print("Cosine Chroma collection count", index.collection.count())
print("Refund-only results", index.dense("Can I get a refund?", "RF"))
