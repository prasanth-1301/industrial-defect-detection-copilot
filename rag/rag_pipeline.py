from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

# Load document
loader = TextLoader("data/docs/defects.txt")
docs = loader.load()

# Use FREE embeddings (no API)
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# Store in FAISS
db = FAISS.from_documents(docs, embeddings)

# Ask question
query = "What is scratch defect?"
results = db.similarity_search(query)

print("\n🔍 Answer:\n")
print(results[0].page_content)