from ultralytics import YOLO

from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

# ----------------------
# Load RAG (Knowledge Base)
# ----------------------
loader = TextLoader("data/docs/defects.txt")
docs = loader.load()

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
db = FAISS.from_documents(docs, embeddings)

# ----------------------
# Load YOLO Model (Pretrained)
# ----------------------
model = YOLO("yolov8n.pt")

# ----------------------
# Run Detection
# ----------------------
image_path = "test.jpg"
results = model(image_path)

# ----------------------
# Extract Labels
# ----------------------
labels = []
for box in results[0].boxes:
    cls_id = int(box.cls[0])
    label = results[0].names[cls_id]
    labels.append(label)

print("\n🔍 Detected objects:", labels)

# ----------------------
# Smart Detection Logic
# ----------------------
defect_keywords = ["scratch", "crack", "dent"]

detected_defect = None

for label in labels:
    if label.lower() in defect_keywords:
        detected_defect = label.lower()
        break

# 🔥 Fallback (FOR DEMO — ALWAYS WORKS)
if not detected_defect:
    print("\n⚠️ No real defect detected, simulating defect for demo...")
    detected_defect = "scratch"

# ----------------------
# RAG Query
# ----------------------
query = f"What is {detected_defect} defect?"
rag_result = db.similarity_search(query)

# ----------------------
# Final Output
# ----------------------
print("\n🤖 AI Explanation:\n")
print(rag_result[0].page_content.split("\n\n")[0])