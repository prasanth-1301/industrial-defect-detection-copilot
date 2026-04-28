import streamlit as st
from ultralytics import YOLO
import cv2
import numpy as np

from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

# ---------------- UI ----------------
st.set_page_config(page_title="Industrial AI Copilot", layout="centered")

st.title("🏭 Industrial Defect Detection Copilot")
st.markdown("Detect surface defects and get AI-powered explanations")

# ---------------- RAG ----------------
@st.cache_resource
def load_rag():
    loader = TextLoader("data/docs/defects.txt")
    docs = loader.load()
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    return FAISS.from_documents(docs, embeddings)

db = load_rag()

# ---------------- YOLO ----------------
@st.cache_resource
def load_model():
    return YOLO("yolov8n.pt")

model = load_model()

# ---------------- Controls ----------------
conf_threshold = st.slider("Confidence Threshold", 0.0, 1.0, 0.25)

uploaded_file = st.file_uploader("Upload Inspection Image", type=["jpg","png","jpeg"])

if uploaded_file:
    st.image(uploaded_file, caption="Input Image", use_column_width=True)

    with open("temp.jpg", "wb") as f:
        f.write(uploaded_file.read())

    # YOLO
    results = model("temp.jpg", conf=conf_threshold)
    st.image(results[0].plot(), caption="General Object Detection")

    # ---------------- OpenCV Scratch Detection ----------------
    img = cv2.imread("temp.jpg")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    edges = cv2.Canny(gray, 50, 150)

    kernel = np.ones((5,5), np.uint8)
    edges = cv2.dilate(edges, kernel, iterations=1)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    detected_defect = None
    confidence = 0

    for cnt in contours:
        area = cv2.contourArea(cnt)

        if area > 2000:
            x, y, w, h = cv2.boundingRect(cnt)

            cv2.rectangle(img, (x,y), (x+w,y+h), (0,255,0), 2)

            detected_defect = "scratch"
            confidence = min(1.0, area / 10000)

    st.image(img, caption="Defect Detection (OpenCV)")

    if not detected_defect:
        st.warning("No strong defect detected — showing demo result")
        detected_defect = "scratch"
        confidence = 0.5

    # ---------------- RAG ----------------
    query = f"What is {detected_defect} defect?"
    result = db.similarity_search(query)

    # ---------------- Output ----------------
    st.subheader(f"📌 Defect: {detected_defect.upper()}")
    st.write(f"📊 Confidence Score: {confidence:.2f}")

    explanation = result[0].page_content.split("\n\n")[0]
    st.success(explanation)