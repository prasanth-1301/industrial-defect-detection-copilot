# 🏭 Industrial Defect Detection Copilot (Vision + RAG)

An AI-powered system that detects surface defects from images and provides intelligent explanations using a combination of Computer Vision and Retrieval-Augmented Generation (RAG).

---

## 🚀 Overview

This project demonstrates how to combine:

* Object Detection
* Classical Computer Vision
* Knowledge Retrieval (RAG)
* Interactive Web UI

into a single end-to-end AI system.

The application allows users to upload an image, detect potential defects (like scratches), and receive a meaningful explanation of the defect.

---

## ✨ Features

* 🔍 Detects objects using YOLOv8
* 🧠 Identifies surface defects using OpenCV (fallback logic)
* 📚 Generates explanations using FAISS-based RAG pipeline
* 🌐 Interactive UI using Streamlit
* ⚡ Real-time image upload and processing

---

## 🧠 How It Works

### 1. Image Upload

User uploads an image through the Streamlit UI.

### 2. Object Detection

YOLOv8 is used to detect general objects in the image.

> Note: YOLO is not trained on defect datasets, so it may not detect scratches or cracks.

### 3. Defect Detection (Fallback)

OpenCV is used to:

* Convert image to grayscale
* Detect edges (Canny)
* Find contours
* Identify large irregular regions (scratch-like defects)

### 4. Confidence Estimation

Defect confidence is calculated based on contour area.

### 5. Knowledge Retrieval (RAG)

* Defect descriptions are stored in a text file
* Converted into embeddings
* Stored in FAISS vector database
* Query is matched to retrieve the most relevant explanation

### 6. Final Output

The UI displays:

* Uploaded image
* Detection results (with bounding box)
* Detected defect type
* Confidence score
* AI-generated explanation

---

## 🛠️ Tech Stack

* Python
* YOLOv8 (Ultralytics)
* OpenCV
* FAISS (Vector Database)
* LangChain
* HuggingFace Embeddings
* Streamlit

---

## 📁 Project Structure

```
ai_copilot_project/
│
├── app/
│   └── ui.py
│
├── data/
│   └── docs/
│       └── defects.txt
│
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation

```bash
git clone <your-repo-link>
cd ai_copilot_project
python -m venv venv
venv\Scripts\activate   # Windows
pip install -r requirements.txt
```

---

## ▶️ Run the App

```bash
streamlit run app/ui.py
```

Then open the browser link shown in terminal.

---

## 📸 Usage

1. Upload an image
2. View detection results
3. See identified defect
4. Read AI-generated explanation

---

## ⚠️ Limitations

* YOLOv8 is not trained on defect datasets
* OpenCV detection is heuristic-based
* Limited dataset for RAG knowledge
* Not production-ready (demo-focused system)

---

## 🚀 Future Improvements

* Train custom YOLO model on defect dataset
* Add multiple defect classes (crack, dent, corrosion)
* Improve confidence scoring
* Deploy application on cloud
* Integrate real LLM for better explanations

---

## 🎯 Key Learning Outcomes

* Built an end-to-end AI system
* Combined Vision + RAG architecture
* Implemented fallback logic for robustness
* Created interactive UI for real-time inference

---

## 📌 Resume Highlight

Built an Industrial Defect Detection Copilot using YOLOv8, OpenCV, and FAISS-based RAG pipeline to detect surface defects and generate contextual explanations via a Streamlit web application.

---

## 🤝 Contributing

Feel free to fork this repository and improve the system.

---

## 📄 License

This project is for educational and demonstration purposes.
