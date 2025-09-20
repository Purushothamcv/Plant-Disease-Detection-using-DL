from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from database import prediction_collection
from datetime import datetime
from PIL import Image
import tensorflow as tf
import numpy as np
import json
import io
from dotenv import load_dotenv
load_dotenv()
from pydantic import BaseModel

class ChatRequest(BaseModel):
    question: str

# PDF QA dependencies
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_objectbox.vectorstores import ObjectBox
from langchain_community.embeddings import HuggingFaceEmbeddings
import os

app = FastAPI()

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------
# Plant Disease Prediction Setup
# ---------------------------
try:
    model = tf.keras.models.load_model("model/plant_disease_prediction_model.h5", compile=False)
    print("✅ Model loaded successfully.")
except Exception as e:
    print("❌ Model loading failed:", e)
    model = None

try:
    with open("model/class_indices.json", "r") as f:
        class_indices = json.load(f)
    index_to_class = {int(k): v for k, v in class_indices.items()} if all(k.isdigit() for k in class_indices.keys()) else class_indices
except Exception as e:
    index_to_class = {}

def preprocess(image_bytes):
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image = image.resize((224, 224))
    image_array = np.array(image) / 255.0
    return np.expand_dims(image_array, axis=0)

# ---------------------------
# PDF QA Setup
# ---------------------------
GROQ_API_KEY = os.getenv("GROQ_API_KEY")  # Add your Groq key in .env
llm = ChatGroq(groq_api_key=GROQ_API_KEY, model_name="llama-3.1-8b-instant")

prompt_template = """
Answer the questions based on the provided context only.
Provide the most accurate response.

<context>
{context}
</context>
Question: {input}
"""

prompt = ChatPromptTemplate.from_template(prompt_template)

# Load PDF documents and create embeddings
loader = PyPDFDirectoryLoader("./leaf_disease_info")  # Folder with PDFs
docs = loader.load()
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
split_docs = text_splitter.split_documents(docs)
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore = ObjectBox.from_documents(split_docs, embeddings, embedding_dimensions=384)

retriever = vectorstore.as_retriever()
document_chain = create_stuff_documents_chain(llm, prompt)
retrieval_chain = create_retrieval_chain(retriever, document_chain)

# ---------------------------
# Endpoints
# ---------------------------
@app.get("/")
def read_root():
    return {"message": "🌿 Plant Disease Prediction API with PDF QA is Running!"}

# Prediction endpoint
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        image_tensor = preprocess(contents)

        if model is None:
            raise ValueError("Model not loaded.")
        prediction = model.predict(image_tensor)
        predicted_index = int(np.argmax(prediction))
        confidence = float(np.max(prediction))
        predicted_label = index_to_class.get(predicted_index, "Unknown")

        result = {
            "filename": file.filename,
            "prediction": predicted_label,
            "confidence": round(confidence, 3),
            "timestamp": datetime.utcnow().isoformat()
        }

        if prediction_collection is not None:
            insert_result = await prediction_collection.insert_one(result)
            result["_id"] = str(insert_result.inserted_id)

        return result
    except Exception as e:
        return {"error": str(e)}

# Prediction history
@app.get("/predictions")
async def get_predictions():
    try:
        predictions = await prediction_collection.find().to_list(100)
        for pred in predictions:
            pred["_id"] = str(pred["_id"])
        return {"history": predictions}
    except Exception as e:
        return {"error": str(e)}

# ---------------------------
# PDF Chat Endpoint
# ---------------------------

@app.post("/pdf-chat")
async def pdf_chat(request: ChatRequest):
    """
    Ask a question based on PDF knowledge base.
    """
    try:
        response = retrieval_chain.invoke({"input": request.question})
        return {
            "answer": response["answer"],
            "context": [doc.page_content for doc in response["context"]]
        }
    except Exception as e:
        return {"error": str(e)}
