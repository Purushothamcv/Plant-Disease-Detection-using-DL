import streamlit as st
import os
import time
import json
import numpy as np
import tensorflow as tf
from PIL import Image
from dotenv import load_dotenv

# LangChain imports
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_objectbox.vectorstores import ObjectBox
from langchain_community.embeddings import HuggingFaceEmbeddings

# ---------------------------
# Page Config
# ---------------------------
st.set_page_config(page_title="🌿 LeafSense AI", page_icon="🌿", layout="wide")

# ---------------------------
# Custom CSS Styling
# ---------------------------
st.markdown(
    """
    <style>
    .main {
        background-color: #f9fafb;
        padding: 1rem;
    }
    .stTitle {
        text-align: center;
        font-size: 2.5rem !important;
        font-weight: bold;
        color: #2c3e50;
    }
    .stSubHeader {
        text-align: center;
        font-size: 1.1rem !important;
        color: #7f8c8d;
        margin-bottom: 2rem;
    }
    .section-title {
        color: #16a085;
        font-size: 1.3rem !important;
        font-weight: 600;
        margin-top: 1rem;
    }
    .info-card {
        padding: 20px;
        border-radius: 12px;
        background: #ffffff;
        box-shadow: 0px 2px 10px rgba(0,0,0,0.08);
        font-size: 1rem;
        font-weight: 500;
        color: #2c3e50;
    }
    .prediction-box {
        padding: 25px;
        border-radius: 15px;
        background: linear-gradient(135deg, #16a085, #1abc9c);
        box-shadow: 0px 4px 20px rgba(0,0,0,0.15);
        text-align: center;
        color: #ffffff;
    }
    .prediction-box h4 {
        font-size: 1.4rem;
        margin-bottom: 0.5rem;
    }
    .prediction-box p {
        font-size: 1.1rem;
        margin-top: 0;
    }
    .answer-box {
        padding: 20px;
        border-radius: 12px;
        background: #ecfdf5;
        border: 1px solid #16a085;
        font-size: 1rem;
        color: #065f46;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------
# Environment
# ---------------------------
load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")

# ---------------------------
# Plant Disease Model
# ---------------------------
@st.cache_resource
def load_model():
    try:
        model = tf.keras.models.load_model("model/plant_disease_prediction_model.h5")
        return model
    except Exception as e:
        st.error(f"❌ Model loading failed: {e}")
        return None

@st.cache_data
def load_class_indices():
    try:
        with open("model/class_indices.json", "r") as f:
            class_indices = json.load(f)
        if all(k.isdigit() for k in class_indices.keys()):
            return {int(k): v for k, v in class_indices.items()}
        return class_indices
    except Exception as e:
        st.error(f"❌ Failed to load class indices: {e}")
        return {}

def preprocess_image(image: Image.Image):
    image = image.convert("RGB")
    image = image.resize((224, 224))
    image_array = np.array(image) / 255.0
    return np.expand_dims(image_array, axis=0)

model = load_model()
index_to_class = load_class_indices()

# ---------------------------
# PDF QA Setup
# ---------------------------
llm = ChatGroq(groq_api_key=groq_api_key, model_name="llama-3.1-8b-instant")
prompt = ChatPromptTemplate.from_template(
    """
    Answer the questions based on the provided context only.
    Provide the most accurate response based on the question.

    <context>
    {context}
    <context>
    Question: {input}
    """
)

def vector_embedding():
    if "vectors" not in st.session_state:
        st.session_state.embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        st.session_state.loader = PyPDFDirectoryLoader("./leaf_disease_info")
        st.session_state.docs = st.session_state.loader.load()
        st.session_state.text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        st.session_state.final_documents = st.session_state.text_splitter.split_documents(st.session_state.docs[:20])
        st.session_state.vectors = ObjectBox.from_documents(
            st.session_state.final_documents,
            st.session_state.embeddings,
            embedding_dimensions=384
        )

# ---------------------------
# Main Layout with Tabs
# ---------------------------
st.markdown("<h1 class='stTitle'>🌿 LeafSense AI</h1>", unsafe_allow_html=True)
st.markdown("<p class='stSubHeader'>Empowering Farmers with AI: Plant Disease Detection & Knowledge Assistant</p>", unsafe_allow_html=True)
st.markdown("---")

tab1, tab2 = st.tabs(["🩺 Plant Disease Prediction", "📚 Chat with PDFs"])

# ---------------------------
# 🌿 Plant Disease Prediction
# ---------------------------
with tab1:
    st.markdown("<h3 class='section-title'>Upload a plant leaf image and let AI diagnose diseases 🌱</h3>", unsafe_allow_html=True)

    uploaded_file = st.file_uploader("📤 Upload Leaf Image", type=["jpg", "jpeg", "png"], label_visibility="collapsed")

    if uploaded_file is not None:
        try:
            image = Image.open(uploaded_file)
            st.image(image, caption="🌿 Uploaded Leaf Image", use_container_width=True)

            if model is not None:
                image_tensor = preprocess_image(image)
                prediction = model.predict(image_tensor)
                predicted_index = int(np.argmax(prediction))
                confidence = float(np.max(prediction))
                predicted_label = index_to_class.get(predicted_index, "Unknown")

                st.markdown(
                    f"""
                    <div class='prediction-box'>
                        <h4>🩺 Prediction: {predicted_label}</h4>
                        <p>📊 Confidence: {confidence:.2f}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.error("❌ Model not loaded. Cannot predict.")

        except Exception as e:
            st.error(f"❌ Error processing image: {e}")

# ---------------------------
# 📚 Chat with PDFs
# ---------------------------
with tab2:
    st.markdown("<h3 class='section-title'>Chat with Research Papers / PDF Knowledge Base 📖</h3>", unsafe_allow_html=True)

    col1, col2 = st.columns([1, 2])

    with col1:
        if st.button("📂 Embed Documents"):
            vector_embedding()
            st.success("✅ ObjectBox Database is ready!")

    with col2:
        input_prompt = st.text_input("💬 Ask a question from the documents")

    if input_prompt:
        if "vectors" not in st.session_state:
            st.warning("⚠️ Please click 'Embed Documents' first.")
        else:
            document_chain = create_stuff_documents_chain(llm, prompt)
            retriever = st.session_state.vectors.as_retriever()
            retrieval_chain = create_retrieval_chain(retriever, document_chain)

            start = time.process_time()
            response = retrieval_chain.invoke({'input': input_prompt})

            st.markdown("### ✨ Answer")
            st.markdown(f"<div class='answer-box'>{response['answer']}</div>", unsafe_allow_html=True)
            st.caption(f"⏱️ Response time: {time.process_time() - start:.2f} seconds")

            with st.expander("📖 Retrieved Context"):
                for i, doc in enumerate(response["context"]):
                    st.write(doc.page_content)
                    st.write("---")
