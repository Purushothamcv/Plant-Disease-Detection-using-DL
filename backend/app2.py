import streamlit as st
import requests
from PIL import Image

# FastAPI backend URL
BACKEND_URL = "http://127.0.0.1:8000/predict/"

st.set_page_config(page_title="Leaf Disease Detector", page_icon="🌿", layout="centered")

st.title("🌿 Leaf Disease Detection")
st.write("Upload a leaf image and detect if it’s healthy or diseased.")

uploaded_file = st.file_uploader("📤 Upload Leaf Image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    # Display uploaded image
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Leaf", use_column_width=True)

    if st.button("🔍 Predict Disease"):
        files = {"file": uploaded_file.getvalue()}
        response = requests.post(BACKEND_URL, files={"file": uploaded_file})

        if response.status_code == 200:
            result = response.json()
            st.success(f"**Prediction:** {result['Predicted Class']}")
            st.info(f"**Confidence:** {result['Confidence']}")
        else:
            st.error("Error: Could not get prediction from API.")
