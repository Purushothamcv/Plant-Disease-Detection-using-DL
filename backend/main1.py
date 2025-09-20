import os
import numpy as np
import tensorflow as tf
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
from PIL import Image

app = FastAPI()

# ---------------------------
# Paths (absolute handling)
# ---------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "plant_disease_prediction_model.h5")
CLASS_INDICES_PATH = os.path.join(BASE_DIR, "model", "class_indices.json")

# ---------------------------
# Load model safely
# ---------------------------
try:
    model = tf.keras.models.load_model(MODEL_PATH)
except Exception as e:
    raise RuntimeError(f"❌ Could not load model at {MODEL_PATH}: {e}")

# Load class indices
import json
try:
    with open(CLASS_INDICES_PATH, "r") as f:
        class_indices = json.load(f)
    if all(k.isdigit() for k in class_indices.keys()):
        index_to_class = {int(k): v for k, v in class_indices.items()}
    else:
        index_to_class = class_indices
except Exception as e:
    raise RuntimeError(f"❌ Could not load class indices at {CLASS_INDICES_PATH}: {e}")


# ---------------------------
# Utils
# ---------------------------
def preprocess_image(image: Image.Image):
    image = image.convert("RGB")
    image = image.resize((224, 224))
    image_array = np.array(image) / 255.0
    return np.expand_dims(image_array, axis=0)


# ---------------------------
# Routes
# ---------------------------
@app.get("/")
def root():
    return {"message": "🌿 Plant Disease Detection API is running!"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        # Open image
        image = Image.open(file.file)
        img_tensor = preprocess_image(image)

        # Predict
        prediction = model.predict(img_tensor)
        predicted_index = int(np.argmax(prediction))
        confidence = float(np.max(prediction))
        predicted_label = index_to_class.get(predicted_index, "Unknown")

        return JSONResponse(content={
            "prediction": predicted_label,
            "confidence": round(confidence, 3)
        })

    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)
