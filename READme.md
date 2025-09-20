🌱 Plant Disease Detection & 📄 PDF Chat Application

This project is a full-stack AI-powered web application that combines two features:

Plant Leaf Disease Detection – Upload a plant leaf image and get predictions using a trained CNN model.

PDF Chat – Upload a PDF and ask questions interactively using Retrieval-Augmented Generation (RAG).

Built with FastAPI, TensorFlow/Keras, LangChain, and ObjectBox for vector storage.

🚀 Features
🔬 Plant Disease Detection

Upload plant leaf images and predict diseases.

Trained on the PlantVillage dataset.

Provides class labels with confidence scores.

📘 PDF Chat

Upload any PDF file.

Ask natural language questions.

Backend uses LangChain retrieval chains and ObjectBox vector storage for efficient search.

🛠️ Tech Stack

Backend: FastAPI, Python, TensorFlow/Keras, LangChain

Vector Store: ObjectBox

Frontend: HTML, CSS, JavaScript

Others: dotenv for environment configs, Postman for API testing

📂 Project Structure
backend/
│
├── leaf_disease_in/                # Research PDFs
├── model/
│   ├── plant-village/              # Dataset/model files
│   ├── class_indices.json          # Class mappings
│   ├── plant_disease_model.h5      # Trained CNN model
│   ├── plant_disease_pred.py       # Prediction script
│   └── ...
│
├── objectbox/                      # ObjectBox database for vector storage
├── app.py                          # Main FastAPI app (merged or modular)
├── app1.py / app2.py               # Extra API endpoints (testing/dev)
├── database.py                     # ObjectBox integration logic
├── main.py / main1.py              # Entry points for backend
├── requirements.txt                # Python dependencies
└── .env                            # Environment variables
│
frontend/
├── index.html                      # Main UI for predictions
├── index1.html                     # Alternate UI (testing)
└── script.js                       # JS for frontend logic