from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from .models.classifier import ImageClassifier
import os

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

classifier = ImageClassifier()

@app.post("/classify")
async def classify_image(file: UploadFile = File(...)):
    try:
        image_data = await file.read()
        label, confidence = classifier.predict(image_data)
        return {"label": label, "confidence": confidence}
    except Exception as e:
        return {"error": str(e)}, 500