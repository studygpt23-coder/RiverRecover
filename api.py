from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from ultralytics import YOLO
import numpy as np
import cv2
import shutil
import os

app = FastAPI()

# Allow Android requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load your trained model
model = YOLO("best.pt")   # Make sure best.pt is in same folder

# Class names (must match your YAML)
CLASS_NAMES = [
    "PET",
    "HDPE",
    "LDPE",
    "Aluminium",
    "Battery",
    "PCB",
    "Charger"
]


@app.get("/")
def home():
    return {"status": "ReWater 7-Class Model API Running"}


@app.post("/detect")
async def detect(file: UploadFile = File(...)):

    # Save uploaded image temporarily
    temp_path = "temp.jpg"
    with open(temp_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # Read image
    img = cv2.imread(temp_path)

    # Run inference
    results = model(img)

    detections = []

    for result in results:
        boxes = result.boxes

        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            confidence = float(box.conf[0])
            class_id = int(box.cls[0])

            detections.append({
                "label": CLASS_NAMES[class_id],
                "confidence": round(confidence, 3),
                "box": [x1, y1, x2, y2]
            })

    os.remove(temp_path)

    return {
        "detections": detections
    }
