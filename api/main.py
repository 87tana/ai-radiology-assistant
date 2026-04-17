
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from fastapi import FastAPI, UploadFile, File
import torch
import shutil
from src.models.inference import load_model, predict


app = FastAPI()

device = torch.device("cpu")
model = load_model("models/resnet18_chest_xray.pth", device)


@app.get("/")
def root():
    return {"message": "AI Radiology API is running"}



@app.post("/predict")
def predict_api(file: UploadFile = File(...)):
    file_path = f"temp_{file.filename}"

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    result = predict(file_path, model, device)

    os.remove(file_path)

    return result