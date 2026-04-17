# AI Radiology Assistant — Chest X-ray Classification

## Overview

This project presents an end-to-end machine learning pipeline for detecting pneumonia from chest X-ray images. It covers the full workflow from model development and evaluation to deployment via an API.

The goal is to demonstrate practical experience in building, evaluating, and deploying a deep learning model in a production-oriented setup.

---

## Approach

A ResNet18-based convolutional neural network was trained on chest X-ray images to classify cases into two categories:

* NORMAL
* PNEUMONIA

Images were resized to 224×224 and normalized before training. The model was evaluated using validation accuracy, loss curves, and a confusion matrix to better understand prediction behavior.

---

## Results

The model achieved approximately 96–97% validation accuracy.

### Training and Validation Loss

![Loss](results/loss_curve.png)

### Validation Accuracy

![Accuracy](results/accuracy_curve.png)

### Confusion Matrix

![Confusion](results/confusion_matrix.png)

The confusion matrix shows a balanced performance with relatively few false positives and false negatives.

---

## Inference Pipeline

A separate inference module was implemented to:

* Load trained model weights
* Apply consistent preprocessing
* Return both prediction and confidence score

Example output:

```json
{
  "prediction": "NORMAL",
  "confidence": 0.95
}
```

---

## API

The model is served via FastAPI.

Run locally:

```bash
uvicorn api.main:app --reload
```

Then open:

```
http://127.0.0.1:8000/docs
```

The API allows users to upload an X-ray image and receive a prediction with confidence.

---

## Docker

The application is containerized for reproducibility.

Build:

```bash
docker build -t ai-radiology .
```

Run:

```bash
docker run -p 8000:8000 ai-radiology
```

---

## Project Structure

```
api/        FastAPI application
src/        Model and inference logic
models/     Trained weights
results/    Evaluation plots
```

---

## Key Takeaways

* Built an end-to-end ML pipeline from training to deployment
* Evaluated model performance beyond accuracy using confusion matrix
* Designed a reusable inference module
* Deployed the model via FastAPI and Docker

---

