# AI Radiology Assistant — Pneumonia Detection from Chest X-rays

## Problem Statement

Early detection of pneumonia from chest X-ray images is a critical task in medical imaging. This project implements a deep learning-based classification system to distinguish between normal and pneumonia cases, with a focus on building a reproducible and deployable ML pipeline.

---

## System Overview

The project is structured as an end-to-end machine learning system, including:

* Model development and evaluation (PyTorch)
* Inference pipeline with consistent preprocessing
* REST API using FastAPI
* Containerization using Docker

The design emphasizes modularity and separation of concerns between training, inference, and serving.

---

## Model

* Architecture: ResNet18
* Input: 224×224 grayscale X-ray images
* Output: Binary classification (NORMAL / PNEUMONIA)

### Preprocessing

* Resize to 224×224
* Normalization (mean=0.5, std=0.5)

---

## Evaluation

### Performance

* Validation Accuracy: ~96–97%

### Training Dynamics

![Loss](results/loss_curve.png)

![Accuracy](results/accuracy_curve.png)

### Error Analysis

![Confusion Matrix](results/confusion_matrix.png)

The confusion matrix indicates:

* Low false positive rate (healthy classified as pneumonia)
* Low false negative rate (missed pneumonia cases)

This balance is important in medical contexts where both types of errors carry different risks.

---

## Inference Design

Inference is implemented as a standalone module to ensure consistency between training and deployment.

Key steps:

1. Load trained weights
2. Apply identical preprocessing pipeline
3. Compute softmax probabilities
4. Return prediction with confidence score

Example response:

```json id="d3b9wp"
{
  "prediction": "PNEUMONIA",
  "confidence": 0.97
}
```

---

## API

The model is exposed via a FastAPI service.

Run locally:

```bash id="t6v6bg"
uvicorn api.main:app --reload
```

Interactive API:

```id="b8ndcu"
http://127.0.0.1:8000/docs
```

The `/predict` endpoint accepts an image file and returns prediction + confidence.

---

## Containerization

The application is containerized for portability and reproducibility.

```bash id="g3nv8s"
docker build -t ai-radiology .
docker run -p 8000:8000 ai-radiology
```

---

## Project Structure

```id="7f6x7g"
api/        FastAPI service
src/        Model and inference logic
models/     Trained weights
results/    Evaluation artifacts
```

---

## Design Considerations

* Separation of training and inference logic
* Reproducible preprocessing pipeline
* Lightweight API for low-latency inference
* Docker-based deployment for environment consistency

---

## Limitations & Future Work

* Binary classification only (no localization)
* No calibration of confidence scores
* No dataset versioning or experiment tracking

Potential improvements:

* Extend to multi-class or segmentation tasks
* Add model monitoring and logging
* Deploy to cloud (e.g., AWS/GCP) with scaling support


