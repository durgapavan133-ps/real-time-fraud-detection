# Real-Time Fraud Detection

A transaction scoring API with a chronological train/validation/test split, risk scoring workflow and model contribution explanations. **Synthetic data only.**

## Architecture

```mermaid
flowchart LR
    Client --> API[FastAPI]
    API --> Logic[Domain logic]
    Logic --> Data[Model or persistent storage]
```

## Features and examples

- Simulate imbalanced transaction labels and train logistic regression.
- Select threshold on validation data and evaluate on held-out test data with PR-AUC, ROC-AUC, precision, recall and F1.
- Show standardized feature contributions to log odds.
- Return review flags, not automated account or payment decisions.

```bash
python app.py
curl -X POST http://localhost:8000/score -H "Content-Type: application/json" -d '{"amount":500,"velocity_1h":12,"distance_km":100,"new_device":true,"hour":12}'
```

This demonstration does not connect to payment providers, use real transactions or guarantee operational performance. A production service needs representative labels, calibration evaluation, drift monitoring, privacy controls and human review.

## Setup

Python 3.11 or 3.12 recommended.

```bash
python -m venv .venv
# Activate the environment (Windows: .venv\Scripts\activate; macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
uvicorn app:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/docs for interactive API requests.

## Automated tests

```bash
python -m unittest discover -v
```

## Docker

```bash
docker build -t real-time-fraud-detection .
docker run --rm -p 127.0.0.1:8000:8000 real-time-fraud-detection
```

Local educational project; do not deploy publicly without authentication, access controls and security review. The code was AI-assisted; review, modify and understand it before representing it as your own work.
