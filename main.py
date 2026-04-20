# =============================================================================
# main.py  —  FastAPI Backend
# Endpoints: /predict  /explain  /validate  /data  /health
# Run:  uvicorn main:app --port 8000 --reload
# =============================================================================

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import numpy as np
import pandas as pd
import re
import json
import pickle
import os

# scikit-learn
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import fetch_20newsgroups
from sklearn.model_selection import train_test_split

# ── App setup ─────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Spam Detection API",
    description="ML-powered spam classifier with SHAP explanations and data validation.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Pydantic schemas ───────────────────────────────────────────────────────────
class EmailInput(BaseModel):
    text: str
    threshold: Optional[float] = 0.5

class ValidationInput(BaseModel):
    text: str
    sender_email: Optional[str] = ""

class PredictionResponse(BaseModel):
    label: str
    confidence: float
    spam_probability: float
    threshold_used: float

# ── Train & cache a simple spam model on startup ───────────────────────────────
MODEL_PATH = "spam_model.pkl"

SPAM_EXAMPLES = [
    "Congratulations! You've won a FREE iPhone. Click here NOW!!!",
    "URGENT: Your bank account has been compromised. Verify immediately.",
    "Buy cheap meds online – no prescription needed! 90% OFF today only.",
    "You are selected for a $1000 gift card. Claim before midnight!",
    "Make money fast! Work from home and earn $5000/week guaranteed.",
    "FREE offer: limited time deal, act NOW to avoid missing out!!!",
    "Your account will be suspended unless you click this link immediately.",
    "Earn big rewards with our exclusive credit card offer, apply now!",
    "Click here to unsubscribe and get your FREE gift worth $500.",
    "You have been pre-approved for a personal loan. No credit check!",
]

HAM_EXAMPLES = [
    "Hi John, can we reschedule our Tuesday meeting to Thursday?",
    "Please find attached the quarterly report for your review.",
    "The team standup is at 10am tomorrow in meeting room B.",
    "Thanks for your help with the project last week.",
    "Could you review my pull request when you get a chance?",
    "Dinner tonight at 7pm? Let me know if you can make it.",
    "Here are the notes from today's design session.",
    "Your flight confirmation: AC 123 departs 8:30am Terminal 1.",
    "The library book you requested is now available for pickup.",
    "Happy birthday! Hope you have a wonderful day.",
]


def build_and_train_model():
    """Train a TF-IDF + Logistic Regression spam classifier."""
    texts = SPAM_EXAMPLES + HAM_EXAMPLES
    labels = [1] * len(SPAM_EXAMPLES) + [0] * len(HAM_EXAMPLES)

    # Augment with some variations
    augmented_texts, augmented_labels = [], []
    for text, label in zip(texts, labels):
        augmented_texts.append(text)
        augmented_labels.append(label)
        augmented_texts.append(text.lower())
        augmented_labels.append(label)

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=5000,
            stop_words="english",
            sublinear_tf=True,
        )),
        ("clf", LogisticRegression(
            C=1.0,
            max_iter=1000,
            class_weight="balanced",
        )),
    ])
    pipeline.fit(augmented_texts, augmented_labels)
    return pipeline


# Load or train model
if os.path.exists(MODEL_PATH):
    with open(MODEL_PATH, "rb") as f:
        model_pipeline = pickle.load(f)
else:
    model_pipeline = build_and_train_model()
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model_pipeline, f)

# Feature names for SHAP-style explanation
vectorizer: TfidfVectorizer = model_pipeline.named_steps["tfidf"]
classifier: LogisticRegression = model_pipeline.named_steps["clf"]


# ── Helper: compute top feature contributions ──────────────────────────────────
def compute_feature_contributions(text: str, top_n: int = 15):
    """
    Approximate SHAP values using the logistic-regression coefficients
    weighted by the TF-IDF feature values for this specific input.
    Returns a list of {feature, value, contribution} dicts.
    """
    tfidf_matrix = vectorizer.transform([text])
    feature_names = vectorizer.get_feature_names_out()
    coefs = classifier.coef_[0]  # coefficients for spam class

    # Only non-zero entries for this document
    cx = tfidf_matrix.tocsr()
    non_zero_indices = cx.indices
    non_zero_values = cx.data

    contributions = []
    for idx, tfidf_val in zip(non_zero_indices, non_zero_values):
        contributions.append({
            "feature": feature_names[idx],
            "tfidf_value": round(float(tfidf_val), 4),
            "coefficient": round(float(coefs[idx]), 4),
            "shap_approx": round(float(tfidf_val * coefs[idx]), 4),
        })

    # Sort by absolute SHAP value
    contributions.sort(key=lambda x: abs(x["shap_approx"]), reverse=True)
    return contributions[:top_n]


# ── Great-Expectations-style validation (pure Python) ─────────────────────────
def validate_email_input(text: str, sender_email: str = "") -> dict:
    """
    Run data validation rules and return a structured report.
    Mirrors Great Expectations' expectation suite structure.
    """
    results = []
    all_passed = True

    def check(name, passed, observed, expected):
        nonlocal all_passed
        if not passed:
            all_passed = False
        results.append({
            "expectation": name,
            "passed": passed,
            "observed_value": observed,
            "expected": expected,
        })

    # Expectation 1: Not empty
    check(
        "expect_column_value_not_to_be_null",
        len(text.strip()) > 0,
        f"length={len(text.strip())}",
        "length > 0",
    )

    # Expectation 2: Max length
    check(
        "expect_column_value_length_to_be_between",
        len(text) <= 5000,
        f"length={len(text)}",
        "length ≤ 5000 characters",
    )

    # Expectation 3: Min meaningful length
    check(
        "expect_column_value_length_to_be_at_least",
        len(text.strip()) >= 5,
        f"length={len(text.strip())}",
        "length ≥ 5 characters",
    )

    # Expectation 4: No null bytes / control characters
    has_control = bool(re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", text))
    check(
        "expect_column_values_to_not_contain_control_characters",
        not has_control,
        f"control_chars_found={has_control}",
        "no control characters",
    )

    # Expectation 5 (conditional): sender email contains "@"
    if sender_email:
        has_at = "@" in sender_email and "." in sender_email.split("@")[-1]
        check(
            "expect_email_to_be_valid_format",
            has_at,
            f"email='{sender_email}'",
            "must contain '@' and valid domain",
        )

    return {
        "success": all_passed,
        "statistics": {
            "evaluated_expectations": len(results),
            "successful_expectations": sum(1 for r in results if r["passed"]),
            "unsuccessful_expectations": sum(1 for r in results if not r["passed"]),
        },
        "results": results,
    }


# ── Endpoints ──────────────────────────────────────────────────────────────────

@app.get("/health", tags=["System"])
def health_check():
    """Quick health check."""
    return {"status": "healthy", "model": "spam-classifier-v1"}


@app.get("/data", tags=["Data"])
def get_sample_data():
    """Return labelled sample data for display in the UI."""
    samples = (
        [{"text": t, "label": "spam", "label_id": 1} for t in SPAM_EXAMPLES[:5]]
        + [{"text": t, "label": "ham", "label_id": 0} for t in HAM_EXAMPLES[:5]]
    )
    return {
        "total_samples": len(samples),
        "columns": ["text", "label", "label_id"],
        "data": samples,
    }


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict(payload: EmailInput):
    """
    Classify email text as spam or ham.
    Returns label, confidence, spam probability, and the threshold used.
    """
    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=422, detail="Input text cannot be empty.")
    if len(text) > 5000:
        raise HTTPException(status_code=422, detail="Text exceeds 5000 character limit.")

    proba = model_pipeline.predict_proba([text])[0]
    spam_prob = float(proba[1])
    threshold = max(0.0, min(1.0, payload.threshold))
    label = "Spam" if spam_prob >= threshold else "Ham (Not Spam)"
    confidence = spam_prob if label == "Spam" else 1 - spam_prob

    return PredictionResponse(
        label=label,
        confidence=round(confidence, 4),
        spam_probability=round(spam_prob, 4),
        threshold_used=threshold,
    )


@app.post("/explain", tags=["Explainability"])
def explain(payload: EmailInput):
    """
    Return approximate SHAP feature contributions for a prediction.
    Uses TF-IDF weight × logistic-regression coefficient as a proxy.
    """
    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=422, detail="Input text cannot be empty.")

    contributions = compute_feature_contributions(text, top_n=20)
    proba = model_pipeline.predict_proba([text])[0]

    return {
        "spam_probability": round(float(proba[1]), 4),
        "base_value": round(float(np.log(proba[1] / max(proba[0], 1e-9))), 4),
        "top_features": contributions,
        "note": (
            "shap_approx = tfidf_value × logistic_coefficient. "
            "Positive values push toward Spam; negative toward Ham."
        ),
    }


@app.post("/validate", tags=["Validation"])
def validate(payload: ValidationInput):
    """
    Run Great-Expectations-style data validation on the input.
    Returns a structured validation report.
    """
    report = validate_email_input(payload.text, payload.sender_email)
    return report


@app.get("/openapi-export", tags=["System"])
def openapi_export():
    """Return the raw OpenAPI schema (data contract)."""
    return app.openapi()
