# 📧 Spam Detection App — COSC-12001 Final Project

A full-stack ML web application with FastAPI backend and Streamlit frontend,
featuring SHAP explanations, Great Expectations data validation, and an
exported OpenAPI data contract.

---

## Quick Start (Local)

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Start FastAPI Backend

```bash
uvicorn main:app --port 8000 --reload
```

### 3. Start Streamlit Frontend (new terminal)

```bash
streamlit run app.py --server.port 8501
```

---

## Docker Deployment (Bonus)

### Run locally with Docker Compose

```bash
docker-compose up --build
```

### Deploy to Google Cloud Run

```bash
# 1. Authenticate
gcloud auth login

# 2. Set your project
gcloud config set project YOUR_PROJECT_ID

# 3. Build and push images
gcloud builds submit --tag gcr.io/YOUR_PROJECT_ID/spam-fastapi --dockerfile Dockerfile.api .
gcloud builds submit --tag gcr.io/YOUR_PROJECT_ID/spam-streamlit --dockerfile Dockerfile.streamlit .

# 4. Deploy FastAPI
gcloud run deploy spam-fastapi \
  --image gcr.io/YOUR_PROJECT_ID/spam-fastapi \
  --platform managed \
  --region us-central1 \
  --allow-unauthenticated \
  --port 8000

# 5. Deploy Streamlit
gcloud run deploy spam-streamlit \
  --image gcr.io/YOUR_PROJECT_ID/spam-streamlit \
  --platform managed \
  --region us-central1 \
  --allow-unauthenticated \
  --port 8501
```

Url: https://spam-streamlit-471773405493.us-central1.run.app/
