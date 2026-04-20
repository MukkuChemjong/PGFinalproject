# =============================================================================
# Google Cloud Run Deployment Commands
# Project ID: spam-email-493817
# Run these from inside your spam_app/ folder
# =============================================================================

# ── Step 0: Make sure you're authenticated and project is set ─────────────────
gcloud auth login
gcloud config set project spam-email-493817

# ── Step 1: Enable required APIs (only needed once) ───────────────────────────
gcloud services enable cloudbuild.googleapis.com run.googleapis.com containerregistry.googleapis.com

# ── Step 2: Build & push FastAPI image using Cloud Build ──────────────────────
# gcloud builds submit sends your folder as the build context
# --config tells it to use a specific Dockerfile via substitution

gcloud builds submit \
  --tag gcr.io/spam-email-493817/spam-fastapi \
  --gcs-log-dir gs://spam-email-493817_cloudbuild/logs \
  -f Dockerfile.api \
  .

# NOTE: if -f still errors, use this alternative (inline cloudbuild.yaml):
# Create a file called cloudbuild-api.yaml (see below) and run:
# gcloud builds submit --config cloudbuild-api.yaml .

# ── Step 3: Build & push Streamlit image ──────────────────────────────────────
gcloud builds submit \
  --tag gcr.io/spam-email-493817/spam-streamlit \
  -f Dockerfile.streamlit \
  .

# ── Step 4: Deploy FastAPI to Cloud Run ───────────────────────────────────────
gcloud run deploy spam-fastapi \
  --image gcr.io/spam-email-493817/spam-fastapi \
  --platform managed \
  --region us-central1 \
  --allow-unauthenticated \
  --port 8000 \
  --memory 512Mi

# ── Step 5: Get the FastAPI URL (copy it for next step) ───────────────────────
gcloud run services describe spam-fastapi \
  --region us-central1 \
  --format "value(status.url)"

# ── Step 6: Deploy Streamlit (replace FASTAPI_URL with the URL from Step 5) ───
gcloud run deploy spam-streamlit \
  --image gcr.io/spam-email-493817/spam-streamlit \
  --platform managed \
  --region us-central1 \
  --allow-unauthenticated \
  --port 8501 \
  --memory 512Mi \
  --set-env-vars API_BASE=FASTAPI_URL_HERE
