#!/usr/bin/env bash
set -euo pipefail

# Idempotent Cloud Run + Cloud Scheduler + GCS State + Secret Manager deployment script.
# Prerequisites:
#   1. gcloud CLI authenticated (`gcloud auth login`)
#   2. Local `.env` with GEMINI_API_KEY set
#   3. Local `credentials.json` (Desktop OAuth client from personal GCP project)
#   4. Local `data/google_token.json` created via `python3 -m apt_hunter auth`

# Load optional config values from .env if not already exported in the environment.
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

load_env_var() {
  local key="$1"
  if [[ -z "${!key:-}" && -f ".env" ]]; then
    local val
    val="$(grep -E "^${key}=" .env | head -n1 | cut -d= -f2- | tr -d "\"'")" || true
    if [[ -n "${val}" ]]; then
      export "${key}=${val}"
    fi
  fi
}

load_env_var GEMINI_API_KEY
load_env_var GEMINI_MODEL
load_env_var AGENT_EMAIL
load_env_var GOOGLE_CALENDAR_ID
load_env_var OWNER_CALENDAR_ID
load_env_var STATE_GCS_BUCKET
load_env_var NYC_OPEN_DATA_APP_TOKEN
load_env_var MODEL_ARMOR_LOCATION
load_env_var MODEL_ARMOR_TEMPLATE_ID
load_env_var MODEL_ARMOR_TEMPLATE

PROJECT_ID="${PROJECT_ID:-$(gcloud config get-value project 2>/dev/null || true)}"
REGION="${REGION:-us-east1}"
SERVICE_NAME="${SERVICE_NAME:-apt-hunter}"
STATE_GCS_BUCKET="${STATE_GCS_BUCKET:-${PROJECT_ID}-apt-hunter-state}"
MODEL_ARMOR_LOCATION="${MODEL_ARMOR_LOCATION:-us-east4}"
MODEL_ARMOR_TEMPLATE_ID="${MODEL_ARMOR_TEMPLATE_ID:-apt-hunter-email-guard}"
SCHEDULE="${SCHEDULE:-*/15 * * * *}"
TIME_ZONE="${TIME_ZONE:-America/New_York}"
SA_NAME="${SA_NAME:-apt-hunter-sa}"

if [[ -z "${PROJECT_ID}" ]]; then
  echo "Error: Set PROJECT_ID or run 'gcloud config set project <your-project-id>'." >&2
  exit 1
fi

SA_EMAIL="${SA_NAME}@${PROJECT_ID}.iam.gserviceaccount.com"

echo "==> Enabling required GCP APIs on ${PROJECT_ID}..."
gcloud services enable \
  run.googleapis.com \
  cloudbuild.googleapis.com \
  cloudscheduler.googleapis.com \
  secretmanager.googleapis.com \
  storage.googleapis.com \
  modelarmor.googleapis.com \
  generativelanguage.googleapis.com \
  gmail.googleapis.com \
  calendar-json.googleapis.com \
  --project="${PROJECT_ID}"

echo "==> Ensuring service account ${SA_EMAIL} exists..."
if ! gcloud iam service-accounts describe "${SA_EMAIL}" --project="${PROJECT_ID}" >/dev/null 2>&1; then
  gcloud iam service-accounts create "${SA_NAME}" \
    --display-name="apt_hunter Cloud Run Service Account" \
    --project="${PROJECT_ID}"
fi

echo "==> Ensuring private GCS state bucket gs://${STATE_GCS_BUCKET} exists..."
if ! gcloud storage buckets describe "gs://${STATE_GCS_BUCKET}" --project="${PROJECT_ID}" >/dev/null 2>&1; then
  gcloud storage buckets create "gs://${STATE_GCS_BUCKET}" \
    --project="${PROJECT_ID}" \
    --location="${REGION}" \
    --uniform-bucket-level-access \
    --public-access-prevention
fi
gcloud storage buckets add-iam-policy-binding "gs://${STATE_GCS_BUCKET}" \
  --member="serviceAccount:${SA_EMAIL}" \
  --role="roles/storage.objectAdmin" \
  --project="${PROJECT_ID}" >/dev/null

upsert_secret() {
  local name="$1"
  local file_path="$2"
  if ! gcloud secrets describe "${name}" --project="${PROJECT_ID}" >/dev/null 2>&1; then
    gcloud secrets create "${name}" --replication-policy="automatic" --project="${PROJECT_ID}"
  fi
  gcloud secrets versions add "${name}" --data-file="${file_path}" --project="${PROJECT_ID}" >/dev/null
  gcloud secrets add-iam-policy-binding "${name}" \
    --member="serviceAccount:${SA_EMAIL}" \
    --role="roles/secretmanager.secretAccessor" \
    --project="${PROJECT_ID}" >/dev/null
}

ensure_secret_exists_or_upsert() {
  local name="$1"
  local file_path="$2"
  local hint="$3"
  if [[ -n "${file_path}" && -f "${file_path}" ]]; then
    upsert_secret "${name}" "${file_path}"
    return 0
  fi
  if gcloud secrets describe "${name}" --project="${PROJECT_ID}" >/dev/null 2>&1; then
    echo "    Reusing existing Secret Manager secret '${name}'."
    gcloud secrets add-iam-policy-binding "${name}" \
      --member="serviceAccount:${SA_EMAIL}" \
      --role="roles/secretmanager.secretAccessor" \
      --project="${PROJECT_ID}" >/dev/null
    return 0
  fi
  echo "Error: Secret '${name}' not found in Secret Manager and local input missing. ${hint}" >&2
  exit 1
}

echo "==> Syncing secrets with Secret Manager..."
TMP_KEY=""
trap '[[ -n "${TMP_KEY}" ]] && rm -f "${TMP_KEY}"' EXIT
if [[ -n "${GEMINI_API_KEY:-}" ]]; then
  TMP_KEY="$(mktemp)"
  printf '%s' "${GEMINI_API_KEY}" > "${TMP_KEY}"
fi
ensure_secret_exists_or_upsert "apt-hunter-gemini-key" "${TMP_KEY}" "Set GEMINI_API_KEY in .env or GitHub Secrets."
ensure_secret_exists_or_upsert "apt-hunter-google-creds" "credentials.json" "Provide credentials.json locally or GOOGLE_CREDENTIALS_JSON in GitHub Secrets."
ensure_secret_exists_or_upsert "apt-hunter-google-token" "data/google_token.json" "Run 'python3 -m apt_hunter auth' locally or set GOOGLE_TOKEN_JSON in GitHub Secrets."

echo "==> Ensuring Model Armor template ${MODEL_ARMOR_TEMPLATE_ID} (${MODEL_ARMOR_LOCATION}) exists..."
if ! gcloud model-armor templates describe "${MODEL_ARMOR_TEMPLATE_ID}" \
  --project="${PROJECT_ID}" \
  --location="${MODEL_ARMOR_LOCATION}" >/dev/null 2>&1; then
  gcloud model-armor templates create "${MODEL_ARMOR_TEMPLATE_ID}" \
    --project="${PROJECT_ID}" \
    --location="${MODEL_ARMOR_LOCATION}" \
    --basic-config-filter-enforcement=enabled \
    --pi-and-jailbreak-filter-settings-enforcement=enabled \
    --pi-and-jailbreak-filter-settings-confidence-level=medium-and-above \
    --malicious-uri-filter-settings-enforcement=enabled
fi

gcloud projects add-iam-policy-binding "${PROJECT_ID}" \
  --member="serviceAccount:${SA_EMAIL}" \
  --role="roles/modelarmor.user" >/dev/null

MODEL_ARMOR_TEMPLATE="${MODEL_ARMOR_TEMPLATE:-projects/${PROJECT_ID}/locations/${MODEL_ARMOR_LOCATION}/templates/${MODEL_ARMOR_TEMPLATE_ID}}"

echo "==> Deploying ${SERVICE_NAME} to Cloud Run (${REGION})..."
gcloud run deploy "${SERVICE_NAME}" \
  --project="${PROJECT_ID}" \
  --region="${REGION}" \
  --source="." \
  --service-account="${SA_EMAIL}" \
  --no-allow-unauthenticated \
  --max-instances=1 \
  --concurrency=1 \
  --timeout=300 \
  --memory=512Mi \
  --set-env-vars="STATE_GCS_BUCKET=${STATE_GCS_BUCKET},GEMINI_MODEL=${GEMINI_MODEL:-gemini-2.5-pro},AGENT_EMAIL=${AGENT_EMAIL:-},GOOGLE_CALENDAR_ID=${GOOGLE_CALENDAR_ID:-primary},OWNER_CALENDAR_ID=${OWNER_CALENDAR_ID:-},NYC_OPEN_DATA_APP_TOKEN=${NYC_OPEN_DATA_APP_TOKEN:-},MODEL_ARMOR_TEMPLATE=${MODEL_ARMOR_TEMPLATE},MODEL_ARMOR_FAIL_CLOSED=true,MODEL_ARMOR_REQUIRED=true" \
  --set-secrets="GEMINI_API_KEY=apt-hunter-gemini-key:latest,GOOGLE_CREDENTIALS_JSON=apt-hunter-google-creds:latest,GOOGLE_TOKEN_JSON=apt-hunter-google-token:latest"

SERVICE_URL="$(gcloud run services describe "${SERVICE_NAME}" --project="${PROJECT_ID}" --region="${REGION}" --format='value(status.url)')"
echo "==> Service deployed at: ${SERVICE_URL}"

echo "==> Granting Cloud Run Invoker to ${SA_EMAIL} for Cloud Scheduler OIDC..."
gcloud run services add-iam-policy-binding "${SERVICE_NAME}" \
  --project="${PROJECT_ID}" \
  --region="${REGION}" \
  --member="serviceAccount:${SA_EMAIL}" \
  --role="roles/run.invoker" >/dev/null

JOB_NAME="${SERVICE_NAME}-tick"
echo "==> Creating/updating Cloud Scheduler job ${JOB_NAME} (${SCHEDULE}, ${TIME_ZONE})..."
if gcloud scheduler jobs describe "${JOB_NAME}" --project="${PROJECT_ID}" --location="${REGION}" >/dev/null 2>&1; then
  gcloud scheduler jobs update http "${JOB_NAME}" \
    --project="${PROJECT_ID}" \
    --location="${REGION}" \
    --schedule="${SCHEDULE}" \
    --time-zone="${TIME_ZONE}" \
    --uri="${SERVICE_URL}/tick" \
    --http-method=POST \
    --oidc-service-account-email="${SA_EMAIL}" \
    --oidc-token-audience="${SERVICE_URL}"
else
  gcloud scheduler jobs create http "${JOB_NAME}" \
    --project="${PROJECT_ID}" \
    --location="${REGION}" \
    --schedule="${SCHEDULE}" \
    --time-zone="${TIME_ZONE}" \
    --uri="${SERVICE_URL}/tick" \
    --http-method=POST \
    --oidc-service-account-email="${SA_EMAIL}" \
    --oidc-token-audience="${SERVICE_URL}"
fi

echo ""
echo "Deployment complete!"
echo "  Cloud Run URL:   ${SERVICE_URL}"
echo "  Scheduler job:   ${JOB_NAME} (${SCHEDULE} ${TIME_ZONE})"
echo "  GCS State:       gs://${STATE_GCS_BUCKET}/apt_hunter/"
echo "  Model Armor:     ${MODEL_ARMOR_TEMPLATE} (fail-closed, required)"
echo ""
echo "Trigger an immediate tick to test:"
echo "  gcloud scheduler jobs run ${JOB_NAME} --project=${PROJECT_ID} --location=${REGION}"
