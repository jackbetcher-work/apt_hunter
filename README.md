# apt_hunter

An email-first NYC apartment-search service powered by a **Gemini two-agent ReAct pipeline** (`CandidateSearcherAgent` -> `SchedulerAgent`), designed to run hands-free on **Google Cloud Run** + **Cloud Scheduler**.

Zero heavy frameworks beyond Python 3.13, `pyyaml`, and `requests`.

## How You Interact With It (100% Over Email)

Once deployed to Cloud Run, you never need a CLI:

1. **Provision a dedicated agent Gmail account (recommended)**: Give the agent its own free Gmail address (e.g., `jack.apt.agent@gmail.com`), point StreetEasy/Zillow/RentHop saved-search alerts there, and share your personal Google Calendar with it. All broker chatter stays out of your personal inbox, while you receive only curated apartment review emails and booking confirmations.
2. **Every 15 minutes**, Cloud Scheduler triggers `POST /tick` on Cloud Run:
   - **Stage 0A (Standalone Email Commands)**: Checks for any standalone emails sent strictly from your personal email (`applicant.email`). With a dedicated `AGENT_EMAIL`, no subject prefix is needed; on a shared personal Gmail, include `[apt_hunter]` in the subject. Supported natural-language commands:
     - `status` -> Queue capacity, pause state, counts, and active criteria
     - `pause` / `resume` -> Pause or resume automated searching and broker outreach
     - Forward/paste any listing URL or text -> Adds the unit, runs NYC Open Data building checks, and scores it
     - `Bump max rent to $5,800` / `Add Gramercy` / `Set review queue size to 3` -> Updates `memory/constraints.yaml` and re-scores active units
     - `Remember I hate ground floor and love exposed brick` -> Saves & compacts preference memories (auto-triggers Gemini semantic compaction at threshold)
     - `compact memories` -> Runs Gemini-powered semantic compaction (merges differently worded duplicates, resolves subtle contradictions across `memory/learnings.md` and `memory/feedback_signals.yaml`, re-scores active units if signals change, and falls back to deterministic compaction when offline)
     - `viewings` / `top 5` / `help`
   - **Stage 0B (Inbox Review Gate)**: Scans all open `[apt_hunter] Review #<id>` threads in your inbox for your replies.
     - Reply **`book`** (e.g., *"Love the light and quiet rear bedroom, book Thursday at 6pm!"*) -> Gemini extracts your preferences, auto-sends the booking confirmation email to the broker, creates the Google Calendar viewing event, and replies to confirm.
     - Reply **`pass`** or **`reject`** with why you disliked it -> marks the unit rejected, extracts your dislikes into sanitized/compacted memories, re-scores open listings, and frees a slot in your inbox review queue.
     - Reply with general comments -> saves sanitized, deduplicated, compacted memories into `memory/learnings.md` and `memory/feedback_signals.yaml` and frees the slot.
     - **Automatic semantic compaction**: After review-reply or `remember` feedback ingestions, Gemini semantic compaction runs automatically whenever stored entries exceed `15` (and grew since last compaction) or after every `5` feedback ingestions (configurable under `memory:` in `memory/constraints.yaml`), before active listings are re-scored.
     - **Sliding-window N-slot backpressure**: If `N` unreviewed apartment emails (configured via `scoring.top_candidates` in `memory/constraints.yaml`, default `5`) are still waiting in your inbox, the service pauses immediately without contacting extra brokers until you reply to at least one email.
   - **Stage 1 (`CandidateSearcherAgent`)**: Scoped strictly to discovery, alert ingestion, scoring, NYC Open Data building vetting (HPD violations, bedbugs, 311), and in-loop `inspect_memories` / `compact_memories` (Gemini semantic compaction with automatic deterministic fallback). Hands a ranked shortlist + broker replies to the Scheduler.
   - **Stage 2 (`SchedulerAgent`)**: Checks your Google Calendar open tour slots, sends direct clarification emails (`send_clarification_email`, hard-blocked on PII) to brokers for missing details (e.g., bathroom count or open viewing hours), updates confirmed visitation slots, and queues **1 individual review email per ready apartment** into your inbox (labeled `apt-hunter/review`, swapped to `apt-hunter/reviewed` once processed) until `N` slots are filled.
3. **Model Armor incoming-email defense**: Every incoming email (saved-search alerts, broker replies, and forwarded listings) is screened through Google Cloud **Model Armor** (`:sanitizeUserPrompt`, fail-closed, cached per message ID in SQLite) before any parser or Gemini agent sees it. Emails flagged for prompt injection, jailbreaks, or malicious URIs are quarantined (redacted, labeled `apt-hunter/quarantined` in Gmail, and logged in SQLite).
4. **Cloud Run State Persistence**: Before each `/tick`, the service syncs `data/apt_hunter.db`, `data/google_token.json`, and `memory/` from a private GCS bucket; after each `/tick`, it checkpoints SQLite WAL and uploads updated state back to GCS (running with `--max-instances=1 --concurrency=1`).

## One-Time Setup & Cloud Run Deployment

### Step 1: Configure your search criteria and `.env`
Edit `memory/constraints.yaml`, `memory/preferences.md`, and `memory/profile.yaml` with your NYC search criteria and personal Gmail address, then create `.env`:

```bash
cp .env.example .env
```

Add your personal `GEMINI_API_KEY` from Google AI Studio (`https://aistudio.google.com/apikey`).

### Step 2: Create personal Google OAuth credentials & authorize once
1. In your personal Google Cloud project, enable the **Gmail API** and **Google Calendar API**.
2. Configure the OAuth consent screen (**External**, add your personal Gmail under **Test users**).
3. Create an **OAuth client ID** of type **Desktop app** and save it as `credentials.json` in this directory (gitignored).
4. Run the one-time OAuth bootstrap locally to generate `data/google_token.json`:

```bash
python3 -m apt_hunter auth
# On a remote SSH workstation / Cloudtop without localhost forwarding:
python3 -m apt_hunter auth --manual
```

### Step 3: Deploy via GitHub Actions (Recommended) or Local CLI

Pushing to `main` (or triggering **Actions -> Test & Deploy to Cloud Run -> Run workflow**) runs the full unit test suite and deploys via [deploy/deploy_cloud_run.sh](deploy/deploy_cloud_run.sh) using [.github/workflows/deploy.yml](.github/workflows/deploy.yml).

Configure these **GitHub Repository Secrets** under **Settings -> Secrets and variables -> Actions**:
- **GCP auth (choose one)**:
  - Recommended keyless Workload Identity Federation: `GCP_WORKLOAD_IDENTITY_PROVIDER` and `GCP_SERVICE_ACCOUNT`
  - Or Service Account JSON key: `GCP_SA_KEY`
- **Bootstrap runtime secrets** (needed on first deploy or when rotating; subsequent deploys reuse existing GCP Secret Manager versions automatically):
  - `GEMINI_API_KEY`: Your Gemini API key
  - `GOOGLE_CREDENTIALS_JSON`: Full contents of `credentials.json`
  - `GOOGLE_TOKEN_JSON`: Full contents of `data/google_token.json` (generated once via `python3 -m apt_hunter auth --manual`)
- **Optional**: `NYC_OPEN_DATA_APP_TOKEN`

Optional **GitHub Repository Variables** (defaults already match your sandbox config):
- `GCP_PROJECT_ID`, `GCP_REGION`, `CLOUD_RUN_SERVICE`, `STATE_GCS_BUCKET`, `GEMINI_MODEL`, `AGENT_EMAIL`, `OWNER_CALENDAR_ID`, `MODEL_ARMOR_LOCATION`, `MODEL_ARMOR_TEMPLATE_ID`.

Or deploy directly from your workstation:
```bash
PROJECT_ID=your-personal-gcp-project ./deploy/deploy_cloud_run.sh
```

This creates the private GCS state bucket, enables required Google APIs, provisions a **Google Cloud Model Armor** template (`apt-hunter-email-guard` with prompt-injection/jailbreak and malicious-URI filtering enforced fail-closed), syncs your Gemini key and Google OAuth JSONs to Secret Manager, deploys the container to Cloud Run (`--max-instances=1 --concurrency=1 --no-allow-unauthenticated`), and schedules a 15-minute Cloud Scheduler job calling `POST /tick` via OIDC.

### Local Server Run (Optional)
```bash
python3 -m apt_hunter serve
```

Endpoints:
- `GET /healthz`: Liveness probe (`200 {"status": "ok"}`)
- `GET /status`: Inbox queue capacity, backpressure state, memory stats, and DB counts
- `POST /tick`: Run one full orchestration cycle (supports optional `{"top_n": 5, "max_steps": 12}`)

## Running Tests

```bash
python3 -m unittest discover -s tests -v
```
