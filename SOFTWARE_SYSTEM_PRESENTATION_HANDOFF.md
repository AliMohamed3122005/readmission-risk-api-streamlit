# Software System Presentation Handoff

Audit scope: software implementation only (API, Streamlit interface, service integration, and deployment). Model training and experiments are mentioned only to explain the deployed artifact. This audit uses the Desktop checkout at `C:\Users\Ali\Desktop\Heart-Disease-Classification\depi-hospital-readmission-mlops-main`, which contains `app/gui.py` and the 26-feature API. No source code or deployment settings were changed.

Evidence labels used below:

- **Implemented**: present in the inspected source.
- **Verified live**: checked against the public service on 6 December 2026.
- **NOT VERIFIED**: not established by the source or live checks made for this handoff.

## 1. Project Overview

This repository contains a FastAPI inference service and a Streamlit web GUI. The GUI is the user-facing website for this checkout; there is no separate React, Vue, Angular, or static website implementation in the repository. Both services are deployed separately on Railway and communicate over HTTP.

The API loads the supplied XGBoost artifact at process startup, validates an encounter request, constructs the artifact's 26 columns in its stored order, gets a score, applies a threshold and risk band, logs the encoded feature vector locally, and returns JSON. The Streamlit GUI sends the request and renders the returned score, band, and threshold status.

**Live production endpoints verified:**

- API: <https://readmission-risk-api-streamlit-production.up.railway.app>
- Streamlit GUI: <https://readmission-risk-streamlit-production.up.railway.app>

The project describes itself as an educational risk-ranking prototype. The score is not a calibrated probability or diagnosis.

## 2. System Architecture

### Components and responsibilities

| Component | Implementation | Responsibility |
|---|---|---|
| User interface | Streamlit, `app/gui.py` | Collect encounter values, submit the request, and show results/errors. |
| Inference API | FastAPI, `app/main.py` | Validate request shape and value ranges; expose health, metadata, schema, and prediction endpoints. |
| Feature adapter and model loader | Python/pandas/joblib, `app/predictor.py` | Load/check the artifact, map API-friendly values to the 26 ordered columns, calculate derived inputs, and score. |
| Model artifact | `models/readmission_xgboost.joblib` | Persisted XGBoost model and its feature/threshold/metadata bundle. |
| Monitoring record | `monitoring/predictions_log.jsonl` at runtime | Append prediction ID, timestamp, model version, score, threshold, and encoded inputs. |

The Streamlit GUI is a browser-accessible web application, but it is **not a separate website frontend implementation**. A separate website source, additional pages, charts, or a browser-side API client were not found in this repository.

## 3. Backend API

### Framework, entry point, and startup

- **Framework:** FastAPI with Pydantic 2 request/response models; Uvicorn is the ASGI server. Dependencies are in `requirements.txt`.
- **Entry point:** `app/main.py` defines `app = FastAPI(...)`. The local run command in `README.md` is `uvicorn app.main:app --reload`.
- **Initialization:** importing `app.main` imports `app.predictor`; that module resolves `READMISSION_MODEL_PATH` or defaults to `models/readmission_xgboost.joblib`, loads the joblib artifact immediately, and checks its feature names against the 26-feature schema (`app/predictor.py`, artifact initialization and `EXPECTED_FEATURES`). A missing or incompatible artifact raises an error during startup/import.
- **Deployed model:** the public API reports a model version based on artifact SHA-256. Its `/health` response was verified as `{"status":"ok","n_features":26}`.
- **Feature order:** `FEATURES` is read from the artifact. `build_row()` initializes all expected columns and returns the DataFrame with `columns=FEATURES`; this preserves artifact order (`app/predictor.py`, `build_row`). The API is not accepting 26 raw GUI controls: it accepts a smaller, friendlier payload and derives/encodes the model inputs.
- **Input validation:** `Patient` in `app/main.py` enforces required fields, numeric bounds, categorical literals, supported medications, and threshold range. Invalid/missing fields are rejected by FastAPI/Pydantic with HTTP 422.
- **Inference:** `predict()` converts the validated model to a dict, calls `build_row()`, `score_row()`, resolves the threshold, classifies the risk band, logs the prediction, then returns a `Prediction` response model.
- **Output:** `Prediction` includes `prediction_id`, `model_version`, `risk_score`, `flagged`, `risk_band`, `threshold_used`, `threshold_name`, and `disclaimer` (`app/main.py`, `Prediction`).
- **CORS:** `CORSMiddleware` permits all origins, methods, and headers (`app/main.py`, middleware registration). The current Streamlit integration makes a server-side Python HTTP request, so browser CORS is not needed for that path.
- **Health monitoring:** `/health` only reports application status and feature count. It is not a dependency/readiness probe beyond the fact that the process imported and loaded the model. Prediction logging is best-effort; `log_prediction()` suppresses filesystem `OSError` so logging does not fail a prediction (`app/predictor.py`).
- **Error behavior:** validation errors are handled by FastAPI/Pydantic (422). The GUI handles HTTP errors and connection/time-out errors. The API has no explicit custom exception handler for inference failures; unexpected server errors use FastAPI's normal 500 behavior.

### The 26 model columns

The inspected `app/predictor.py` declares the following required feature set in `EXPECTED_FEATURES`; the actual order is read from the artifact and retained by `build_row()`:

`number_diagnoses`, `discharge_disposition_id_2`, `discharge_disposition_id_1`, `number_inpatient`, `time_in_hospital`, `any_prior_inpatient`, `service_utilization`, `age`, `medications_per_hospital_day`, `num_medications`, `number_emergency`, `number_outpatient`, `diabetesMed`, `any_prior_emergency`, `discharge_disposition_id_28`, `insulin`, `diag_1_Respiratory`, `numchange`, `num_lab_procedures`, `discharge_disposition_id_10`, `any_prior_outpatient`, `diag_1_Injury`, `diag_1_Circulatory`, `change`, `repaglinide`, and `num_procedures`.

`build_row()` computes service utilization, prior-visit indicator flags, and medications per hospital day. Only `insulin` and `repaglinide` are present among medication indicators in this artifact; other medication names fail validation. Accepted diagnosis/discharge categories that have no corresponding model indicator are accepted by the API but their one-hot block remains zero; see “Missing / Incomplete Features” for the resulting compatibility caveat.

## 4. API Endpoints

The production URL prefix is `https://readmission-risk-api-streamlit-production.up.railway.app`. `/docs` and `/openapi.json` are generated by FastAPI; they are not handwritten handlers.

### `GET /health`

- **Purpose:** lightweight liveness response.
- **Input:** none.
- **Response:** `{"status":"ok","n_features":26}` (verified live).
- **Frontend use:** GUI does not call it automatically; it is useful to operators for a manual check.

### `GET /model-info`

- **Purpose:** report model identity, artifact checksum, optional training metadata, thresholds, prevalence, saved test metrics, and disclaimer.
- **Input:** none.
- **Response shape:** `model`, `model_version`, `model_artifact_sha256`, `dataset_version`, `mlflow_run_id`, `training_code_sha256`, `git_revision`, `thresholds`, `train_prevalence`, `test_metrics`, `disclaimer`.
- **Frontend use:** GUI does not call it. Operators can use it to inspect which artifact is loaded.
- **Live verification:** endpoint responded successfully; production returned model version `artifact-sha256:e0095190c4e7df2e1a5a457c5210564539bde77a55b80bb8075cd4e5fb973665` and thresholds `recall60=0.4763149917`, `max_f1=0.5701221228`.

### `GET /schema`

- **Purpose:** provide dropdown options, supported medications, preset defaults, and thresholds.
- **Input:** none.
- **Response shape:** `dropdowns`, `medications`, `defaults`, `thresholds`, `request_schema`.
- **Frontend use:** GUI currently does **not** fetch this endpoint; choices and labels are hard-coded in `app/gui.py`.
- **Live verification:** returned HTTP 200.

### `POST /predict`

- **Purpose:** score one encounter, classify the returned score, compare it with a review threshold, and append a monitoring event.
- **Input:** JSON matching `Patient`. Required: `age` (1–10 decade band), `time_in_hospital` (1–14 days), `number_inpatient` (0–12), `discharge_disposition_id` (one of 1, 2, 7, 10, 18, 27, 28). `include_additional_details=false` selects a fixed minimum baseline; `true` uses submitted optional values; omitted preserves legacy defaults. See `Patient`, `OPTIONAL_MINIMUMS`, and `DEFAULTS`.
- **Response shape:** the eight fields listed above under Backend API.
- **Frontend use:** this is the only API route called by the Streamlit GUI.

Example request (synthetic values, the GUI's minimal request):

```http
POST /predict
Content-Type: application/json
```

```json
{
  "age": 8,
  "time_in_hospital": 6,
  "number_inpatient": 2,
  "discharge_disposition_id": 2,
  "threshold": "recall60"
}
```

The same request was sent to production on 6 December 2026. Example response (the prediction ID is generated anew on every call):

```json
{
  "prediction_id": "<generated UUID>",
  "model_version": "artifact-sha256:e0095190c4e7df2e1a5a457c5210564539bde77a55b80bb8075cd4e5fb973665",
  "risk_score": 0.7725,
  "flagged": true,
  "risk_band": "High",
  "threshold_used": 0.4763,
  "threshold_name": "recall60",
  "disclaimer": "Risk ranking tool, not a diagnosis. The score is not a probability of readmission. Use it to prioritise patients, together with clinical judgment."
}
```

### `GET /docs` and `GET /openapi.json`

- **Purpose:** interactive Swagger UI and machine-readable OpenAPI schema.
- **Input:** none.
- **Response:** HTML at `/docs`; JSON at `/openapi.json`.
- **Frontend use:** not called by the GUI. Both returned HTTP 200 during the live check.

## 5. GUI Application

- **Framework:** Streamlit, in `app/gui.py`; theme settings are in `.streamlit/config.toml`.
- **Layout:** clinic-style header/logo, title and caption, two-column encounter form and explanatory panel, then a result section after submission (`app/gui.py`, page configuration, layout, and result rendering).
- **Required visible fields:** age band, length of stay, prior inpatient visits, discharge destination. These map to the four required `Patient` fields.
- **Additional encounter details:** optionally entered by enabling “Enter additional encounter details”: prior outpatient visits, prior emergency visits, lab procedures, procedures, diagnoses count, medications count, medication dose changes, whether medication changed, whether diabetes medication was prescribed, primary diagnosis, and diabetes medications.
- **Form defaults:** the GUI sends the four required values, `threshold="recall60"`, and `include_additional_details=false` when details are disabled. The API uses `OPTIONAL_MINIMUMS` in that mode. When enabled, the GUI submits the entered optional values and `include_additional_details=true`.
- **Input validation:** Streamlit number inputs constrain the visible numeric ranges; the API remains the authoritative validator. Length of stay has minimum 1 and maximum 14. The API independently validates every posted field.
- **API communication:** `post_prediction()` sends JSON using Python `urllib.request` to `<API_URL>/predict`, with a 20-second timeout (`app/gui.py`, `post_prediction`).
- **Loading and errors:** request execution is synchronous; no explicit spinner/progress indicator is implemented. HTTP error messages are shown from the API detail when parseable; URL/timeout/socket failures show a connection message.
- **Result:** displays score to three decimals, risk band, and whether the score meets the selected threshold. The interface notes that the score is not a probability or diagnosis.
- **Risk calculation:** API's `risk_band()` assigns Low below 0.40, Medium from 0.40 to below 0.60, and High at/above 0.60. API's `flagged` value is whether score >= chosen threshold; default `recall60` threshold on the live artifact is about 0.4763. These two labels answer different questions.
- **Reset:** “New review” calls `reset_review()` to clear form keys from Streamlit session state.
- **Clinical disclaimer:** the side panel and result text state that this is an educational tool, not a validated clinical decision system; the API also returns its disclaimer.

## 6. Website / Frontend

The inspected repository contains no separate website frontend code. `app/gui.py` is the only inspected end-user interface and is a Streamlit application served as a web page. The README describes the API and Streamlit GUI; the README's “Deploy the website to the cloud” section is a deployment proposal, not evidence of an independently implemented website.

Consequently, separate website pages, a frontend framework such as React, browser-side API calls, charts, and separate website hosting configuration are **NOT PRESENT / NOT VERIFIED** in this repository. For the presentation, label the user-facing layer as “Streamlit GUI (web interface)”, not “GUI + separate website”.

## 7. API-GUI Integration

`api_base_url()` in `app/gui.py` selects the API base URL in this order:

1. Environment variable `READMISSION_API_URL`.
2. Streamlit secret with the same key.
3. Local fallback `http://127.0.0.1:8000`.

Trailing slashes are removed. The GUI builds the request from its fields, adds the default threshold `recall60` and an `include_additional_details` flag, includes optional fields only when enabled, then sends `POST /predict`. With `false`, the API replaces optional values with minimums; the fixed baseline can still affect the score. Legacy clients that omit the flag retain their previous defaults. The GUI does not call `/schema` to populate its UI, and it does not call `/health` or `/model-info` before a prediction.

**Production check:** the public Streamlit URL returned HTTP 200; the Railway deployment in the prior deployment task used the separate API URL as `READMISSION_API_URL`. A synthetic production prediction was also successfully submitted directly to the API. The GUI-to-API path was exercised through the deployed interface during deployment verification and displayed the returned score and risk band. The relevant deployed configuration value is not committed in the repository.

## 8. API-Website Integration

There is no separate website implementation to document. The Streamlit GUI is the only website-like frontend in the inspected source, and its integration is described above. A second web frontend/API integration is therefore **NOT APPLICABLE / NOT FOUND**.

## 9. Deployment & Infrastructure

### API

- **Platform/URL:** Railway; `https://readmission-risk-api-streamlit-production.up.railway.app` (live `/health`, `/docs`, `/openapi.json`, `/schema`, and `/predict` checked on 6 December 2026).
- **Runtime:** `requirements.txt` includes FastAPI, Uvicorn, Pydantic, XGBoost, scikit-learn, pandas, and joblib. The documented local command is `uvicorn app.main:app --reload`.
- **Production start command and port:** **NOT VERIFIED from this checkout's deployment files.** No `Procfile`, `railway.json`, or Dockerfile is present in the inspected root. Railway dashboard/runtime configuration is external to the repo. Do not copy the GUI start command to the API service.
- **Environment variables:** `READMISSION_MODEL_PATH` is optional; if absent, the API uses `models/readmission_xgboost.joblib`. The deployed API URL is consumed by the GUI as `READMISSION_API_URL`.
- **Health status:** live response `{"status":"ok","n_features":26}` verified.

### Streamlit GUI

- **Platform/URL:** separate Railway service, `https://readmission-risk-streamlit-production.up.railway.app` (HTTP 200 verified; Railway service was shown Online during deployment verification).
- **Build command:** `pip install -r requirements-gui.txt` (deployment configuration verified in the Railway deployment task; not stored in a repo Railway config file).
- **Start command:** `streamlit run app/gui.py --server.address 0.0.0.0 --server.port $PORT` (verified in the Railway deployment task).
- **Environment variable:** `READMISSION_API_URL=https://readmission-risk-api-streamlit-production.up.railway.app` was set for the Streamlit service during deployment; the value is deployment configuration, not source code.
- **Dependencies:** root `requirements-gui.txt` includes root `requirements.txt` plus Streamlit; `app/requirements.txt` separately contains Streamlit and matches the README's Community Cloud app-root dependency setup.

### Separate website

No separate website build or hosting configuration was found. The README suggests Vercel for API and Streamlit Community Cloud for the GUI, but these are documented alternatives and conflict with the verified current Railway deployment. No `vercel.json` is present.

### Deployment files inspected

- `requirements.txt`, `requirements-gui.txt`, and `app/requirements.txt` exist.
- `.streamlit/config.toml` exists and sets a dark theme.
- `Procfile`, `railway.json`, `vercel.json`, `.env.example`, and Docker files were not present at repository root (or elsewhere in the relevant application source search).
- `.env` files and actual credentials were not read or included. No secrets are reproduced here.
- **Persistence caveat:** predictor writes to a local JSONL file. A persistent Railway volume was not verified; durability of production prediction logs is therefore **NOT VERIFIED**.

## 10. Technologies & Dependencies

| Layer | Technologies in source/deployment |
|---|---|
| API | Python, FastAPI, Pydantic, Uvicorn |
| Inference adapter | pandas, joblib, scikit-learn interface (`predict_proba`) |
| Model runtime | XGBoost artifact (`models/readmission_xgboost.joblib`) |
| GUI | Streamlit, Python standard-library `urllib` and `json` |
| Service hosting | Railway (production API and GUI, verified in deployment session) |
| API docs | FastAPI-generated Swagger UI and OpenAPI schema |
| Tests | pytest, FastAPI TestClient, httpx (see `tests/test_api.py`) |

`requirements-gui.txt` includes the full API `requirements.txt` in addition to Streamlit. `app/requirements.txt` is a smaller Streamlit-only dependency list intended for the README's alternate Community Cloud path.

## 11. Technical Challenges & Solutions

### Verified/solved

- **Always-on hosted GUI and independent API:** the working deployment uses two Railway services from the same GitHub repository/branch. The GUI points to the backend using `READMISSION_API_URL`, so it does not depend on the developer's computer. Both public URLs are available and API health is live.
- **GUI/API request compatibility:** the GUI sends an explicit optional-details flag. Disabled mode uses the minimum baseline; enabled mode sends entered values. Requests that omit the flag retain prior API defaults. The new mode has not been deployed or live-verified.
- **Artifact/schema compatibility:** `app/predictor.py` checks for the expected 26 feature names at import time and stops on an incompatible artifact, reducing the risk of silently scoring with a different schema.
- **Vercel vs Streamlit:** README's suggested Vercel/Community Cloud path is stale relative to the verified Railway deployment. No source-level Vercel configuration is present. Current deployment uses Railway services with separate build/start settings.

### Known limitations / unresolved or not verified

- **Vercel package-size limitation:** a Vercel size failure is **NOT VERIFIED** by the checked source or evidence available for this audit; do not present it as a confirmed event.
- **Runtime configuration as code:** Railway service commands, domain, environment variable, and target-port configuration are outside the checked-in source files; the `PORT`-based GUI start command and environment variable were set on Railway but are not reproducible from a Railway config file.
- **Frontend schema drift:** the GUI hardcodes options instead of consuming `/schema`; these can drift from API-accepted values.
- **Logging persistence/privacy:** prediction log stores encoded health-related fields locally, has no configured retention/access control in the source, and Railway volume persistence was not verified.
- **Security controls:** no authentication, authorization, or rate limiting is implemented. CORS permits all origins. Do not use real patient data in this demo.
- **Readiness and UI states:** `/health` is a basic liveness endpoint. GUI request is synchronous and has no explicit loading spinner.

### Version/path mismatch that must be called out

The active audited checkout is the Desktop repository containing the Streamlit GUI and 26-feature schema, and production `/health` also reports 26. A different copy at `D:\Projects\Healthcare_Readmission-Gui\depi-hospital-readmission-mlops-main\depi-hospital-readmission-mlops-main` contains an API predictor marked for 74 features and has no GUI file or GUI requirements. That D: copy is not the source for this presentation handoff. Avoid combining its API claims with this deployed 26-feature system.

## 12. Complete User Journey

1. User opens the Railway Streamlit URL.
2. The Streamlit page shows the review form and educational disclaimer.
3. User selects an age band, enters length of stay and prior inpatient visits, and chooses discharge destination.
4. User may enable additional details. If disabled, the API substitutes minimum accepted numeric values, the Circulatory category baseline, and an empty medication list; this baseline can still affect the score.
5. On “Review encounter”, GUI maps labels to API values and sends a JSON `POST /predict` request with the mode flag to the configured API URL.
6. FastAPI validates fields and ranges. Invalid data returns a validation error that the GUI displays.
7. Predictor builds the 26-column row in artifact order and calculates derived fields; XGBoost returns a score.
8. API compares the score to the threshold (`recall60` by default), assigns a Low/Medium/High band, and attempts to append a prediction log record.
9. API returns prediction JSON. GUI shows the score, risk band, threshold status, and disclaimer.
10. User can choose “New review” to reset the form.

The score is a ranking score and must not be presented as a patient's percent probability of readmission.

## 13. Architecture Diagrams

### Component architecture

```mermaid
flowchart LR
    U[User / browser] -->|Form input| GUI[Streamlit GUI<br/>app/gui.py<br/>Railway service]
    GUI -->|HTTP POST /predict<br/>JSON via urllib| API[FastAPI API<br/>app/main.py<br/>Railway service]
    API -->|Validate Patient schema| VAL[Pydantic validation]
    VAL -->|Friendly encounter fields| PRED[Predictor<br/>app/predictor.py]
    PRED -->|Ordered 26-column row| MODEL[(XGBoost joblib artifact)]
    MODEL -->|risk score| PRED
    PRED -->|Best-effort append| LOG[(Local JSONL prediction log)]
    PRED -->|Prediction response JSON| API
    API -->|HTTP response| GUI
    GUI -->|Score, band, threshold status| U
```

### Request/response sequence

```mermaid
sequenceDiagram
    actor User
    participant GUI as Streamlit GUI
    participant API as FastAPI
    participant Pred as Predictor
    participant Model as XGBoost artifact
    User->>GUI: Enter encounter and submit
    GUI->>API: POST /predict (JSON)
    API->>API: Validate Patient fields (Pydantic)
    API->>Pred: build_row(validated payload)
    Pred->>Model: predict_proba(ordered 26-feature row)
    Model-->>Pred: risk score
    Pred->>Pred: Resolve threshold and risk band
    Pred->>Pred: Append prediction log (best effort)
    Pred-->>API: Prediction fields
    API-->>GUI: HTTP 200 JSON
    GUI-->>User: Score, risk band, threshold status, disclaimer
```

## 14. Implemented Features

- FastAPI application with `/health`, `/model-info`, `/schema`, `/predict`, and auto-generated `/docs` and `/openapi.json`.
- Startup model loading, model fingerprint/version metadata, and 26-feature compatibility check.
- Request validation and derived/one-hot feature construction.
- Default `recall60` policy, optional `max_f1` or numeric threshold, plus Low/Medium/High score bands.
- Best-effort local prediction event logging with prediction ID and model version.
- Streamlit form with required and optional encounter details, form reset, connection/API error messages, result summary, and educational disclaimer.
- Configuration of API URL via environment variable, Streamlit secrets, or local fallback.
- Separate Railway production services for API and GUI; public API and GUI endpoints were checked.
- Existing API tests in `tests/test_api.py` cover health/schema, minimal prediction, threshold options, invalid inputs, missing fields, and an optional dataset-based parity check. Test suite was **not run for this handoff**.

## 15. Missing / Incomplete Features

- A separate website implementation is absent; Streamlit is the only frontend found.
- GUI does not use `/schema`, `/model-info`, or `/health`; it hardcodes the field choices and assumes the API is ready.
- No authentication, roles, rate limiting, or patient-data access controls are present.
- No request-in-progress UI state/spinner is implemented.
- Logging durability, rotation, retention, and cloud volume persistence are not configured/verified.
- No independent structured API error model or custom error handler is implemented.
- Some categories accepted by the form/API do not have model columns in the current artifact. For primary diagnosis, only Circulatory, Injury, and Respiratory have indicators; for discharge disposition, only 1, 2, 10, and 28 have indicators. Other allowed values are effectively represented by all zeros in that feature block.
- No separately verifiable website deployment, Vercel deployment file, Docker image, or checked-in Railway configuration exists.
- Clinical validation, calibrated probabilities, clinical decision support approval, and production privacy/security review are not implemented/established by the software audit.

## 16. Recommended Presentation Slides

1. **Project software overview:** explain that the deployed product has two services: Streamlit user interface and FastAPI inference API.
2. **Architecture:** use the component diagram; emphasize the HTTP boundary between frontend and backend.
3. **API contract:** show `POST /predict`, its four required inputs, optional defaults, and response fields.
4. **Inference flow:** validation → 26-column ordered input row → saved XGBoost artifact → threshold/risk band → JSON response.
5. **GUI walkthrough:** required form, optional details, result panel, error handling, and “New review”.
6. **Deployment:** two independent Railway services, each with a public URL; GUI uses `READMISSION_API_URL` to reach API.
7. **Live verification:** API `/health` reports 26 features; sample request returned score 0.7725, High, flagged true; GUI public URL returned HTTP 200.
8. **Engineering limitations:** no separate website, no authentication, wildcard CORS, hard-coded GUI options, local log persistence unverified, and educational-only disclaimer.

Avoid claiming that the GUI dynamically reads `/schema`, that there is a separate React website, that the score is a probability, or that cloud log retention/security is solved.

---

## Source Reference Index

All paths below are relative to the repository root:

- `app/main.py`: FastAPI initialization, CORS, `Patient`, `Prediction`, `health()`, `model_info()`, `schema()`, and `predict()`.
- `app/predictor.py`: model artifact loading, `EXPECTED_FEATURES`, `ONE_HOT`, `MODEL_MEDICATIONS`, `DEFAULTS`, `risk_band()`, `build_row()`, `score_row()`, `resolve_threshold()`, and `log_prediction()`.
- `app/gui.py`: `api_base_url()`, `reset_review()`, Streamlit form, `post_prediction()`, request construction, results, and error handling.
- `requirements.txt`, `requirements-gui.txt`, `app/requirements.txt`: API and GUI runtime dependencies.
- `.streamlit/config.toml`: Streamlit theme.
- `README.md`: local run instructions, endpoint overview, and alternate hosting instructions (the latter are not the verified current deployment).
- `tests/test_api.py`: API behavior checks; not run during this documentation task.
