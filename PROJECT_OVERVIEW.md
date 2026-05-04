# Emotion Detection System — Project Overview

## 1. What This Project Does

A **dual-model emotion detection system** that combines a **macro model** (DeepFace) for broad facial emotion recognition with a **micro model** (ResNet18) for micro-expression sentiment classification. The two predictions are reconciled through a configurable **conflict resolution** strategy to produce a single, more accurate emotion label.

The system supports:
- **Real-time webcam analysis** via WebSocket
- **Video file upload** with frame-by-frame analysis
- **Single image analysis**
- **Standalone micro-model inference**

---

## 2. Architecture Overview

```
┌─────────────────────────────────────────────────────┐
│                    Frontend (React)                  │
│         Vite + TypeScript + Recharts                 │
│    Port 5173 — localhost:5173                        │
└───────────────┬──────────────────┬──────────────────┘
                │  REST API        │  WebSocket
                │  (upload/analyze)│  (live webcam)
                ▼                  ▼
┌─────────────────────────────────────────────────────┐
│                  Backend (FastAPI)                    │
│         Python + Uvicorn                             │
│    Port 8000 — localhost:8000/api/v1                 │
│                                                      │
│  ┌──────────┐  ┌──────────┐  ┌───────────────────┐  │
│  │  DeepFace│  │ ResNet18 │  │ Conflict Resolver │  │
│  │  (Macro) │  │  (Micro) │  │ (Smart Weighted)  │  │
│  └──────────┘  └──────────┘  └───────────────────┘  │
└─────────────────────────────────────────────────────┘
```

---

## 3. Folder Structure

### Root: `emotion-detection/`

| Path | Description |
|------|-------------|
| `docker-compose.yml` | Orchestrates backend + frontend containers. Configures model selection, weights, conflict strategy, volume mounts for models and runtime data. |
| `README.md` | Project readme |
| `models/` | Pre-trained model weight files (see §4) |
| `runtime/` | Runtime directories for uploaded files and extracted frames |
| `scripts/` | (Reserved for project-level scripts) |

---

### `backend/` — FastAPI Python Backend

| Path | Description |
|------|-------------|
| `Dockerfile` | Docker image for the backend (Python, TensorFlow, PyTorch) |
| `.env` | Environment configuration: model paths, weights, conflict strategy |
| `requirements.txt` | Python dependencies |

#### `backend/app/` — Application Code

| File | Purpose |
|------|---------|
| `main.py` | **FastAPI app entry point.** Registers CORS middleware, mounts API routers (`v1` REST + WebSocket), serves extracted frames as static files. |

#### `backend/app/core/`

| File | Purpose |
|------|---------|
| `settings.py` | **Pydantic Settings configuration.** Reads from `.env` — defines all tuneable parameters: model paths, labels, weights, frame sampling FPS, conflict strategy, normalisation constants, etc. |

#### `backend/app/api/v1/` — API Endpoints

| File | Purpose |
|------|---------|
| `routes.py` | **REST API routes.** Four endpoints: `GET /health` (health check), `POST /analyze-video` (upload & analyse a video), `POST /analyze-image` (upload & analyse a single image), `POST /micro-predict` (standalone micro-model inference on a single image). |
| `webcam_ws.py` | **WebSocket endpoint** (`/ws/webcam`) for real-time webcam emotion analysis. Receives base64-encoded JPEG frames from the browser, runs DeepFace (macro) and ResNet18 (micro) on each frame, resolves conflicts, applies a **5-frame smoothing window** on the combined probability distribution, and sends results back as JSON. Includes **micro calibration** (negative×0.80, positive×1.25) and a **neutral override** that maps micro predictions to macro emotion labels when DeepFace predicts "neutral". |

#### `backend/app/models/`

| File | Purpose |
|------|---------|
| `schemas.py` | **Pydantic data models** shared across the codebase. Defines: `FrameEmotionResult` (per-frame), `EmotionSummary` (aggregate stats), `ModelPrediction` (single model output), `ConflictResolutionResult` (resolved label + reasoning), `VideoAnalysisResponse`, `ImageAnalysisResponse`, `MicroPredictResponse`. |

#### `backend/app/services/` — Core Business Logic

| File | Purpose |
|------|---------|
| `contracts.py` | **Abstract base classes** (interfaces) for pluggable components: `MacroAnalyzerContract`, `MicroAnalyzerContract`, `ConflictResolverContract`. Each declares a single abstract method. |
| `factory.py` | **Factory module.** Reads settings and constructs the appropriate analyzer/resolver. Supports multiple macro providers (`deepface`, `none`), six micro providers (`student_resnet18`, `new_student_resnet18`, `resnet50_sentiment`, `mercnn`, `hsta`, `vit`, `micron_bert`), and four conflict strategies (`micro_only`, `smart_weighted`, `weighted`, `confidence`). |
| `emotion_analyzer.py` | **Macro emotion analyzer.** `DeepFaceMacroAnalyzer` runs DeepFace frame-by-frame, detects the dominant emotion out of 7 classes (happy, sad, angry, fear, surprise, disgust, neutral), aggregates via `Counter`, and produces an `EmotionSummary` + `ModelPrediction`. |
| `micro_analyzer.py` | **Micro-expression analyzers.** Six PyTorch-based model backends: `StudentResnetMicroAnalyzer` (ResNet18), `Resnet50SentimentMicroAnalyzer` (ResNet50), `MerCnnMicroAnalyzer` (custom CNN), `HstaMicroAnalyzer` (spatio-temporal attention), `VitMicroAnalyzer` (Vision Transformer), `MicronBertMicroAnalyzer` (cross-attention BERT). Each loads a checkpoint (with SHA-256 integrity check), preprocesses frames (resize, normalise, BGR→RGB), runs batch inference, averages softmax probabilities, and returns a `ModelPrediction`. |
| `conflict_resolver.py` | **Conflict resolution strategies.** Four resolvers: `MicroOnlyConflictResolver` (always uses micro), `ConfidenceConflictResolver` (picks higher confidence), `WeightedConflictResolver` (weighted confidence), `SmartWeightedConflictResolver` (the active strategy — uses weighted confidence + a **neutral override** that blends 60% normalised non-neutral macro scores with 40% micro scores mapped to macro labels when macro predicts "neutral"). |
| `pipeline.py` | **Orchestration pipeline.** `VideoEmotionPipeline` ties everything together: extract frames → preprocess → run macro → run micro → apply per-frame overlays → resolve conflicts → return response. Also handles single-image analysis via `run_image()`. |
| `preprocessor.py` | **Frame preprocessor.** Uses OpenCV Haar cascades to detect and crop the largest face, resizes to 640×360, converts to grayscale, applies histogram equalisation. |
| `video_processor.py` | **Video frame extractor.** Uses OpenCV's `VideoCapture` to sample frames at a configurable FPS (default 4.0), saves as JPEG, respects `max_frames` limit. |

#### `backend/app/utils/`

| File | Purpose |
|------|---------|
| `file_utils.py` | **Filesystem helpers.** `ensure_dir()` (create if missing), `clean_dir()` (delete & recreate), `make_run_dir()` (UUID-suffixed subdirectory for per-request isolation). |

#### `backend/scripts/` — Training & Utility Scripts

| File | Purpose |
|------|---------|
| `train_model.py` | Training script for the student ResNet18 model |
| `train_mercnn_local.py` | Local training for MerCNN model |
| `train_mercnn_colab.ipynb` | Colab notebook for MerCNN training |
| `train_micron_bert_colab.ipynb` / `.py` | Colab notebook/script for MicronBERT training |
| `setup_models.py` | Model download/setup utility |
| `verify_checkpoint.py` | Verify checkpoint integrity (SHA-256) |
| `_inspect_ckpt.py` | Inspect checkpoint file contents |
| `_smoke_test.py` | Quick smoke test for model loading |
| `_test_api.py` | API endpoint testing script |

---

### `frontend/` — React + Vite Frontend

| Path | Description |
|------|-------------|
| `Dockerfile` | Docker image for the frontend (Node.js, Vite) |
| `.env` | `VITE_API_URL` and `VITE_BACKEND_ORIGIN` for backend connection |
| `package.json` | Dependencies: React, Axios, Recharts, TypeScript, Vite |
| `vite.config.ts` | Vite config — React plugin, dev server on `0.0.0.0:5173` |
| `index.html` | HTML shell with `#root` mount point |

#### `frontend/src/` — Source Code

| File | Purpose |
|------|---------|
| `main.tsx` | **Entry point.** Renders `<App />` into `#root`. |
| `App.tsx` | **Root component.** Two-tab layout: "Video Analysis" (upload & analyse files) and "Live Webcam" (real-time webcam feed). Manages loading/error state, dispatches video or image analysis via the API client. |
| `styles.css` | Global styles for the application |

#### `frontend/src/api/`

| File | Purpose |
|------|---------|
| `client.ts` | **Axios API client.** Three functions: `analyzeVideo()`, `analyzeImage()`, `microPredict()` — each POSTs a file as `FormData` to the backend and returns a typed response. |

#### `frontend/src/components/` — UI Components

| File | Purpose |
|------|---------|
| `UploadPanel.tsx` | **File picker.** Accepts video/image files, shows filename and type, triggers analysis on button click. |
| `WebcamPanel.tsx` | **Real-time webcam panel.** Opens a WebSocket to `/api/v1/ws/webcam`, captures frames at configurable FPS (1–5), sends JPEG data URLs, receives and displays results. Features: **canvas overlay** with bounding box + corner accents + emotion label + probability bars; **live emotion timeline** (last 60 data points as multi-coloured lines); **session statistics** (frames, emotion distribution, avg latency/confidence); **analysis log** (last 50 results in a scrollable table). |
| `SummaryCards.tsx` | **Summary metrics.** Three cards: Dominant Emotion, Average Confidence, Frames Analyzed. |
| `EmotionTimeline.tsx` | **Recharts line chart.** Plots confidence over time for each video frame. |
| `FrameResultsTable.tsx` | **Per-frame results table.** Columns: Frame index, Time, Emotion, Confidence, Face detected. |
| `FrameThumbs.tsx` | **Frame thumbnails grid.** Shows up to 24 extracted frame thumbnails with emotion labels. |
| `InferencePanel.tsx` | **Standalone micro inference.** Upload an image → micro model prediction + horizontal bar chart of class scores. |

#### `frontend/src/types/`

| File | Purpose |
|------|---------|
| `emotion.ts` | **TypeScript interfaces** mirroring backend Pydantic schemas: `FrameEmotionResult`, `EmotionSummary`, `ModelPrediction`, `ConflictResolution`, `VideoAnalysisResponse`, `ImageAnalysisResponse`, `MicroPredictResponse`. |

---

### `models/` — Pre-trained Model Weights

| File | Description |
|------|-------------|
| `new_student_resnet18.pth` | **Active model.** Student ResNet18 trained for 3-class micro-expression classification (negative, positive, surprise). |
| `checkpoint_epoch_85.pth` / `checkpoint_epoch_85/` | ResNet50 sentiment model checkpoint (3-class: negative, positive, neutral). |
| `hsta_repo/` | HSTA (Hierarchical Spatio-Temporal Attention) model repository. |
| `micron_bert/` | MicronBERT cross-attention model files. |

### `runtime/` — Runtime Data

| Folder | Description |
|--------|-------------|
| `uploads/` | Temporarily stores uploaded video/image files (UUID-isolated per request). |
| `frames/` | Temporarily stores extracted video frames as JPEG files. |

---

## 4. Key Algorithms & Features

### Dual-Model Architecture
- **Macro model (DeepFace):** Pre-trained CNN that classifies faces into 7 emotions: happy, sad, angry, fear, surprise, disgust, neutral. Uses OpenCV's Haar cascade for face detection.
- **Micro model (ResNet18):** Custom-trained student network that classifies into 3 sentiment classes: negative, positive, surprise. Lightweight and fast.

### Conflict Resolution (Smart Weighted)
The active strategy (`smart_weighted`) resolves disagreements between the two models:
1. **Normal case:** Picks the model with the higher weighted confidence (macro × 0.6, micro × 0.4).
2. **Neutral override:** When macro predicts "neutral", the resolver blends **60% normalised non-neutral macro scores** with **40% micro scores** (mapped to macro labels) and picks the highest. This prevents "neutral" from dominating when the micro model detects clear sentiment.
3. **Micro-to-macro label mapping:** `positive → happy`, `surprise → surprise`, `negative → highest-scoring negative macro emotion` (angry/disgust/fear/sad).

### Micro Calibration (Webcam Only)
Applied in the WebSocket handler to correct for model bias:
- Negative score × 0.80 (mild dampening)
- Positive score × 1.25 (mild boost)
- Scores are re-normalised after calibration.

### Combined Probabilities
The frontend displays a **combined probability bar chart** that merges macro and micro predictions:
- When macro is neutral: Normalises non-neutral macro scores, then blends with micro.
- When macro is non-neutral: Uses raw macro percentages blended with micro.
- A **5-frame smoothing window** averages probabilities over recent frames for stable display.

### Real-Time WebSocket Pipeline
1. Browser captures webcam frame → encodes as base64 JPEG → sends via WebSocket.
2. Backend decodes frame → runs DeepFace (macro) + ResNet18 (micro) → resolves conflict → applies calibration + neutral override → smooths probabilities → sends JSON result.
3. Frontend draws canvas overlay: bounding box, emotion label, probability bars, live timeline, session stats.

---

## 5. Configuration

### Environment Variables (`.env`)

| Variable | Default | Description |
|----------|---------|-------------|
| `MACRO_PROVIDER` | `deepface` | Macro model: `deepface` or `none` |
| `MICRO_PROVIDER` | `new_student_resnet18` | Micro model backend |
| `MICRO_MODEL_PATH` | (path to `.pth`) | Path to micro model weights |
| `MICRO_LABELS` | `["negative","positive","surprise"]` | Micro model output classes |
| `CONFLICT_STRATEGY` | `smart_weighted` | Resolution: `smart_weighted`, `weighted`, `confidence`, `micro_only` |
| `MACRO_WEIGHT` | `0.6` | Weight for macro model in conflict resolution |
| `MICRO_WEIGHT` | `0.4` | Weight for micro model in conflict resolution |
| `FRAME_SAMPLING_FPS` | `4.0` | Frames per second for video extraction |
| `MAX_FRAMES` | `120` | Maximum frames to extract from a video |

---

## 6. API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/api/v1/health` | Health check |
| `POST` | `/api/v1/analyze-video` | Upload and analyse a video file |
| `POST` | `/api/v1/analyze-image` | Upload and analyse a single image |
| `POST` | `/api/v1/micro-predict` | Standalone micro-model prediction |
| `WS` | `/api/v1/ws/webcam` | Real-time webcam emotion analysis |

---

## 7. Tech Stack

| Layer | Technology |
|-------|-----------|
| Frontend | React 18, TypeScript, Vite, Recharts, Axios |
| Backend | Python, FastAPI, Uvicorn |
| Macro Model | DeepFace (TensorFlow / tf-keras) |
| Micro Model | PyTorch (ResNet18, ResNet50, MerCNN, HSTA, ViT, MicronBERT) |
| Face Detection | OpenCV Haar Cascades |
| Containerisation | Docker, Docker Compose |

---

## 8. How to Run

### Local Development
```bash
# Backend (from emotion-detection/backend/)
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000

# Frontend (from emotion-detection/frontend/)
npm install
npm run dev
```

### Docker
```bash
# From emotion-detection/
docker compose up --build
```

Backend: http://localhost:8000  
Frontend: http://localhost:5173
