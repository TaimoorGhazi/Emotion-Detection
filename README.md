# Emotion Detection (Macro Stage)

This project implements the first stage of your FYP pipeline:

1. Upload a video
2. Extract sampled frames
3. Preprocess frames (resize + equalization)
4. Analyze each frame with DeepFace emotion model (macro)
5. Display timeline + summary + frame-level results and thumbnails in React UI

## Project Structure

- `backend/` - FastAPI backend with modular pipeline services
- `frontend/` - React + TypeScript UI
- `docker-compose.yml` - Run backend and frontend together

## Backend Modules

- `app/services/video_processor.py` - Frame extraction from video
- `app/services/preprocessor.py` - Frame preprocessing stage
- `app/services/emotion_analyzer.py` - Macro analyzer adapter (`DeepFace`)
- `app/services/micro_analyzer.py` - Micro analyzer adapters (`mercnn`, `student_resnet18`, null)
  - Includes `hsta` adapter for local HSTA repo + checkpoint inference
- `app/services/conflict_resolver.py` - Conflict resolution adapters (confidence, weighted)
- `app/services/contracts.py` - Swappable module interfaces
- `app/services/factory.py` - Config-driven provider registry
- `app/services/pipeline.py` - End-to-end orchestration (preprocess → macro + micro → resolve)

Frames are exposed from the backend via `/frames/...` so the frontend can render thumbnail previews.

This structure is ready for adding:

- a micro-expression model module
- a conflict-resolution module (macro vs micro confidence/weights)

Current architecture is adapter-based: macro, micro, and resolver modules are replaceable without changing API routes.

## Recommended Micro Model

Recommended practical upgrade: `mercnn` provider (realtime CNN micro-expression model family).

Why this choice for your current FYP stack:

- Better practical fit than your current checkpoint in terms of ready inference integration.
- Works with your existing frame pipeline and PyTorch runtime.
- Keeps adapter architecture intact so you can later replace with a stronger temporal model.

### Configure `mercnn`

In `backend/.env`:

```dotenv
MICRO_ENABLED=true
MICRO_PROVIDER=mercnn
MICRO_MODEL_PATH=d:/Code/FYP/emotion-detection/models/mercnn.pth
MICRO_INPUT_SIZE=80
MICRO_LABELS=["anger","disgust","fear","happiness","neutral","sadness","surprise"]
```

If the model file is missing, API still runs and returns micro status `unavailable` with the reason.

## HSTA Integration

The HSTA (Hierarchical Spatial-Temporal Attention) model definition is bundled at
`models/hsta_repo/_model_hsta.py`. No external repo is needed.

### Quick setup

```bash
cd backend
python scripts/setup_models.py --check          # verify everything is ready
python scripts/setup_models.py --provider hsta   # show full setup guide
```

### Train an HSTA checkpoint on your dataset

```bash
python scripts/train_model.py --provider hsta \
    --data-dir "d:/Code/FYP/Datasets/archive (3)/Train" \
    --epochs 20 --batch-size 16
```

### Configure in `.env`

```dotenv
MICRO_ENABLED=true
MICRO_PROVIDER=hsta
MICRO_MODEL_PATH=d:/Code/FYP/emotion-detection/models/hsta_emotion.pth
MICRO_HSTA_REPO_PATH=d:/Code/FYP/emotion-detection/models/hsta_repo
MICRO_HSTA_MODEL_NAME=cross_uni_hsta_base_224
MICRO_HSTA_NUM_FRAMES=6
MICRO_HSTA_HEADER_MODE=2
MICRO_INPUT_SIZE=224
MICRO_LABELS=["anger","disgust","fear","happiness","neutral","sadness","surprise"]
```

Notes:

- `MICRO_HSTA_REPO_PATH` can be left empty — the backend auto-discovers the bundled `models/hsta_repo/`.
- `MICRO_MODEL_PATH` can be a checkpoint with keys like `model`, `module`, or `state_dict`.
- If head dimensions do not match your label count, the adapter drops head weights and still loads.

## ViT Integration

Uses timm's Vision Transformer (frame-level classifier, predictions averaged across frames).

### Train a ViT checkpoint

```bash
python scripts/train_model.py --provider vit \
    --data-dir "d:/Code/FYP/Datasets/archive (3)/Train" \
    --epochs 20 --batch-size 16
```

### Configure in `.env`

```dotenv
MICRO_ENABLED=true
MICRO_PROVIDER=vit
MICRO_MODEL_PATH=d:/Code/FYP/emotion-detection/models/vit_emotion.pth
MICRO_VIT_MODEL_NAME=vit_base_patch16_224
MICRO_INPUT_SIZE=224
MICRO_LABELS=["anger","disgust","fear","happiness","neutral","sadness","surprise"]
```

## Checkpoint Security Workflow

Before using any checkpoint (HSTA or other), verify it first:

```bash
cd backend
D:/Code/FYP/.venv/Scripts/python.exe scripts/verify_checkpoint.py --path d:/Code/FYP/models/your_checkpoint.pth
```

Pin the expected hash in `backend/.env`:

```dotenv
MICRO_CHECKPOINT_SHA256=<paste_verified_sha256_here>
MICRO_ALLOW_UNSAFE_PICKLE=false
```

Behavior:

- If `MICRO_CHECKPOINT_SHA256` is set and hash mismatches, model loading is blocked.
- Safe `weights_only` loading is used by default.
- Unsafe pickle fallback is disabled unless you explicitly set `MICRO_ALLOW_UNSAFE_PICKLE=true`.

## Run with Docker

From `emotion-detection/`:

```bash
docker compose up --build
```

Run in detached mode:

```bash
docker compose up --build -d
```

Stop containers:

```bash
docker compose down
```

Stop and remove runtime volumes:

```bash
docker compose down -v
```

Open:

- Frontend: `http://localhost:5173`
- Backend docs: `http://localhost:8000/docs`

### Docker Notes

- Backend persists uploads and extracted frames in Docker volumes (`emotion_uploads`, `emotion_frames`).
- Frontend waits for backend health check before starting.
- `tf-keras` is included for DeepFace/TensorFlow compatibility.

### Windows Docker Troubleshooting

If you see errors like `open //./pipe/dockerDesktopLinuxEngine` or API version `500`:

1. Ensure Docker Desktop is running.
2. In Docker Desktop settings, use Linux containers mode.
3. Restart Docker Desktop.
4. Verify with:

```bash
docker version
docker info
```

Then rerun:

```bash
docker compose up --build
```

## API

- `POST /api/v1/analyze-video`
  - Form data: `file` (video)
  - Returns per-frame emotion predictions and summary

## Local Run (without Docker)

### Backend

```bash
cd backend
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

### Frontend

```bash
cd frontend
npm install
npm run dev
```

## Notes

- Current stage uses DeepFace macro emotion analysis.
- The pipeline is intentionally modular for easy replacement/extension with your micro model.
