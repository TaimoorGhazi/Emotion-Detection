# Technology Stack & Application Flow

## 1. Technologies Used

### 1.1 Frontend Technologies

| Technology | Version | Purpose |
|-----------|---------|---------|
| **React** | 18.3 | UI component library — builds the interactive single-page application |
| **TypeScript** | 5.9 | Typed superset of JavaScript used across all frontend source files |
| **Vite** | 5.4 | Build tool and dev server — handles bundling, hot module replacement, and serving the app on port 5173 |
| **Axios** | 1.11 | HTTP client library — sends REST API requests (`POST /analyze-video`, `POST /analyze-image`, `POST /micro-predict`) to the backend |
| **Recharts** | 2.15 | Charting library built on D3 — renders the emotion confidence timeline graph for video analysis results |
| **HTML5 Canvas API** | (browser native) | Used in the WebcamPanel to draw bounding boxes, emotion labels, probability bars, and the live emotion timeline on top of the webcam feed |
| **WebSocket API** | (browser native) | Used in the WebcamPanel to establish a persistent bidirectional connection with the backend for real-time frame-by-frame analysis |
| **getUserMedia API** | (browser native) | Captures live video from the user's webcam in the browser |

### 1.2 Backend Technologies

| Technology | Version | Purpose |
|-----------|---------|---------|
| **Python** | 3.11+ | Core backend language |
| **FastAPI** | 0.116 | Web framework — provides REST API endpoints and WebSocket support |
| **Uvicorn** | 0.35 | ASGI server — runs the FastAPI application on port 8000 |
| **Pydantic** | 2.11 | Data validation and serialisation — defines all request/response schemas (`ModelPrediction`, `VideoAnalysisResponse`, etc.) |
| **Pydantic-Settings** | 2.10 | Configuration management — loads environment variables from `.env` into typed `Settings` objects |
| **OpenCV** (`opencv-python-headless`) | 4.12 | Image/video processing — frame extraction, face detection (Haar cascades), resizing, colour conversion, histogram equalisation |
| **NumPy** | 2.2 | Numerical computation — array operations for image tensors, probability averaging, normalisation |
| **DeepFace** | 0.0.95 | Pre-trained facial emotion recognition — the **macro model** that detects 7 emotions (happy, sad, angry, fear, surprise, disgust, neutral) |
| **TensorFlow / tf-keras** | 2.20 | Deep learning backend required by DeepFace — loads and runs the underlying CNN model |
| **PyTorch** | 2.6 | Deep learning framework for all **micro models** (ResNet18, ResNet50, MerCNN, ViT, HSTA, MicronBERT) |
| **TorchVision** | 0.21 | Provides pre-trained model architectures (e.g. `resnet18`, `resnet50`) used as backbones for micro models |
| **timm** | 0.4.12 | PyTorch Image Models library — provides the Vision Transformer (`vit_base_patch16_224`) architecture for the ViT micro model |
| **python-multipart** | 0.0.20 | Handles `multipart/form-data` file uploads in FastAPI |

### 1.3 Infrastructure & DevOps

| Technology | Purpose |
|-----------|---------|
| **Docker** | Containerises backend and frontend into isolated, reproducible images |
| **Docker Compose** | Orchestrates multi-container deployment — wires backend + frontend, configures volumes, environment variables, health checks |

---

## 2. API Endpoints

| Method | Endpoint | What It Does |
|--------|----------|-------------|
| `GET` | `/api/v1/health` | Returns `{"status": "ok"}` — used by Docker health checks and monitoring |
| `POST` | `/api/v1/analyze-video` | Accepts a video file upload, extracts frames, runs macro + micro analysis on every frame, resolves conflicts, and returns a full `VideoAnalysisResponse` with per-frame results, summary, and conflict resolution |
| `POST` | `/api/v1/analyze-image` | Accepts a single image upload, runs the same macro + micro pipeline on it, and returns an `ImageAnalysisResponse` |
| `POST` | `/api/v1/micro-predict` | Accepts a single image, runs **only** the micro model (no macro, no conflict resolution), and returns the raw micro prediction with calibrated scores |
| `WebSocket` | `/api/v1/ws/webcam` | Persistent bidirectional connection for real-time webcam analysis. Client sends base64-encoded JPEG frames, server responds with JSON containing macro result, micro result, resolved emotion, smoothed probabilities, face bounding box, and latency |

---

## 3. Complete Application Flow

### 3.1 Flow Diagram

```
USER
  │
  ├──── [Tab 1: Video Analysis] ──── Upload video/image
  │         │
  │         ▼
  │     POST /analyze-video  or  POST /analyze-image
  │         │
  │         ▼
  │    ┌─────────────────────────────────────────────────────────────┐
  │    │  STEP 1: Frame Extraction (OpenCV)                         │
  │    │  • cv2.VideoCapture reads the video                        │
  │    │  • Samples frames at 4.0 FPS (configurable)                │
  │    │  • Saves up to 120 frames as JPEG files                    │
  │    └───────────────────────┬─────────────────────────────────────┘
  │                            ▼
  │    ┌─────────────────────────────────────────────────────────────┐
  │    │  STEP 2: Preprocessing (OpenCV)                            │
  │    │  • Haar cascade face detection (haarcascade_frontalface)   │
  │    │  • Crops the largest detected face                         │
  │    │  • Resizes to 640×360 (cv2.INTER_AREA)                    │
  │    │  • Converts to grayscale (cv2.cvtColor BGR2GRAY)           │
  │    │  • Applies histogram equalisation (cv2.equalizeHist)       │
  │    │  • Saves preprocessed frame back to disk                   │
  │    └───────────────────────┬─────────────────────────────────────┘
  │                            ▼
  │    ┌─────────────────────────────────────────────────────────────┐
  │    │  STEP 3: Macro Inference — DeepFace (TensorFlow)           │
  │    │  • Runs DeepFace.analyze() on each preprocessed frame      │
  │    │  • Uses OpenCV detector backend for face localisation      │
  │    │  • Produces 7-class emotion scores per frame:              │
  │    │    happy, sad, angry, fear, surprise, disgust, neutral     │
  │    │  • Aggregates via Counter → dominant emotion, avg conf     │
  │    └───────────────────────┬─────────────────────────────────────┘
  │                            ▼
  │    ┌─────────────────────────────────────────────────────────────┐
  │    │  STEP 4: Micro Inference — Student ResNet18 (PyTorch)      │
  │    │  • Loads new_student_resnet18.pth checkpoint                │
  │    │  • Reads raw colour frames (not the grayscale ones)        │
  │    │  • Preprocessing per frame:                                │
  │    │    - BGR → RGB conversion                                  │
  │    │    - Resize to 224×224                                     │
  │    │    - Normalise: (pixel/255 - mean) / std                   │
  │    │      mean = (0.485, 0.456, 0.406)                          │
  │    │      std  = (0.229, 0.224, 0.225)                          │
  │    │    - Transpose to CHW tensor format                        │
  │    │  • Batch inference → softmax → average probabilities       │
  │    │  • Produces 3-class scores: negative, positive, surprise   │
  │    └───────────────────────┬─────────────────────────────────────┘
  │                            ▼
  │    ┌─────────────────────────────────────────────────────────────┐
  │    │  STEP 5: Neutral Override (per-frame)                      │
  │    │  • For each frame where macro predicted "neutral":         │
  │    │    - Use the micro prediction for that frame               │
  │    │    - Map micro label to macro emotion:                     │
  │    │      positive → happy                                      │
  │    │      surprise → surprise                                   │
  │    │      negative → highest-scoring negative macro emotion     │
  │    │  • Recompute summary if any frames were overridden         │
  │    └───────────────────────┬─────────────────────────────────────┘
  │                            ▼
  │    ┌─────────────────────────────────────────────────────────────┐
  │    │  STEP 6: Conflict Resolution (Smart Weighted)              │
  │    │  • Compares macro vs micro overall predictions             │
  │    │  • If macro = "neutral":                                   │
  │    │    - Normalise non-neutral macro scores (×60%)             │
  │    │    - Map & blend micro scores (×40%)                       │
  │    │    - Pick highest blended score as final label             │
  │    │  • If macro ≠ "neutral":                                   │
  │    │    - macro_score = confidence × 0.6                        │
  │    │    - micro_score = confidence × 0.4                        │
  │    │    - Higher score wins; micro label mapped to macro vocab  │
  │    └───────────────────────┬─────────────────────────────────────┘
  │                            ▼
  │    ┌─────────────────────────────────────────────────────────────┐
  │    │  STEP 7: Response                                          │
  │    │  • Returns JSON with:                                      │
  │    │    - Per-frame results (emotion, confidence, face box)     │
  │    │    - Emotion summary (dominant, distribution, avg conf)    │
  │    │    - Macro prediction (DeepFace output)                    │
  │    │    - Micro prediction (ResNet18 output)                    │
  │    │    - Conflict resolution result (final label, strategy)    │
  │    └─────────────────────────────────────────────────────────────┘
  │
  │
  ├──── [Tab 2: Live Webcam] ──── Start webcam
  │         │
  │         ▼
  │     WebSocket /api/v1/ws/webcam
  │         │
  │    For each captured frame (1–5 FPS, configurable):
  │         │
  │         ▼
  │    ┌─────────────────────────────────────────────────────────────┐
  │    │  CLIENT SIDE                                                │
  │    │  • getUserMedia captures webcam video                      │
  │    │  • Canvas draws video frame                                │
  │    │  • canvas.toDataURL('image/jpeg') → base64 string          │
  │    │  • Sends base64 string over WebSocket                      │
  │    └───────────────────────┬─────────────────────────────────────┘
  │                            ▼
  │    ┌─────────────────────────────────────────────────────────────┐
  │    │  SERVER SIDE — Frame Decode                                │
  │    │  • Strips data-URI prefix if present                       │
  │    │  • base64.b64decode → raw bytes                            │
  │    │  • numpy.frombuffer → uint8 array                          │
  │    │  • cv2.imdecode → BGR numpy image                          │
  │    └───────────────────────┬─────────────────────────────────────┘
  │                            ▼
  │    ┌─────────────────────────────────────────────────────────────┐
  │    │  SERVER SIDE — Macro Inference (DeepFace)                  │
  │    │  • DeepFace.analyze(frame, actions=["emotion"])            │
  │    │  • Returns 7-class emotion percentages + face bounding box │
  │    └───────────────────────┬─────────────────────────────────────┘
  │                            ▼
  │    ┌─────────────────────────────────────────────────────────────┐
  │    │  SERVER SIDE — Micro Inference (ResNet18)                  │
  │    │  • Saves frame to temp JPEG file                           │
  │    │  • micro.analyze_frames([path]) → 3-class scores           │
  │    │  • Calibration applied:                                    │
  │    │    negative score × 0.80 (mild dampen)                     │
  │    │    positive score × 1.25 (mild boost)                      │
  │    │  • Re-normalise scores after calibration                   │
  │    └───────────────────────┬─────────────────────────────────────┘
  │                            ▼
  │    ┌─────────────────────────────────────────────────────────────┐
  │    │  SERVER SIDE — Conflict Resolution + Post-processing       │
  │    │  • SmartWeightedConflictResolver.resolve(macro, micro)     │
  │    │  • If resolved to "neutral" → override with micro mapping  │
  │    │  • Combined probabilities computed:                        │
  │    │    - Macro neutral → normalise non-neutral + blend micro   │
  │    │    - Macro non-neutral → raw macro + micro weighted blend  │
  │    │  • 5-frame smoothing window averages probabilities         │
  │    └───────────────────────┬─────────────────────────────────────┘
  │                            ▼
  │    ┌─────────────────────────────────────────────────────────────┐
  │    │  SERVER → CLIENT (JSON over WebSocket)                     │
  │    │  • macro: { label, confidence, emotions }                  │
  │    │  • micro: { label, confidence, scores }                    │
  │    │  • final: { label, strategy, reason }                      │
  │    │  • smoothed_emotions: { happy: %, sad: %, ... }            │
  │    │  • face_box: { x, y, w, h }                               │
  │    │  • latency_ms                                              │
  │    └───────────────────────┬─────────────────────────────────────┘
  │                            ▼
  │    ┌─────────────────────────────────────────────────────────────┐
  │    │  CLIENT SIDE — Rendering (Canvas + React)                  │
  │    │  • Draws bounding box with corner accents around face      │
  │    │  • Shows resolved emotion label badge on the box           │
  │    │  • Draws probability bars beside the face                  │
  │    │  • Shows micro model label below the bounding box          │
  │    │  • Displays latency indicator in top-right corner          │
  │    │  • Updates live emotion timeline (last 60 data points)     │
  │    │  • Updates session statistics & analysis log table         │
  │    │  • Renders "Resolved Emotion" card, Macro/Micro cards,     │
  │    │    and combined probability bar chart                      │
  │    └─────────────────────────────────────────────────────────────┘
```

### 3.2 Detailed Module-by-Module Breakdown

#### Module 1: Frame Extraction (`video_processor.py`)
**Library:** OpenCV (`cv2.VideoCapture`)

When a user uploads a video, the `VideoProcessor` class opens it with OpenCV's `VideoCapture` and reads it frame by frame. It calculates a sampling interval from the video's native FPS and the desired sampling rate (default 4.0 FPS). For example, a 30 FPS video sampled at 4 FPS takes every 8th frame. Each sampled frame is saved as a JPEG file into a UUID-isolated directory. A maximum of 120 frames are extracted.

**Output:** List of JPEG file paths, source FPS, effective FPS.

---

#### Module 2: Frame Preprocessing (`preprocessor.py`)
**Library:** OpenCV (`cv2`)

The `FramePreprocessor` prepares frames for the macro model (DeepFace). The preprocessing pipeline for each frame is:

1. **Face detection** — OpenCV's Haar cascade classifier (`haarcascade_frontalface_default.xml`) with `detectMultiScale(scaleFactor=1.1, minNeighbors=5)` detects all faces in the frame.
2. **Face cropping** — The largest detected face (by bounding box area) is cropped out. If no face is found, the full frame is used.
3. **Resizing** — The cropped face is resized to 640×360 pixels using area interpolation (`cv2.INTER_AREA`).
4. **Grayscale conversion** — Converted from BGR to grayscale using `cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)`.
5. **Histogram equalisation** — `cv2.equalizeHist()` normalises brightness and contrast to improve model robustness across different lighting conditions.
6. **Save** — The preprocessed grayscale frame is saved back to the same file path, overwriting the original.

**Note:** The micro model receives the **original raw colour frames** (before preprocessing), because CNN-based micro models need RGB input, not grayscale.

---

#### Module 3: Macro Inference (`emotion_analyzer.py`)
**Libraries:** DeepFace (`deepface`), TensorFlow (`tf-keras`)

The `DeepFaceMacroAnalyzer` runs Facebook's DeepFace library on each preprocessed frame:

1. Calls `DeepFace.analyze(img_path, actions=["emotion"], detector_backend="opencv", enforce_detection=False)` on every frame.
2. DeepFace internally uses a pre-trained CNN (loaded via TensorFlow/Keras) to predict 7 emotion classes: **happy, sad, angry, fear, surprise, disgust, neutral**.
3. Returns per-frame scores (percentages) and the dominant emotion.
4. Results are aggregated across all frames using Python's `Counter` to determine the overall dominant emotion, emotion distribution, and average confidence.
5. Macro scores in the final `ModelPrediction` are percentage-based (e.g. how many frames each emotion dominated).

---

#### Module 4: Micro Inference (`micro_analyzer.py`)
**Libraries:** PyTorch (`torch`), TorchVision (`torchvision`)

The `StudentResnetMicroAnalyzer` runs a custom-trained ResNet18 model on the raw colour frames:

1. **Model loading** — Loads `new_student_resnet18.pth` checkpoint. The architecture is `torchvision.models.resnet18` with the final fully-connected layer replaced to output 3 classes. Weights are loaded via `model.load_state_dict()`.
2. **Frame preprocessing** (per frame):
   - BGR → RGB conversion via `cv2.cvtColor`
   - Resize to 224×224 via `cv2.resize`
   - Normalise: `(pixel / 255.0 - mean) / std` where `mean = (0.485, 0.456, 0.406)` and `std = (0.229, 0.224, 0.225)` (ImageNet normalisation)
   - Transpose from HWC to CHW tensor format via `np.transpose`
3. **Batch inference** — All frames are stacked into a single batch tensor and passed through the model in one forward pass (with `torch.no_grad()` for inference mode).
4. **Softmax** — `torch.softmax(logits, dim=1)` converts raw logits to probabilities.
5. **Averaging** — Probabilities are averaged across all frames to produce a single prediction.
6. **Output:** 3-class scores — **negative, positive, surprise** — with the highest-scoring class as the label.

**Supported micro model backends:** The system is designed to swap between six different micro models via configuration:
- **Student ResNet18** — lightweight, fast (active model)
- **ResNet50 Sentiment** — deeper ResNet variant
- **MerCNN** — custom CNN architecture
- **HSTA** — Hierarchical Spatio-Temporal Attention (video-level)
- **ViT** — Vision Transformer (`vit_base_patch16_224` from the `timm` library)
- **MicronBERT** — cross-attention architecture comparing onset vs. apex frames

---

#### Module 5: Micro Calibration (Webcam only, `webcam_ws.py`)
**Library:** Pure Python arithmetic

In the real-time webcam pipeline, a calibration step adjusts the micro model's raw scores to correct for observed bias:

- **Negative** score is multiplied by **0.80** (20% reduction — the model tends to over-predict negative)
- **Positive** score is multiplied by **1.25** (25% boost)
- **Surprise** score is left unchanged (×1.0)
- Scores are re-normalised to sum to 1.0

This calibration is **not applied** in the video/image upload pipeline.

---

#### Module 6: Neutral Override (`pipeline.py` + `webcam_ws.py`)
**Library:** Pure Python

When the macro model predicts "neutral" for a frame, the system overrides it using the micro prediction:

- **positive** → mapped to **happy**
- **surprise** → mapped to **surprise**
- **negative** → mapped to the **highest-scoring negative macro emotion** (angry, disgust, fear, or sad — whichever DeepFace gave the most weight to)

This prevents "neutral" from dominating when the micro model detects clear sentiment.

---

#### Module 7: Conflict Resolution (`conflict_resolver.py`)
**Library:** Pure Python

The `SmartWeightedConflictResolver` reconciles the macro and micro model predictions into a single final emotion label:

**Case A — Macro predicts "neutral":**
1. Take all non-neutral macro emotion scores and normalise them (so they sum to 1.0).
2. Multiply each by **0.60** (60% weight for macro).
3. Take micro scores, map each to a macro emotion label, and multiply by **0.40** (40% weight for micro).
4. Sum the blended scores per emotion and pick the highest as the final label.

**Case B — Macro predicts a non-neutral emotion:**
1. Compute `macro_score = macro_confidence × 0.6`
2. Compute `micro_score = micro_confidence × 0.4`
3. If `micro_score > macro_score`, the micro prediction wins (mapped to macro vocabulary). Otherwise, macro wins.

---

#### Module 8: Combined Probabilities & Smoothing (`webcam_ws.py`)
**Library:** Python `collections.deque`

For the real-time webcam display, combined emotion probabilities are computed for the bar chart:

1. **If macro is neutral:** Non-neutral macro scores are normalised, then blended with mapped micro scores using the same 60/40 weighting.
2. **If macro is non-neutral:** Raw macro percentages are blended with micro scores.
3. **Smoothing:** A sliding window (`deque`) of the last **5 frames** averages the combined probabilities to produce stable, flicker-free bars on the frontend.

---

#### Module 9: Frontend Rendering (`WebcamPanel.tsx`, `App.tsx`)
**Libraries:** React, HTML5 Canvas API, Recharts

**Webcam mode:**
- The `WebcamPanel` component uses `navigator.mediaDevices.getUserMedia()` to capture the webcam stream.
- A `<canvas>` element overlays the video with: bounding box, corner accents, emotion label badge, probability bars, micro label, and latency indicator.
- A second canvas draws a live emotion timeline (coloured lines for each emotion, last 60 data points).
- Session stats (total frames, emotion distribution, avg latency) and an analysis log (last 50 results) are rendered as React components.

**Video/Image mode:**
- The `UploadPanel` component accepts file uploads via a file input.
- `App.tsx` sends the file to the backend using Axios and receives the analysis response.
- Results are displayed using: `SummaryCards` (dominant emotion, confidence, frame count), `EmotionTimeline` (Recharts line chart of confidence over time), `FrameResultsTable` (scrollable HTML table), and `FrameThumbs` (grid of frame thumbnails with emotion labels).

---

## 4. Summary Table: Technology per Pipeline Stage

| Stage | Technology | Library/Tool |
|-------|-----------|-------------|
| Video capture (webcam) | Browser | `getUserMedia` API |
| Frame encoding | Browser | `Canvas.toDataURL()` → base64 JPEG |
| Transport (webcam) | Browser ↔ Server | WebSocket API |
| Transport (upload) | Browser → Server | Axios → `POST multipart/form-data` |
| Frame extraction (video) | Server | OpenCV `cv2.VideoCapture` |
| Face detection | Server | OpenCV Haar cascade (`haarcascade_frontalface_default.xml`) |
| Face cropping & resizing | Server | OpenCV `cv2.resize`, array slicing |
| Grayscale conversion | Server | OpenCV `cv2.cvtColor` |
| Histogram equalisation | Server | OpenCV `cv2.equalizeHist` |
| Macro inference | Server | DeepFace + TensorFlow/Keras |
| Micro preprocessing | Server | OpenCV + NumPy (resize, normalise, transpose) |
| Micro inference | Server | PyTorch (ResNet18 forward pass + softmax) |
| Micro calibration | Server | Python arithmetic |
| Conflict resolution | Server | Python (SmartWeightedConflictResolver) |
| Probability smoothing | Server | Python `collections.deque` (5-frame window) |
| Response serialisation | Server | FastAPI + `json.dumps` |
| Canvas rendering | Browser | HTML5 Canvas 2D API |
| Charts | Browser | Recharts (React + D3) |
| Data model validation | Server | Pydantic |
| Configuration | Server | Pydantic-Settings + `.env` file |
| Containerisation | DevOps | Docker + Docker Compose |
