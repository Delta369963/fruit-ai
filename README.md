# 🍎 Fruit AI – Detection & Description System

> Upload any fruit image and get **instant AI-powered counts** (YOLO11) plus a **rich natural-language description** (Qwen2.5-VL-3B-Instruct).

---

## ✨ Features

| Feature | Description |
|---|---|
| 🔍 **Fruit Detection** | YOLO11 detects every fruit with bounding boxes & confidence |
| 📊 **Fruit Counting** | Per-class counts with live-updating bar chart and donut chart |
| 💬 **AI Description** | Qwen2.5-VL describes colour, freshness, arrangement |
| 🖼️ **Annotated Image** | Download the image with drawn bounding boxes |
| 📥 **JSON Export** | Download complete results as structured JSON |
| 📸 **Webcam Capture** | Capture directly from your camera |
| 🌙 **Dark / Light Mode** | Persistent theme across sessions |
| 🕑 **Analysis History** | Last 20 analyses stored locally |
| 🐳 **Docker Support** | One-command containerised deployment |
| ⚡ **GPU Accelerated** | Automatic GPU detection with CPU fallback |
| 🧪 **Unit Tests** | pytest suite covering counter, aggregator, and routes |

---

## 🏗️ Architecture

```
User uploads image
        │
        ▼
  FastAPI Backend
        │
  ┌─────┴──────┐
  │            │
  ▼            ▼
YOLO11      Qwen2.5-VL
(detect)    (describe)
  │            │
  └────┬───────┘
       ▼
  Aggregator
       ▼
  JSON Response
       ▼
  Frontend UI
```

---

## 📁 Project Structure

```
fruit-ai/
├── backend/
│   ├── __init__.py
│   ├── app.py          # FastAPI application factory
│   ├── config.py       # Settings (env-var driven)
│   └── routes.py       # API endpoint definitions
│
├── models/
│   ├── __init__.py
│   ├── yolo_detector.py  # YOLO11 singleton wrapper
│   └── qwen_model.py     # Qwen2.5-VL singleton wrapper
│
├── services/
│   ├── __init__.py
│   ├── detector.py     # Fruit detection + annotation drawing
│   ├── counter.py      # Per-class fruit counting
│   ├── describer.py    # Qwen image description
│   └── aggregator.py   # Merge YOLO + Qwen results
│
├── frontend/
│   ├── index.html      # Single-page UI
│   ├── style.css       # Dark/light theme, animations
│   └── script.js       # Upload, webcam, chart, history
│
├── tests/
│   ├── test_counter.py
│   ├── test_aggregator.py
│   └── test_routes.py
│
├── uploads/            # Saved user images (git-ignored)
├── static/             # Static assets (git-ignored)
├── main.py             # Uvicorn entry point
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── .env.example
└── pytest.ini
```

---

## 🚀 Quick Start

### Prerequisites

- Python 3.11+
- pip
- (Optional) CUDA-capable GPU for faster inference

### 1. Clone & Install

```bash
git clone https://github.com/your-username/fruit-ai.git
cd fruit-ai

# Create virtual environment
python -m venv .venv
source .venv/bin/activate      # macOS / Linux
# .venv\Scripts\activate       # Windows

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure Environment

```bash
cp .env.example .env
# Edit .env as needed (defaults work out of the box)
```

### 3. Download Model Weights

**YOLO11** (auto-downloaded on first run by Ultralytics):
```bash
python -c "from ultralytics import YOLO; YOLO('yolo11n.pt')"
```

**Qwen2.5-VL** (auto-downloaded from HuggingFace on first run):
```bash
python -c "
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
AutoProcessor.from_pretrained('Qwen/Qwen2.5-VL-3B-Instruct')
print('Processor downloaded.')
"
```

> 💡 The model is ~6 GB. Ensure you have sufficient disk space and a stable internet connection.

### 4. Run the Server

```bash
python main.py
# or with hot-reload during development:
python main.py --reload
```

Open **http://localhost:8000** in your browser.

---

## 🐳 Docker

### Build & Run

```bash
docker-compose up --build
```

The app is available at **http://localhost:8000**.

### GPU Support

Uncomment the `deploy.resources` section in `docker-compose.yml` and ensure the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html) is installed.

---

## 📡 API Reference

### `GET /health`

Liveness probe.

**Response:**
```json
{ "status": "ok", "version": "1.0.0" }
```

---

### `POST /upload`

Analyse a single fruit image.

**Request:** `multipart/form-data`

| Field | Type | Description |
|---|---|---|
| `image` | file | Image file (JPG, PNG, WebP, BMP, TIFF) |

**Response:**
```json
{
  "fruit_counts": {
    "apple": 5,
    "banana": 2,
    "orange": 3
  },
  "total_fruits": 10,
  "detections": [
    {
      "class": "apple",
      "confidence": 0.9742,
      "bbox": [12.5, 18.3, 145.2, 201.8]
    }
  ],
  "description": "The image contains fresh red apples, ripe yellow bananas and bright oranges arranged inside a fruit basket.",
  "original_image_url": "/uploads/abc123.jpg",
  "annotated_image_url": "/uploads/abc123_annotated.jpg"
}
```

**Error Codes:**

| Code | Meaning |
|---|---|
| 400 | Missing or invalid request |
| 413 | File exceeds 20 MB limit |
| 415 | Unsupported file type |
| 500 | Inference or server error |

---

### `POST /upload/batch`

Analyse up to 10 images in one request.

**Request:** `multipart/form-data` with multiple `images` fields.

**Response:**
```json
{
  "results": [
    { "filename": "img1.jpg", "fruit_counts": {...}, ... },
    { "filename": "img2.jpg", "error": "Unsupported format" }
  ]
}
```

---

## 🧪 Running Tests

```bash
# Run all tests
pytest

# With coverage report
pip install pytest-cov
pytest --cov=. --cov-report=html
open htmlcov/index.html
```

---

## ⚙️ Configuration

All settings are configurable via environment variables (see `.env.example`):

| Variable | Default | Description |
|---|---|---|
| `YOLO_MODEL_PATH` | `yolo11n.pt` | YOLO model variant (`n/s/m/l/x`) |
| `YOLO_CONFIDENCE` | `0.25` | Detection confidence threshold |
| `YOLO_IOU` | `0.45` | NMS IoU threshold |
| `QWEN_MODEL_ID` | `Qwen/Qwen2.5-VL-3B-Instruct` | HuggingFace model ID |
| `QWEN_MAX_NEW_TOKENS` | `512` | Max generated tokens |
| `QWEN_DEVICE` | `auto` | `auto`, `cpu`, `cuda`, `mps` |
| `MAX_UPLOAD_SIZE_MB` | `20` | Max upload file size |
| `PORT` | `8000` | Server port |

---

## 🔮 Future Improvements

- [ ] Real-time video stream analysis
- [ ] Fine-tuned YOLO model on fruits-only dataset (e.g. Fruits 360)
- [ ] User accounts and cloud storage for history
- [ ] RESTful pagination for batch results
- [ ] Webhook support for async processing
- [ ] Mobile PWA with offline mode
- [ ] Confidence threshold slider in UI
- [ ] Export annotated images as ZIP

---

## 📜 License

MIT — see [LICENSE](LICENSE).
