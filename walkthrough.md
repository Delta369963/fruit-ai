# 🍎 Fruit AI — Complete Step-by-Step Walkthrough

This guide walks you through **every step** from a fresh checkout to a running application — including how to upload images, what each result panel means, how to use bonus features, and how to run the tests.

---

## Table of Contents

1. [Prerequisites](#1-prerequisites)
2. [Installation](#2-installation)
3. [Download AI Models](#3-download-ai-models)
4. [Start the Server](#4-start-the-server)
5. [Open the Web UI](#5-open-the-web-ui)
6. [Upload an Image](#6-upload-an-image)
7. [Reading the Results](#7-reading-the-results)
8. [Bonus Features](#8-bonus-features)
9. [Using the API Directly](#9-using-the-api-directly)
10. [Running the Tests](#10-running-the-tests)
11. [Docker Deployment](#11-docker-deployment)
12. [Troubleshooting](#12-troubleshooting)

---

## 1. Prerequisites

Before you start, make sure you have the following installed:

| Requirement | Minimum Version | Check |
|---|---|---|
| Python | 3.11+ | `python3 --version` |
| pip | latest | `pip --version` |
| Internet connection | — | needed to download models (~6 GB) |
| Disk space | 10 GB free | for models + dependencies |
| GPU (optional) | CUDA-capable | dramatically speeds up inference |

> [!TIP]
> You don't need a GPU — the app will automatically fall back to CPU. Inference will just be slower (~30–60 s per image on CPU vs ~2–5 s on GPU).

---

## 2. Installation

### Step 2.1 — Navigate to the project folder

```bash
cd /Users/nikhilsharma/Count/fruit-ai
```

### Step 2.2 — Create a virtual environment

```bash
python3 -m venv .venv
```

### Step 2.3 — Activate the virtual environment

```bash
# macOS / Linux
source .venv/bin/activate

# Windows
.venv\Scripts\activate
```

You should see `(.venv)` appear at the start of your terminal prompt.

### Step 2.4 — Install all dependencies

```bash
pip install -r requirements.txt
```

This installs FastAPI, PyTorch, Ultralytics (YOLO11), Transformers (Qwen), Pillow, and everything else the app needs.

> [!NOTE]
> This step can take 5–15 minutes depending on your internet speed. PyTorch alone is several hundred MB.

### Step 2.5 — Copy the environment file

```bash
cp .env.example .env
```

The defaults in `.env` work out of the box. You only need to edit this file if you want to change ports, model variants, or confidence thresholds.

---

## 3. Download AI Models

Both models download automatically when the server starts for the first time. You can also pre-download them:

### Step 3.1 — Pre-download YOLO11

```bash
python3 -c "from ultralytics import YOLO; YOLO('yolo11n.pt'); print('YOLO ready.')"
```

This downloads `yolo11n.pt` (the nano variant, ~6 MB) into your working directory.

> [!TIP]
> For better accuracy at the cost of speed, change `YOLO_MODEL_PATH` in `.env` to `yolo11s.pt` (small), `yolo11m.pt` (medium), or `yolo11l.pt` (large).

### Step 3.2 — Pre-download Qwen2.5-VL

```bash
python3 -c "
from transformers import AutoProcessor
AutoProcessor.from_pretrained('Qwen/Qwen2.5-VL-3B-Instruct')
print('Qwen processor ready.')
"
```

The full Qwen model weights (~6 GB) download the first time the server starts. They are cached in `~/.cache/huggingface/` so this only happens once.

> [!IMPORTANT]
> Make sure you have at least **8 GB of free RAM** (or VRAM on GPU) before starting the server with Qwen loaded.

---

## 4. Start the Server

### Standard start

```bash
python3 main.py
```

### With hot-reload (recommended during development)

```bash
python3 main.py --reload
```

### Custom port

```bash
python3 main.py --port 8080
```

**What you will see in the terminal:**

```
2026-06-25 17:30:00 | INFO     | Starting up – loading AI models …
2026-06-25 17:30:02 | INFO     | Loading YOLO model from 'yolo11n.pt' on device 'cpu' …
2026-06-25 17:30:03 | INFO     | YOLO model loaded successfully.
2026-06-25 17:30:03 | INFO     | Loading Qwen model 'Qwen/Qwen2.5-VL-3B-Instruct' …
2026-06-25 17:31:45 | INFO     | Qwen model loaded successfully.
2026-06-25 17:31:45 | INFO     | All models loaded successfully. Application is ready.
INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)
```

> [!NOTE]
> The first startup takes longer because the Qwen model (~6 GB) needs to load into RAM. Subsequent startups are faster since the weights are cached.

---

## 5. Open the Web UI

Once the server is running, open your browser and go to:

```
http://localhost:8000
```

You will see the **Fruit AI** landing page with:

- A glowing **hero section** with fruit emoji particles floating around
- Three model badges: **YOLO11**, **Qwen2.5-VL-3B**, **GPU Accelerated**
- The main **upload card** below

---

## 6. Upload an Image

You have **three ways** to provide an image:

---

### Method A — Drag & Drop

1. Find a fruit photo on your computer (JPG, PNG, or WebP).
2. Drag it directly from your file manager and drop it on the dashed **drop zone** in the centre of the page.
3. The border turns green and shows the filename when the file is accepted.

---

### Method B — Click to Browse

1. Click the **"Choose File"** button inside the drop zone (or click anywhere in the drop zone).
2. A system file-picker dialog opens.
3. Select your image and click **Open**.

---

### Method C — Webcam

1. Click the **"Use Webcam"** button below the drop zone.
2. Your browser will ask for camera permission — click **Allow**.
3. A live camera feed appears.
4. Point your camera at the fruit and click **Capture**.
5. The captured frame is used as the input image.
6. Click **Close** to dismiss the webcam panel.

---

### After selecting an image

- An **Image Preview** card appears showing your photo.
- The **Analyse Image** button activates (turns purple/gradient).

### Step 6.1 — Click "Analyse Image"

Click the big **Analyse Image** button.

A **loading overlay** appears with three animated steps:

```
● YOLO11 detecting fruits       ← active (pulsing dot)
○ Qwen2.5-VL describing image
○ Merging results
```

Each step lights up as the pipeline progresses. Total wait time is typically:

| Hardware | Time |
|---|---|
| NVIDIA GPU | 2–8 seconds |
| Apple M-series | 10–25 seconds |
| CPU only | 30–120 seconds |

---

## 7. Reading the Results

Once analysis is complete, the overlay dismisses and **two result cards** appear side by side (stacked on mobile).

---

### 7.1 — Image Preview (Tabs)

The preview card now has two tabs:

| Tab | What it shows |
|---|---|
| **Original** | Your uploaded image, unchanged |
| **Annotated** | Same image with coloured **bounding boxes** drawn by YOLO11 |

Click **Annotated** to see every detected fruit outlined with:
- A **coloured rectangle** around it
- A **label** showing the class name and confidence (e.g. `apple 97%`)

Each fruit class gets a unique colour so they are easy to distinguish.

---

### 7.2 — Detected Fruits Card (left)

This card shows:

#### Total badge
A purple pill in the top-right showing the **total fruit count** (e.g. `10 Total`).

#### Per-class count list
Each detected fruit class appears as a row:

```
🔵  Apple    ████████████░░░   5
🟢  Banana   ██████░░░░░░░░░   2
🟡  Orange   ████░░░░░░░░░░░   3
```

- The **coloured dot** matches the bounding box colour on the annotated image.
- The **bar** fills proportionally to the highest count.
- The **number** on the right is the exact count.

#### Donut chart
A canvas-drawn donut chart shows the proportion of each fruit class. The **centre** shows the total count.

---

### 7.3 — Image Description Card (right)

This card shows:

#### Description text box
A paragraph generated by **Qwen2.5-VL** describing:
- The **colours** of the fruits
- Their **arrangement** (e.g. in a basket, on a plate, scattered)
- **Freshness** or **ripeness** if visually inferable
- Overall scene context

Example:
> *"The image contains a collection of fresh red apples and ripe yellow bananas neatly arranged in a wicker fruit basket. The apples appear firm and glossy, suggesting high freshness, while the bananas show slight speckling consistent with optimal ripeness."*

> [!NOTE]
> Qwen deliberately does **not** count — that is YOLO's job. The description is purely qualitative.

#### Raw Detections (expandable)

Click **"Show raw detections"** to expand a table with every individual YOLO detection:

| # | Class | Confidence | Bounding Box |
|---|---|---|---|
| 1 | apple | 97.4% | [12, 18, 145, 201] |
| 2 | banana | 88.1% | [220, 45, 380, 190] |

- **Confidence pills** are colour-coded:
  - Green = > 75% (high confidence)
  - Yellow = 50–75% (medium)
  - Red = < 50% (low)
- **Bounding Box** values are pixel coordinates: `[x1, y1, x2, y2]`

---

## 8. Bonus Features

### 8.1 — Download Results as JSON

Click **Download JSON** in the description card.

A file named `fruit-ai-result-<timestamp>.json` downloads containing the full structured response:

```json
{
  "fruit_counts": { "apple": 5, "banana": 2 },
  "total_fruits": 7,
  "detections": [ ... ],
  "description": "...",
  "original_image_url": "/uploads/abc.jpg",
  "annotated_image_url": "/uploads/abc_annotated.jpg"
}
```

---

### 8.2 — Dark / Light Mode

Click the **moon / sun icon** in the top-right header to toggle between dark and light mode.

Your preference is saved in `localStorage` and persists across browser sessions.

---

### 8.3 — Analysis History

Click the **clock icon** in the top-right header to open the **History panel**.

It shows your last **20 analyses**, each with:
- Thumbnail of the image
- Filename and timestamp
- Total fruit count and class names

**Click any history item** to instantly restore that analysis — both the preview and the results reappear without re-running inference.

Click **Clear All** to wipe the history.

---

### 8.4 — Upload Another Image

Simply drop a new image or click the drop zone again. The results from the previous analysis stay visible until you click **Analyse Image** for the new file.

---

## 9. Using the API Directly

The interactive Swagger API docs are at:

```
http://localhost:8000/docs
```

### Single image upload via curl

```bash
curl -X POST http://localhost:8000/upload \
  -F "image=@/path/to/your/fruit.jpg" \
  | python3 -m json.tool
```

### Batch upload via curl

```bash
curl -X POST http://localhost:8000/upload/batch \
  -F "images=@apple.jpg" \
  -F "images=@banana.jpg" \
  | python3 -m json.tool
```

### Health check

```bash
curl http://localhost:8000/health
# → {"status":"ok","version":"1.0.0"}
```

---

## 10. Running the Tests

The test suite uses **pytest** with mocked AI models so no GPU is required.

```bash
# Make sure you are in the fruit-ai directory with .venv active
cd /Users/nikhilsharma/Count/fruit-ai
source .venv/bin/activate

# Run all tests
pytest

# Run a specific test file
pytest tests/test_counter.py -v

# Run with coverage report
pip install pytest-cov
pytest --cov=. --cov-report=html
open htmlcov/index.html
```

**Expected output:**

```
tests/test_counter.py::TestCountFruits::test_empty_detections PASSED
tests/test_counter.py::TestCountFruits::test_single_class PASSED
tests/test_aggregator.py::TestAggregateResults::test_returns_dict PASSED
tests/test_routes.py::TestUploadEndpoint::test_upload_valid_jpeg PASSED
========================= 18 passed in 3.42s =========================
```

---

## 11. Docker Deployment

If you prefer Docker instead of a local Python environment:

### Step 11.1 — Build and start

```bash
cd /Users/nikhilsharma/Count/fruit-ai
docker-compose up --build
```

### Step 11.2 — First run

On first run Docker will:
1. Build the image (installs all Python deps)
2. Start the container
3. Download YOLO weights and Qwen model weights (cached in a named volume)

### Step 11.3 — Access the app

```
http://localhost:8000
```

### Stop the container

```bash
docker-compose down
```

> [!TIP]
> The `hf_cache` Docker volume persists Qwen model weights across container restarts so you do not re-download 6 GB every time.

---

## 12. Troubleshooting

### "No module named 'ultralytics'"

```bash
pip install ultralytics
```

### "No module named 'qwen_vl_utils'"

```bash
pip install qwen-vl-utils
```

### Server starts but models fail to load

Check the terminal output for the actual error. Common causes:

| Symptom | Fix |
|---|---|
| `OSError: No space left on device` | Free up disk space (models need ~8 GB) |
| `torch.cuda.OutOfMemoryError` | Set `QWEN_DEVICE=cpu` in `.env` |
| Connection timeout downloading Qwen | Check internet; retry |
| `FileNotFoundError: yolo11n.pt` | Run the pre-download step in section 3.1 |

### Browser shows "Frontend not found"

Make sure you are running from the `fruit-ai/` directory:

```bash
cd /Users/nikhilsharma/Count/fruit-ai
python3 main.py
```

### Annotated tab is disabled after analysis

This happens when the annotation drawing step fails (e.g. missing font on the OS). The inference results are still returned; only the visual overlay is missing. Check the terminal for a WARNING log.

### Very slow inference

- If on CPU: this is expected. Try setting `QWEN_DEVICE=mps` on Apple Silicon Macs for a speedup.
- Try a smaller YOLO model: `YOLO_MODEL_PATH=yolo11n.pt` (already the default nano).

---

## Summary — Quick Reference

```bash
# 1. Install
pip install -r requirements.txt

# 2. Start server
python3 main.py

# 3. Open browser
# → http://localhost:8000

# 4. Upload image → click Analyse Image → read results

# 5. Run tests
pytest
```

That is everything you need to know to use **Fruit AI** end-to-end.
