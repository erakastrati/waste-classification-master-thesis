# Waste Classification — Master Thesis

Web app and ML pipeline for classifying household waste into 6 categories:
**cardboard, glass, metal, paper, plastic, trash**.

The WasteAI application uses the accepted EXP-011 checkpoint with the five-view TTA inference configuration.
EXP-011 is sequential classifier adaptation with a frozen backbone.
The application does not display a held-out accuracy. Historical figures such as 92.2% and 80.33% are not the performance of this checkpoint.

---

## Requirements

| Tool | Version |
|------|---------|
| Python | **3.9** (recommended — TensorFlow 2.16 works best here) |
| pip | latest |

> **Note:** The accepted weights are required and are **not** included in Git.  
> Place this file at the repository-relative path  
> `experiments/EXP-011-proposed-2026_11_27/weighted/seed_42/best.keras`  
> SHA-256: `cc5400fca71b70534229462d63dd7407a94a5b437fee201c10161ea84154a8e2`  
> If the file is missing or the checksum differs, the application stops. It does not load a historical checkpoint.

---

## Setup (first time only)

Open a terminal and go to the project folder:

```bash
cd waste-classification-master-thesis
```

### 1. Create and activate virtual environment

```bash
python3.9 -m venv venv
source venv/bin/activate        # macOS / Linux
# venv\Scripts\activate         # Windows
```

### 2. Install dependencies

For the **web app only** (minimal):

```bash
pip install -r requirements-app.txt
```

For **full project** (training, evaluation, notebooks):

```bash
pip install -r requirements.txt
pip install flask               # Flask is needed for app.py
```

---

## Run the web app

Make sure you are inside the project folder and the virtual environment is active.

```bash
source venv/bin/activate
python app.py
```

Or without activating venv:

```bash
./venv/bin/python app.py
```

You should see:

```
Loading model...
Model loaded.
 * Running on http://127.0.0.1:5000
```

Open in your browser: **http://127.0.0.1:5000**

Upload a photo of waste → the app returns the predicted class, confidence score, and a recycling tip.

Press `Ctrl + C` in the terminal to stop the server.

---

## How the app works

| File | Role |
|------|------|
| `app.py` | Flask backend — loads model, serves UI, `/predict` endpoint |
| `templates/index.html` | Frontend UI |
| `src/inference/wasteai_exp011.py` | Accepted EXP-011 five-view TTA inference |
| `experiments/EXP-011-proposed-2026_11_27/weighted/seed_42/best.keras` | Accepted weights, excluded from Git |

On startup the application verifies the checkpoint checksum and loads the model once (~10–20 s on first run). Each prediction runs the five locked views in one forward pass with training mode disabled. Decoding uses TensorFlow RGB conversion and does not apply EXIF orientation, matching the locked evaluation decoder.

---

## Project structure (main folders)

```
waste-classification-master-thesis/
├── app.py                          # Web app entry point
├── requirements-app.txt            # Minimal deps for the app
├── requirements.txt                # Full project deps
├── templates/index.html            # Web UI
├── src/
│   ├── data/                       # Dataset preparation scripts
│   ├── training/                   # Model training scripts
│   ├── inference/                  # TTA prediction
│   └── evaluation/                 # Real-world evaluation scripts
├── data/
│   ├── real_test_dataset/          # Held-out real photos (600, never used for training)
│   └── garbage-v2-prepared/        # Training data
└── experiments/
    └── EXP-011-proposed-2026_11_27/weighted/seed_42/best.keras  # accepted weights, not in Git
```

---

## Real test dataset

Location: `data/real_test_dataset/`

```
data/real_test_dataset/
├── ✅cardboard/   → cardboard1.jpg … cardboard100
├── ✅glass/       → glass1.png … glass100
├── ✅metal/       → metal1.jpg … metal100
├── ✅paper/       → paper1.jpeg … paper100
├── ✅plastic/     → plastic1.png … plastic100
└── ✅trash/       → trash1.jpg … trash100
```

100 photos per class, 600 total. This set is **never used during training** — only for final evaluation.

---

## Held-out evaluation

The accepted Real World Dataset evaluation is closed. WasteAI does not open, score, or select a model on that dataset. Do not use `python -m src.evaluation.evaluate_tta` to score it. That historical script is not the application inference path.

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `No module named 'flask'` | `pip install flask` |
| `No module named 'tensorflow'` | `pip install -r requirements-app.txt` |
| Checkpoint missing or checksum mismatch | Restore `experiments/EXP-011-proposed-2026_11_27/weighted/seed_42/best.keras` with SHA-256 `cc5400fca71b70534229462d63dd7407a94a5b437fee201c10161ea84154a8e2`. The app will not start on another file. |
| App slow on first prediction | Normal — TensorFlow warms up on first inference |
| Port 5000 already in use | Change port in `app.py`: `app.run(port=5001)` |

---

## Classes

| Class | Icon | Description |
|-------|------|-------------|
| cardboard | 📦 | Cardboard boxes, packaging |
| glass | 🍶 | Glass bottles and jars |
| metal | 🥫 | Cans, metal containers |
| paper | 📄 | Paper, newspapers |
| plastic | ♻️ | Plastic bottles, packaging |
| trash | 🗑️ | Non-recyclable / mixed waste |
