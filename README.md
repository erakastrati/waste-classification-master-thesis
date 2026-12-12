# Waste Classification — Master Thesis

Web app and ML pipeline for classifying household waste into 6 categories:
**cardboard, glass, metal, paper, plastic, trash**.

The WasteAI application uses the accepted EXP-011 checkpoint with the five-view TTA inference configuration.
EXP-011 is sequential classifier adaptation with a frozen backbone.
The interface shows the recorded Real World Dataset results for that checkpoint: 73.17% (439/600) without TTA and 74.83% (449/600) with five-view TTA. Those figures are closed experimental results. They are not the score of an individual prediction, and the application does not recompute them. Historical figures such as 92.2% and 80.33% are not the performance of this checkpoint and are not shown.
The count 16,538 is the number of images in the EXP-011 training configuration. It is not the cumulative number of unique images across the sequential training process.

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
Loading accepted EXP-011 checkpoint...
Accepted EXP-011 checkpoint loaded.
 * Running on http://127.0.0.1:5000
```

Open in your browser: **http://127.0.0.1:5000**

Upload a photo of waste. The app returns the predicted class, the model's output score, the six category scores, and a recycling tip. The score is the largest averaged class output after five-view TTA. It is not a calibrated probability of being correct. JPEG, PNG, GIF (first frame), and BMP are accepted, up to 10 MB. HEIC and WebP are not accepted by the locked decoder.

Press `Ctrl + C` in the terminal to stop the server.

---

## How the app works

| File | Role |
|------|------|
| `app.py` | Flask backend — loads model, serves UI, `/predict` endpoint |
| `templates/index.html` | Frontend UI |
| `src/inference/wasteai_exp011.py` | Accepted EXP-011 five-view TTA inference |
| `experiments/EXP-011-proposed-2026_11_27/weighted/seed_42/best.keras` | Accepted weights, excluded from Git |

On startup the application verifies the checkpoint checksum and loads the model once (~10–20 s on first run). Each prediction runs the five locked views in one forward pass with training mode disabled. Decoding uses TensorFlow RGB conversion and does not apply EXIF orientation, matching the locked evaluation decoder. After classification, the preview is replaced by that decoded image.

---

## Screenshots for Appendix A

Use new photographs taken for the demonstration. Do not use images from `data/real_test_dataset/` or any other copy of the 600-image Real World Dataset.

1. Start the application with the command above and open http://127.0.0.1:5000.
2. Export each demonstration photo so the stored pixels already have the intended orientation. The accepted decoder does not apply an EXIF orientation tag. A phone JPEG can otherwise be shown upright by the browser and sideways to the model.
3. Capture the home page, including the recorded results 73.17% (439/600) and 74.83% (449/600), the six categories, 16,538 EXP-011 training images, and 600 Real World Dataset evaluation images.
4. Upload one demonstration photo, then capture the preview.
5. Choose **Klasifiko imazhin**. Capture the predicted category, the model score, the six-category distribution, the recycling tip, and any heuristic warning.
6. For the warning states, the application shows a stronger warning when the displayed score is below 50, and a milder warning when it is from 50 up to but not including 70. Do not choose or crop photographs in order to tune these cuts. They are application heuristics, not a result measured on the Real World Dataset.
7. Keep the captured files outside the Real World Dataset directory and outside the experimental artifact directories.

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
