import os
import io
import base64
import numpy as np

os.environ.setdefault("FLASK_SKIP_DOTENV", "1")

from flask import Flask, request, jsonify, render_template
from PIL import Image
from werkzeug.exceptions import RequestEntityTooLarge
from src.inference.wasteai_exp011 import (
    CLASS_NAMES,
    CheckpointError,
    InvalidUploadError,
    load_accepted_model,
    predict_upload,
)

app = Flask(__name__)

# Recorded EXP-011 results on the closed Real World Dataset evaluation.
# The application displays these figures. It does not recompute them and it
# does not open that dataset. 439/600 = 73.17%; 449/600 = 74.83%.
N_CATEGORIES = 6
TRAINING_IMAGES = 16538
TRAINING_IMAGES_DISPLAY = "16,538"
EVALUATION_IMAGES = 600
RECORDED_WITHOUT_TTA_CORRECT = 439
RECORDED_WITHOUT_TTA_N = 600
RECORDED_WITHOUT_TTA_PERCENT = "73.17%"
RECORDED_WITH_TTA_CORRECT = 449
RECORDED_WITH_TTA_N = 600
RECORDED_WITH_TTA_PERCENT = "74.83%"

# Application-level warning rules. They are not calibrated probabilities
# and they were not tuned on the Real World Dataset.
VERY_LOW_SCORE_BELOW = 50
LOW_SCORE_BELOW = 70
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
UPLOAD_TOO_LARGE = "Imazhi kalon kufirin prej 10 MB"
SCORE_MEANING = (
    "Vlera me e larte e daljes se modelit pas pese pamjeve TTA. "
    "Nuk eshte saktesia e regjistruar e eksperimentit dhe nuk eshte "
    "nje probabilitet i kalibruar."
)

# The image itself is limited to 10 MB. The extra mebibyte allows the
# multipart wrapper to reach the view, where the image size is checked.
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES + (1024 * 1024)

# ==========================================
# Configuration
# ==========================================

# Accepted EXP-011 checkpoint, repository-relative. Verified by SHA-256
# before load. The historical garbage checkpoint is not a fallback.

CLASS_INFO = {
    "cardboard": {
        "icon": "📦",
        "color": "#8B6914",
        "tip": "Palos kartonin dhe hiq shiritin ngjites para riciklimit"
    },
    "glass": {
        "icon": "🍶",
        "color": "#4A90D9",
        "tip": "Shpelaj enet prej qelqi para se te hedhesh ne koshin per qelq"
    },
    "metal": {
        "icon": "🥫",
        "color": "#7F8C8D",
        "tip": "Zbraz dhe shperlaj kanaqet. Hiq etiketat nese eshte e mundur"
    },
    "paper": {
        "icon": "📄",
        "color": "#27AE60",
        "tip": "Mbaje letren te thate. Letra e yndyrshme (si kutite e picave) hidhet te mbeturinat e pergjithshme"
    },
    "plastic": {
        "icon": "♻️",
        "color": "#E74C3C",
        "tip": "Kontrollo numrin e riciklimit ne fund te produktit para ndarjes"
    },
    "trash": {
        "icon": "🗑️",
        "color": "#95A5A6",
        "tip": "Ky objekt nuk mund te riciklohet. Hidhe te mbeturinat e pergjithshme"
    },
}

print("Loading accepted EXP-011 checkpoint...")
try:
    model = load_accepted_model()
except CheckpointError as exc:
    print(f"WasteAI cannot start: {exc}")
    raise
print("Accepted EXP-011 checkpoint loaded.")


# ==========================================
# Routes
# ==========================================

def heuristic_warning(displayed_score):
    """Warn from the rounded score shown to the user.

    A score below 50 is the stronger warning. A score from 50 up to, but
    not including, 70 is the milder warning. These cuts are application
    heuristics, not a calibrated probability of being correct.
    """
    if displayed_score < VERY_LOW_SCORE_BELOW:
        return {
            "level": "very_low",
            "message": (
                f"Paralajmerim heuristik i aplikacionit ({displayed_score}%): "
                f"rezultati i modelit eshte nen {VERY_LOW_SCORE_BELOW}%. "
                "Kjo nuk eshte nje probabilitet i kalibruar i saktese. "
                "Nje foto ku objekti duket qarte mund te jete me e lexueshme."
            ),
        }
    if displayed_score < LOW_SCORE_BELOW:
        return {
            "level": "low",
            "message": (
                f"Paralajmerim heuristik i aplikacionit ({displayed_score}%): "
                f"rezultati i modelit eshte nen {LOW_SCORE_BELOW}%. "
                "Kjo nuk eshte nje probabilitet i kalibruar i saktese."
            ),
        }
    return {"level": "none", "message": ""}


def display_thumbnail(rgb):
    """Build a display preview from the decoded RGB image.

    This image is not model input. The long side is limited to 360 pixels
    and the aspect ratio is kept. EXIF orientation is not applied.
    """
    image = Image.fromarray(np.asarray(rgb, dtype=np.uint8))
    image.thumbnail((360, 360))
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


@app.errorhandler(RequestEntityTooLarge)
def upload_too_large(_error):
    return jsonify({"error": UPLOAD_TOO_LARGE}), 413


@app.route("/")
def index():
    return render_template(
        "index.html",
        n_categories=N_CATEGORIES,
        training_images_display=TRAINING_IMAGES_DISPLAY,
        evaluation_images=EVALUATION_IMAGES,
        recorded_without_tta_percent=RECORDED_WITHOUT_TTA_PERCENT,
        recorded_without_tta_count=(
            f"{RECORDED_WITHOUT_TTA_CORRECT}/{RECORDED_WITHOUT_TTA_N}"
        ),
        recorded_with_tta_percent=RECORDED_WITH_TTA_PERCENT,
        recorded_with_tta_count=(
            f"{RECORDED_WITH_TTA_CORRECT}/{RECORDED_WITH_TTA_N}"
        ),
        max_upload_bytes=MAX_UPLOAD_BYTES,
    )


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "Asnje imazh nuk eshte ngarkuar"}), 400

    file = request.files["image"]

    if file.filename == "":
        return jsonify({"error": "Asnje file nuk eshte zgjedhur"}), 400

    try:
        data = file.read()
        if len(data) > MAX_UPLOAD_BYTES:
            return jsonify({"error": UPLOAD_TOO_LARGE}), 413

        rgb, predictions = predict_upload(model, data)
        confidence_scores = {
            CLASS_NAMES[i]: round(float(predictions[i]) * 100, 2)
            for i in range(len(CLASS_NAMES))
        }

        predicted_class = CLASS_NAMES[int(np.argmax(predictions))]
        confidence = round(float(np.max(predictions)) * 100, 2)
        info = CLASS_INFO[predicted_class]
        warning = heuristic_warning(confidence)

        return jsonify({
            "predicted_class": predicted_class,
            "confidence": confidence,
            "all_scores": confidence_scores,
            "icon": info["icon"],
            "color": info["color"],
            "tip": info["tip"],
            "image_b64": display_thumbnail(rgb),
            "score_meaning": SCORE_MEANING,
            "score_is_calibrated_probability": False,
            "heuristic_very_low_below": VERY_LOW_SCORE_BELOW,
            "heuristic_low_below": LOW_SCORE_BELOW,
            "heuristic_warning": warning,
        })

    except InvalidUploadError as exc:
        return jsonify({"error": str(exc)}), 400
    except CheckpointError as exc:
        return jsonify({"error": str(exc)}), 500
    except Exception:
        return jsonify({
            "error": "Parashikimi deshtoi. Kontrolloni imazhin dhe riprovoni."
        }), 500


if __name__ == "__main__":
    app.run(debug=False, port=5000, use_reloader=False)
