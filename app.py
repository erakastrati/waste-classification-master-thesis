import os
import io
import base64
import numpy as np

os.environ.setdefault("FLASK_SKIP_DOTENV", "1")

from flask import Flask, request, jsonify, render_template
from PIL import Image
from src.inference.wasteai_exp011 import (
    CLASS_NAMES,
    CheckpointError,
    InvalidUploadError,
    load_accepted_model,
    predict_upload,
)

app = Flask(__name__)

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
        "tip": "Mbaje letren te thate. Letra e yndyrshme (si kutite e picave) hidhet te mbeturinat e pergjithshm"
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

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "Asnje imazh nuk eshte ngarkuar"}), 400

    file = request.files["image"]

    if file.filename == "":
        return jsonify({"error": "Asnje file nuk eshte zgjedhur"}), 400

    try:
        rgb, predictions = predict_upload(model, file.read())
        confidence_scores = {
            CLASS_NAMES[i]: round(float(predictions[i]) * 100, 2)
            for i in range(len(CLASS_NAMES))
        }

        predicted_class = CLASS_NAMES[int(np.argmax(predictions))]
        confidence      = round(float(np.max(predictions)) * 100, 2)
        info            = CLASS_INFO[predicted_class]

        # Thumbnail uses the same decoded RGB pixels as inference.
        # EXIF orientation is not applied, matching the locked decoder.
        buf = io.BytesIO()
        Image.fromarray(np.asarray(rgb, dtype=np.uint8)).resize((300, 300)).save(
            buf, format="JPEG", quality=85
        )
        encoded_img = base64.b64encode(buf.getvalue()).decode("utf-8")

        return jsonify({
            "predicted_class": predicted_class,
            "confidence":      confidence,
            "all_scores":      confidence_scores,
            "icon":            info["icon"],
            "color":           info["color"],
            "tip":             info["tip"],
            "image_b64":       encoded_img,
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
