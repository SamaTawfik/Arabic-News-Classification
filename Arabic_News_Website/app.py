"""Project 4: web interface for the already trained AraBERT model."""
from pathlib import Path
from threading import Lock
import json
import re
import sys

from flask import Flask, jsonify, render_template, request

APP_DIR = Path(__file__).resolve().parent
RUN_ID = "20261218_031920_237919"
MAX_CHARACTERS = 20000
CATEGORIES = {
    "Culture": "ثقافة",
    "Finance": "اقتصاد",
    "Medical": "صحة",
    "Politics": "سياسة",
    "Religion": "دين",
    "Sports": "رياضة",
    "Tech": "تكنولوجيا",
}


def load_predictor():
    # For hosting, place the full best_model next to app.py.
    # For local use, keep this website folder inside Arabic_News_Project.
    model_dir = APP_DIR / "best_model"
    if not model_dir.is_dir():
        model_dir = APP_DIR.parent / "training_runs" / RUN_ID / "best_model"

    required = [
        "predict.py", "project4_preprocessing.py", "training_config.json",
        "label_map.json", "config.json"
    ]
    missing = [name for name in required if not (model_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing saved model files in {model_dir}: {missing}")

    if not list(model_dir.glob("*.safetensors")) and not list(model_dir.glob("pytorch_model*.bin")):
        raise FileNotFoundError(f"Trained model weights are missing in {model_dir}.")

    config = json.loads((model_dir / "training_config.json").read_text(encoding="utf-8"))
    labels = json.loads((model_dir / "label_map.json").read_text(encoding="utf-8"))
    if set(labels) != set(CATEGORIES):
        raise ValueError("The saved label map does not match the seven project categories.")

    # Import the original inference function; do not retrain or repeat cleaning.
    sys.path.insert(0, str(model_dir.resolve()))
    from predict import predict

    print("Loaded model:", model_dir.resolve())
    return predict, config


def validate_text(text):
    if not isinstance(text, str) or not text.strip():
        return "من فضلك أدخل عنوان خبر أو نص مقال."
    if len(text) > MAX_CHARACTERS:
        return "النص طويل جدًا. اختصره إلى 20,000 حرف أو أقل."
    words = re.findall(r"[\u0621-\u063A\u0641-\u064A]+", text)
    if not words:
        return "من فضلك أدخل خبرًا باللغة العربية."
    if len(words) < 2 or sum(map(len, words)) < 4:
        return "اكتب جملة أو عنوانًا أكثر وضوحًا."
    return None


def create_app(predictor=None, model_config=None):
    app = Flask(__name__)
    app.json.ensure_ascii = False
    app.config["MAX_CONTENT_LENGTH"] = 128 * 1024
    if predictor is None:
        predictor, model_config = load_predictor()

    # Serialize inference so concurrent demo requests cannot overload the GPU.
    lock = Lock()

    @app.get("/")
    def home():
        return render_template(
            "index.html", categories=CATEGORIES, max_length=model_config["max_length"],
            max_characters=MAX_CHARACTERS
        )

    @app.post("/api/predict")
    def classify():
        body = request.get_json(silent=True)
        text = body.get("text") if isinstance(body, dict) else None
        error = validate_text(text)
        if error:
            return jsonify(error=error), 400

        try:
            with lock:
                result = predictor(text.strip())
            if "error" in result:
                return jsonify(error="لم يتم العثور على نص صالح للتصنيف."), 400
            category = result["category"]
            score = float(result["confidence"])
            if category not in CATEGORIES or not 0 <= score <= 1:
                raise ValueError("Invalid model prediction")
            return jsonify(
                category=category,
                arabic_category=CATEGORIES[category],
                confidence=score,
                # Presentation-only heuristic, not a calibrated decision threshold.
                low_confidence=score < 0.50
            )
        except Exception:
            app.logger.exception("Inference failed.")
            return jsonify(error="تعذر تصنيف الخبر. حاول مرة أخرى."), 500

    @app.errorhandler(413)
    def payload_too_large(_error):
        return jsonify(error="حجم النص أكبر من الحد المسموح."), 413

    return app


if __name__ == "__main__":
    from waitress import serve
    app = create_app()
    print("Website: http://127.0.0.1:8080")
    # Bind locally and use a WSGI server (no debug mode).
    serve(app, host="127.0.0.1", port=8080, threads=4, max_request_body_size=128 * 1024)
