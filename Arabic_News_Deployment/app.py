"""Project 4 GUI: reuse the exact trained AraBERT model from Notebook 02."""
from pathlib import Path
import argparse
import json
import re
import sys

import gradio as gr

APP_DIR = Path(__file__).resolve().parent
RUN_ID = "20261218_031920_237919"

# Deployment: copy best_model beside app.py.
# Local: keep this folder inside the existing Arabic_News_Project.
MODEL_DIR = APP_DIR / "best_model"
if not MODEL_DIR.is_dir():
    MODEL_DIR = APP_DIR.parent / "training_runs" / RUN_ID / "best_model"

required = ["predict.py", "project4_preprocessing.py",
            "config.json", "training_config.json", "label_map.json"]
missing = [name for name in required if not (MODEL_DIR / name).is_file()]
if missing:
    raise FileNotFoundError(
        f"Saved model package not found at {MODEL_DIR}. "
        f"Missing: {missing}. Copy the complete best_model folder beside app.py."
    )

if not list(MODEL_DIR.glob("*.safetensors")) and not (MODEL_DIR / "pytorch_model.bin").is_file() and not (MODEL_DIR / "pytorch_model.bin.index.json").is_file():
    raise FileNotFoundError("Missing trained weights in best_model. Copy the full folder.")

config = json.loads((MODEL_DIR / "training_config.json").read_text(encoding="utf-8"))
MAX_LENGTH = config["max_length"]

# Use the original saved inference module and preprocessing without changes.
sys.path.insert(0, str(MODEL_DIR.resolve()))
from predict import predict

CATEGORIES = {
    "Culture": "ثقافة", "Finance": "اقتصاد", "Medical": "صحة",
    "Politics": "سياسة", "Religion": "دين", "Sports": "رياضة",
    "Tech": "تكنولوجيا"
}
MAX_CHARACTERS = 20000


def classify(news):
    if not isinstance(news, str) or not news.strip():
        return "", "", "من فضلك أدخل عنوان خبر أو نص مقال."
    news = news.strip()

    if len(news) > MAX_CHARACTERS:
        return "", "", "النص طويل جدًا. اختصره إلى 20,000 حرف أو أقل."
    arabic_words = re.findall(r"[\u0621-\u063A\u0641-\u064A]+", news)
    if not arabic_words:
        return "", "", "من فضلك أدخل خبرًا باللغة العربية."
    if len(arabic_words) < 2 or sum(map(len, arabic_words)) < 4:
        return "", "", "اكتب عنوانًا أو جملة أكثر وضوحًا."

    result = predict(news)
    if "error" in result:
        return "", "", "لم يتم العثور على نص صالح بعد التنظيف."

    category = result["category"]
    confidence = float(result["confidence"])
    message = "تم تصنيف الخبر."
    # UI-only indication, NOT a calibrated confidence threshold or model change.
    if confidence < 0.50:
        message = "درجة الثقة منخفضة؛ قد يكون الخبر متعلقًا بأكثر من موضوع."
    return f"{CATEGORIES[category]} | {category}", f"{confidence:.2%}", message


demo = gr.Interface(
    fn=classify,
    inputs=gr.Textbox(
        label="نص الخبر | Arabic news",
        placeholder="أدخل عنوانًا إخباريًا أو مقالًا عربيًا هنا...",
        lines=7,
        rtl=True
    ),
    outputs=[
        gr.Textbox(label="التصنيف | Predicted category", interactive=False),
        gr.Textbox(label="درجة الثقة | Model confidence", interactive=False),
        gr.Textbox(label="الحالة | Status", interactive=False, rtl=True)
    ],
    title="Arabic News Classifier",
    description=(
        "تصنيف الأخبار العربية إلى سبع فئات باستخدام AraBERT. "
        f"يستخدم النموذج أول {MAX_LENGTH} رمزًا (tokens) من النص. "
        "درجة الثقة هي قيمة Softmax وليست ضمانًا لصحة التصنيف."
    ),
    examples=[
        ["افتتح معرض للكتاب بمشاركة عدد من دور النشر العربية"],
        ["أعلنت وزارة الصحة عن افتتاح مركز طبي جديد"],
        ["فاز المنتخب الوطني في المباراة النهائية"],
        ["أطلقت الشركة هاتفًا جديدًا يدعم تقنيات الذكاء الاصطناعي"],
    ],
    cache_examples=False,
    flagging_mode="never",
    submit_btn="تصنيف الخبر | Classify",
    clear_btn="مسح | Clear",
    analytics_enabled=False
)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--share", action="store_true",
                        help="Expose a temporary public Gradio URL.")
    args = parser.parse_args()
    demo.launch(share=args.share)
