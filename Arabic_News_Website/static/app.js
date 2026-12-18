"use strict";

const examples = {
  Culture: "افتتح معرض للكتاب بمشاركة عدد من دور النشر العربية.",
  Finance: "قرر البنك المركزي تثبيت أسعار الفائدة خلال اجتماعه الأخير.",
  Medical: "أعلنت وزارة الصحة عن افتتاح مركز طبي جديد.",
  Politics: "عقد وزراء الخارجية اجتماعًا لمناقشة الأوضاع الإقليمية.",
  Religion: "نظم الأزهر الشريف مسابقة لحفظ القرآن الكريم وتجويده.",
  Sports: "حقق المنتخب المصري الفوز في المباراة النهائية.",
  Tech: "أطلقت شركة هاتفًا جديدًا يدعم تقنيات الذكاء الاصطناعي."
};

const form = document.getElementById("classify-form");
const input = document.getElementById("news-text");
const count = document.getElementById("character-count");
const clear = document.getElementById("clear-button");
const button = document.getElementById("classify-button");
const error = document.getElementById("form-error");
const result = document.getElementById("prediction");
const empty = document.getElementById("result-pending");
const status = document.getElementById("result-status");
const categoryAr = document.getElementById("category-ar");
const categoryEn = document.getElementById("category-en");
const confidenceValue = document.getElementById("confidence-value");
const meter = document.getElementById("confidence-meter");
const fill = document.getElementById("confidence-fill");
const warning = document.getElementById("confidence-warning");
const note = document.getElementById("confidence-note");
const topicButtons = document.querySelectorAll(".topic");

function updateCount() {
  count.textContent = input.value.length.toLocaleString("en-US") + " / " + input.maxLength.toLocaleString("en-US");
}

function resetResult() {
  error.hidden = true;
  error.textContent = "";
  result.hidden = true;
  empty.hidden = false;
  status.textContent = "في انتظار الخبر";
  warning.hidden = true;
  fill.style.width = "0%";
  meter.setAttribute("aria-valuenow", "0");
}

function showError(message) {
  error.textContent = message;
  error.hidden = false;
  status.textContent = "لم يتم التصنيف";
}

function setLoading(loading) {
  button.disabled = loading;
  clear.disabled = loading;
  input.readOnly = loading;
  topicButtons.forEach(topic => { topic.disabled = loading; });
  button.textContent = loading ? "جارٍ التصنيف..." : "تصنيف الخبر ←";
}

input.addEventListener("input", () => {
  updateCount();
  resetResult();
});

clear.addEventListener("click", () => {
  input.value = "";
  updateCount();
  resetResult();
  input.focus();
});

topicButtons.forEach(topic => {
  topic.addEventListener("click", () => {
    input.value = examples[topic.dataset.category];
    updateCount();
    resetResult();
    input.focus();
  });
});

form.addEventListener("submit", async event => {
  event.preventDefault();
  const text = input.value.trim();
  resetResult();
  if (!text) {
    showError("من فضلك أدخل عنوان خبر أو نص مقال.");
    input.focus();
    return;
  }
  setLoading(true);
  status.textContent = "جارٍ التصنيف";
  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text })
    });
    const data = await response.json();
    if (!response.ok || data.error) {
      showError(data.error || "تعذر تصنيف الخبر.");
      return;
    }
    const percent = (data.confidence * 100).toFixed(2);
    categoryAr.textContent = data.arabic_category;
    categoryEn.textContent = data.category;
    confidenceValue.textContent = percent + "%";
    meter.setAttribute("aria-valuenow", percent);
    fill.style.width = percent + "%";
    note.textContent = "درجة ثقة النموذج في التصنيف المتوقع.";
    warning.hidden = !data.low_confidence;
    empty.hidden = true;
    result.hidden = false;
    status.textContent = "اكتمل التصنيف";
  } catch (err) {
    showError("تعذر الاتصال بخادم النموذج. تأكد من تشغيل التطبيق وحاول مرة أخرى.");
  } finally {
    setLoading(false);
  }
});

updateCount();
