---
title: Arabic News Classifier
emoji: 📰
colorFrom: blue
colorTo: green
sdk: gradio
python_version: "3.11"
app_file: app.py
suggested_hardware: cpu-basic
---

# Arabic News Classifier — Project 4

A seven-category Arabic news classifier using a fine-tuned AraBERT model.
The interface reuses the saved `best_model/predict.py` from Notebook 02 and the exact text preprocessing, tokenizer, and label map. No training is done by the application.

## Model results

- Held-out SANAD test: 711/735 correct; accuracy 96.73%, macro F1 96.74%.
- External headlines: 34/35 correct; accuracy 97.14%, macro F1 97.11%.
- The external sample is small; these figures do not guarantee accuracy for arbitrary future news.
- Best validation configuration: V1, 128 tokens, learning rate 2e-5, best epoch 2.
- A softmax confidence score is not a calibrated measure of correctness.

## 1. Local setup (Windows)

Extract this folder inside `D:\Arabic_News_Project`. The app automatically looks for the completed training run under the parent project folder if no `best_model` folder is beside `app.py`.

Open Anaconda Prompt or a terminal with conda available:

```bat
conda activate scnn_env
cd /d D:\Arabic_News_Project\Arabic_News_Deployment
python -m pip install "gradio>=5.49,<7"
python app.py
```

Open the local URL printed in the terminal. You can enter any Arabic headline or short article. Try the four original examples, blank text, and Latin-only text.
Because this environment already trained the model, leave its installed torch, transformers and arabert versions unchanged for local testing.

## 2. Temporary public deployment (free)

After testing locally, stop the server with Ctrl+C, then run:

```bat
python app.py --share
```

Open or share the public URL that Gradio prints. The server and saved model remain on your computer. Keep the terminal/computer online; the URL is temporary and publicly accessible. Do not enter private or sensitive information. The application deliberately disables Gradio's flagging feature.

## 3. Permanent deployment (Hugging Face Spaces, if your account supports compute Spaces)

The model checkpoint is NOT included in this package. Copy the entire original `best_model` folder from:

```text
D:\Arabic_News_Project\training_runs\20261218_031920_237919\best_model
```

into `Arabic_News_Deployment`. Do not copy training data, experiment runs or personal credentials.

The deployment folder should have:

```text
Arabic_News_Deployment/
  app.py
  requirements.txt
  README.md
  best_model/
    config.json
    model.safetensors (or all saved weight shards/files)
    training_config.json
    label_map.json
    predict.py
    project4_preprocessing.py
    tokenizer files (all saved tokenizer files)
```

On a Hugging Face account that can create Gradio compute Spaces, create a new Space with Gradio SDK and CPU Basic hardware. Upload the folder contents (all model weights and tokenizer files, not just app.py). In the Space root, app.py and README.md must be next to the best_model directory. Check the Space build/runtime log and open its App tab after the build completes.

Alternatively, after creating the Space, in the same deployment folder use a recent Hugging Face CLI with a write-capable token:

```bat
python -m pip install --upgrade huggingface_hub
hf auth login
hf upload YOUR_USERNAME/arabic-news-classifier . . --repo-type space --ignore-patterns "__pycache__/*" "*.pyc"
```

The token should be entered only into the CLI's secure login prompt, never in source code. Publishing to a public Space also publishes the uploaded weights and source files. Review the account's visibility and plan before publishing; new Gradio compute Spaces currently require a paid account plan even though CPU Basic itself has no hourly cost.

If the cloud environment has a dependency compatibility issue, use the versions from the already-working local environment rather than retraining the model:

```bat
python -m pip show torch transformers arabert gradio
```

Update requirements.txt to match verified local versions, then rebuild the Space.

## 4. Acceptance checks

- Real saved model loads without network download of substitute weights.
- All seven categories can be displayed.
- Empty, non-Arabic, too-short and very-long input produce understandable feedback.
- Public-test output agrees with Notebook 02 predict.py for the same raw text.
- No training or changes to the evaluation results.
