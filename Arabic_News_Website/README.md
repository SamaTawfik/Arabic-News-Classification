# Arabic News Classifier — Project 4

A custom Arabic RTL website built with HTML, CSS, JavaScript, Flask and the existing fine-tuned AraBERT model. No model retraining or repeated preprocessing of prepared CSVs.

## Local setup (Windows)

Extract Arabic_News_Website inside D:\Arabic_News_Project.

```
Arabic_News_Project/
    data_out/
    training_runs/
        20261218_031920_237919/
            best_model/
    Arabic_News_Website/
        app.py
        requirements.txt
        templates/index.html
        static/style.css
        static/app.js
```

Open Anaconda Prompt (cmd.exe with conda available), then run:

```bat
conda activate scnn_env
cd /d D:\Arabic_News_Project\Arabic_News_Website
python -m pip install -r requirements.txt
python app.py
```

Wait until the original checkpoint is loaded, then open http://127.0.0.1:8080 in your browser. The site uses the saved predict.py from best_model (including its preprocessing, model, tokenizer, and label map). It does not include weights; everything is loaded from your existing training run. If you move the website folder, copy the complete best_model folder beside app.py.

Use the seven topic buttons to fill original synthetic demo headlines. Click Classify to run actual inference. The category and confidence are displayed dynamically; no prediction is simulated in the delivered app.

## Temporary online demo

Keep the local site running. In a second terminal, install Cloudflare's official cloudflared client if not already installed. See https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/ for the Windows download/install option, reopen the second terminal after installation, and run:

```bat
cloudflared tunnel --url http://127.0.0.1:8080
```

Cloudflare prints a temporary public trycloudflare.com URL. Open it from another device to test the real model. Anyone with the temporary link can access the website; use public sample text only. The site and the tunnel must remain running, and the URL changes when you start a new tunnel. This is a demo tunnel, not permanent hosting. Shut down both processes after the demonstration. No public tunnel is opened by this package automatically.

For permanent hosting later, deploy both the Flask app and its complete best_model folder to Python-capable hosting with sufficient RAM, using requirements-deploy.txt (verify exact model dependency versions with the working training environment). A static host by itself cannot run the model. Do not upload the dataset or private credentials.

## Request flow

Browser -> POST /api/predict (raw Arabic text) -> validate input -> original predict.py -> preprocess_text once -> saved tokenizer -> saved AraBERT -> category and softmax score -> browser.

## Checks

- Each of the 7 category example buttons fills the text box, then the classifier uses the saved model.
- Empty, non-Arabic, too-short and oversized input return readable errors.
- Mixed-topic or low-confidence input remains a model prediction, with a low-confidence note below 50% (a UI heuristic, not a calibrated threshold).
- Long texts are limited to 20,000 characters; the existing model truncates at its saved maximum token length.
- No user text is stored by the application, and debug mode is not enabled.

Known held-out results: SANAD accuracy 96.73% (711/735), Macro F1 96.74%; external headlines accuracy 97.14% (34/35), Macro F1 97.11%. The external sample is small. These results are not a promise of future accuracy.
