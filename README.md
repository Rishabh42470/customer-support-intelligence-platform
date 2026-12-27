# AI-Powered Customer Support Intelligence Platform

A Streamlit portfolio prototype built around the user's existing Banking77 KNN classifier and BERT Tiny baseline artifact.

## 1. Requirements
- macOS with Python 3.11 recommended.
- VS Code and its Python extension.
- Internet for the first run: Sentence Transformers and CardiffNLP RoBERTa weights are downloaded from Hugging Face on demand.
- Several GB of free disk space is recommended for Python/ML dependencies and model caches.

## 2. Open in VS Code
Unzip this folder, then in VS Code choose **File → Open Folder** and select `customer_support_ai_vscode`.

Open the VS Code terminal and run:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If `python3.11` is not installed, install Python 3.11 first (for example from python.org), then repeat the commands.

## 3. Run

```bash
streamlit run app.py
```

Streamlit will print a local URL, normally http://localhost:8501.

## 4. Included model files
- `models/knn_intent_classifier.pkl`: saved distance-weighted KNN model (77 classes, 384 features).
- `models/customer_support_bert.keras`: saved BERT Tiny baseline artifact; included for reference/evaluation and not loaded during normal startup.
- `config/model_config.json` and `config/intent_labels.json`: classifier configuration and ordered labels.

The scikit-learn version is pinned to 1.6.1 to match the version that serialized the supplied KNN artifact.

## 5. Important implementation notes
- Intent: `all-MiniLM-L6-v2` embeddings + KNN, k=5, cosine distance, distance weights.
- KNN vote shares are not calibrated probabilities.
- Sentiment: `cardiffnlp/twitter-roberta-base-sentiment-latest`; pretrained on social-media text, not banking-specific. Its score is not calibrated.
- Priority/escalation: rule-based prototype, not a trained ML model.
- RAG: five fictional FAQs; MiniLM embeddings + FAISS inner-product search over normalized vectors. Index is recreated on startup of the RAG module. Answer is extractive FAQ text, not an LLM-generated answer. Similarity threshold 0.48 is provisional.
- Conversation analytics: keyword/regex extraction, not robust abstractive summarization.
- Evaluation page displays recorded notebook metrics and distinguishes validation from test metrics.

## 6. Troubleshooting
- If `python3.11` is not found, install Python 3.11 and retry.
- If `pip install` fails on `faiss-cpu` or TensorFlow, share the complete terminal error and Mac chip type (Apple Silicon or Intel); do not randomly change package versions.
- If Streamlit cannot import a package, confirm `(.venv)` is visible in the terminal and run `pip install -r requirements.txt` again.
- The first model download can take time. Keep the internet connection active.

## 7. Safety
Educational demonstration only. Do not enter real customer credentials, account numbers, OTPs, card data, or other sensitive financial information. The FAQ content is fictional and is not official bank policy.

### Keras / Transformers compatibility

This project sets `TF_USE_LEGACY_KERAS=1` before importing ML libraries and installs `tf-keras` because some Transformers versions are not yet compatible with standalone Keras 3 when TensorFlow is present. If you already created the virtual environment, activate it and run:

```bash
pip install "tf-keras>=2.16,<2.20"
export TF_USE_LEGACY_KERAS=1
streamlit run app.py
```

Restart Streamlit after installing the package.
