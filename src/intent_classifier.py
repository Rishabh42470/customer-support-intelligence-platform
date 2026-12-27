from pathlib import Path
import json, joblib
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]

class IntentClassifier:
    def __init__(self):
        config = json.loads((ROOT / "config/model_config.json").read_text())
        self.labels = json.loads((ROOT / "config/intent_labels.json").read_text())
        self.model = joblib.load(ROOT / "models/knn_intent_classifier.pkl")
        self.encoder = SentenceTransformer(config["embedding_model"])
        if len(self.labels) != len(self.model.classes_):
            raise ValueError("Intent label count does not match the saved classifier.")

    def predict(self, message: str):
        if not isinstance(message, str) or not message.strip():
            raise ValueError("Please enter a valid customer message.")
        vector = self.encoder.encode([message], convert_to_numpy=True, normalize_embeddings=True)
        scores = self.model.predict_proba(vector)[0]
        top = scores.argsort()[::-1][:3]
        best_id = int(self.model.classes_[top[0]])
        top_score = float(scores[top[0]])
        second_score = float(scores[top[1]]) if len(top) > 1 else 0.0
        margin = top_score - second_score
        # Prototype thresholds selected from the notebook's validation experiment.
        status = "AUTO_ROUTE" if top_score >= 0.60 and margin >= 0.20 else "HUMAN_REVIEW"
        return {
            "customer_message": message,
            "predicted_intent": self.labels[best_id],
            "top_3_predictions": [{"intent": self.labels[int(self.model.classes_[i])], "voting_score": round(float(scores[i]), 4)} for i in top],
            "top_score": round(top_score, 4),
            "top_two_margin": round(margin, 4),
            "routing_status": status,
        }
