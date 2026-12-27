
from transformers import pipeline
import torch

MODEL_NAME = "cardiffnlp/twitter-roberta-base-sentiment-latest"


class SentimentAnalyzer:
    def __init__(self):
        self.pipe = pipeline(
            "text-classification",
            model=MODEL_NAME,
            tokenizer=MODEL_NAME,
            device=0 if torch.cuda.is_available() else -1
        )

    def analyze(self, message: str):
        if not isinstance(message, str) or not message.strip():
            raise ValueError("Please enter a valid customer message.")

        # Get predictions
        result = self.pipe(message, top_k=None)

        # Handle both flat and nested pipeline outputs
        if result and isinstance(result[0], list):
            result = result[0]

        # Find the highest-scoring sentiment
        best = max(result, key=lambda x: x["score"])

        return {
            "customer_message": message,
            "sentiment": best["label"].upper(),
            "sentiment_score": round(float(best["score"]), 4),
            "all_scores": {
                item["label"].upper(): round(float(item["score"]), 4)
                for item in result
            }
        }
