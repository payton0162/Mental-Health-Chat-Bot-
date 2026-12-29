from transformers import pipeline


MODEL_NAME = (
    "cardiffnlp/twitter-roberta-base-sentiment-latest"
)


class SentimentAnalyzer:

    def __init__(self):
        print("Loading sentiment analysis model...")

        self.classifier = pipeline(
            task="sentiment-analysis",
            model=MODEL_NAME,
            device=-1
        )

        print("Sentiment analysis model ready.")

    def analyze(self, text):
        text = text.strip()

        if not text:
            return {
                "sentiment": "unknown",
                "score": None,
                "predictions": []
            }

        results = self.classifier(
            text,
            top_k=None,
            truncation=True
        )

        # Handle different pipeline output formats
        if results and isinstance(results[0], list):
            results = results[0]

        predictions = [
            {
                "sentiment": item["label"].lower(),
                "score": float(item["score"])
            }
            for item in results
        ]

        predictions.sort(
            key=lambda item: item["score"],
            reverse=True
        )

        best = predictions[0]

        return {
            "sentiment": best["sentiment"],
            "score": best["score"],
            "predictions": predictions
        }


if __name__ == "__main__":
    analyzer = SentimentAnalyzer()

    while True:
        message = input(
            "\nEnter a message (or 'exit'): "
        ).strip()

        if message.lower() == "exit":
            break

        if not message:
            continue

        result = analyzer.analyze(message)

        print("\nDetected sentiment:", result["sentiment"])
        print(f"Model score: {result['score']:.4f}")

        print("\nSentiment predictions:")

        for prediction in result["predictions"]:
            print(
                f"{prediction['sentiment']}: "
                f"{prediction['score']:.4f}"
            )