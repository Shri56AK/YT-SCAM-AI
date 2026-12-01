from pathlib import Path
import joblib
from src.config import MODEL_PATH
from src.policy import triage_comment

class SpamPredictor:
    def __init__(self, model_path=MODEL_PATH):
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}. Run `python -m src.train` first.")
        self.pipeline = joblib.load(model_path)

    @staticmethod
    def _text(content, author="", video_name=""):
        return f"{content or ''} {author or ''} {video_name or ''}".strip()

    def predict(self, content, author="", video_name=""):
        comment_text = str(content or "").strip()
        text = self._text(content, author, video_name)
        if not comment_text:
            raise ValueError("Comment text cannot be empty.")
        prediction = int(self.pipeline.predict([text])[0])
        probabilities = self.pipeline.predict_proba([text])[0]
        spam_probability = float(probabilities[list(self.pipeline.classes_).index(1)])
        ml_label = "spam" if prediction == 1 else "not_spam"
        triage = triage_comment(comment_text, ml_label)
        label = triage["label"]
        messages = {
            "spam": "The machine-learning classifier detected spam-like patterns.",
            "not_spam": "The machine-learning classifier did not classify this comment as spam.",
            "manual_review": "This comment needs human review; the system is not declaring it fraudulent.",
        }
        return {
            **triage,
            "prediction": prediction,
            "spam_probability": round(spam_probability, 4),
            "message": messages[label],
            "disclaimer": "A not-spam result does not prove that a comment, account, or link is safe. Scam indicators and creator promotion are routed to human review, not confirmed as scams.",
        }

    def explain(self, content, author="", video_name="", top_n=8):
        """Return influential terms when the selected calibrated model is linear."""
        text = self._text(content, author, video_name)
        calibrated_models = getattr(self.pipeline, "calibrated_classifiers_", [])
        if not calibrated_models:
            return {"available": False, "reason": "Explanation is unavailable for this model."}
        estimator = getattr(calibrated_models[0], "estimator",
                            getattr(calibrated_models[0], "base_estimator", None))
        if estimator is None or "tfidf" not in estimator.named_steps:
            return {"available": False, "reason": "Explanation is unavailable for this model."}
        classifier = estimator.named_steps["classifier"]
        if not hasattr(classifier, "coef_"):
            return {"available": False, "reason": "Selected classifier does not expose linear term weights."}
        vectorizer = estimator.named_steps["tfidf"]
        matrix = vectorizer.transform([text])
        weights = classifier.coef_.ravel()
        indices = matrix.nonzero()[1]
        scored = [(vectorizer.get_feature_names_out()[i], float(matrix[0, i] * weights[i]))
                  for i in indices]
        scored.sort(key=lambda item: abs(item[1]), reverse=True)
        return {
            "available": True,
            "terms": [{"term": term, "spam_direction_score": round(score, 4)}
                      for term, score in scored[:top_n]]
        }
