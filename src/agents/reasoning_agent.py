class ReasoningAgent:
    def __init__(self, threshold=0.5):
        self.threshold = threshold

    def evaluate(self, classification, similarity=None, language=None, spell_issues=None):
        result = {"label": "UNCERTAIN", "confidence": 0.0, "reason_source": "none"}
        try:
            conf = float(classification.get("confidence", 0.0))
        except Exception:
            conf = 0.0

        if conf >= self.threshold:
            result.update(classification)
            result["reason_source"] = "model"
            return result

        if similarity:
            sim_label = similarity.get("label")
            sim_conf = float(similarity.get("confidence", 0.0))
            if sim_label == "SPAM" and sim_conf >= 0.9:
                result.update(similarity)
                result["reason_source"] = "similarity"
                return result

        result["label"] = classification.get("label", "UNCERTAIN")
        result["confidence"] = conf
        result["reason_source"] = "low_confidence_model"
        return result
