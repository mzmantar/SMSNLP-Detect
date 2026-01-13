from src.agents.multilingual_model import MultilingualModel

class ClassifierAgent:
 
    def __init__(self, model: MultilingualModel):
        self.model = model

    def classify(self, text: str) -> dict:
        try:
            classification = self.model.predict(text)
        except Exception:
            classification = {"label": "UNKNOWN", "confidence": 0.0}
        if self._is_phishing(text):
            classification["label"] = "SPAM"
            classification["confidence"] = max(classification.get("confidence", 0.0), 0.95)
            classification["reason_source"] = "phishing_heuristic"
        else:
            classification["reason_source"] = "model"

        return classification

    @staticmethod
    def _is_phishing(text: str) -> bool:
        """
        Détecte heuristiquement les SMS de type phishing.
        """
        t = text.lower()
        phishing_tokens = [
            'compte', 'bloqu', 'bloqué', 'banque', 'banqu', 'envoy', 'infos', 'identifi',
            'mot de passe', 'iban', 'urgent', 'suspendu', 'sécurité', 'verif', 'vérif', 'paiement'
        ]
        hits = sum(1 for tok in phishing_tokens if tok in t)
        return hits >= 2
