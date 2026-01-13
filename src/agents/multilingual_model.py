import os
from transformers import AutoTokenizer, AutoModelForSequenceClassification, logging as hf_logging
import torch
import traceback

hf_logging.set_verbosity_error()

class MultilingualModel:
    def __init__(self, model_dir="models/xlm_roberta/", num_labels=2):
        try:
            if os.path.isdir(model_dir):
                self.tokenizer = AutoTokenizer.from_pretrained(model_dir, fix_mistral_regex=True, local_files_only=True)
            else:
                self.tokenizer = AutoTokenizer.from_pretrained(model_dir, fix_mistral_regex=True)
        except Exception:
            print(f"[MultilingualModel] Warning: tokenizer load failed from '{model_dir}', fallback to default.")
            # fallback: try without forcing local_files_only
            self.tokenizer = AutoTokenizer.from_pretrained(model_dir)

        try:
            if os.path.isdir(model_dir):
                self.model = AutoModelForSequenceClassification.from_pretrained(
                    model_dir, num_labels=num_labels, ignore_mismatched_sizes=True, local_files_only=True
                )
            else:
                self.model = AutoModelForSequenceClassification.from_pretrained(
                    model_dir, num_labels=num_labels, ignore_mismatched_sizes=True
                )
        except Exception:
            print(f"[MultilingualModel] Warning: classifier head mismatch, loading best-effort weights.")
            traceback.print_exc()
            self.model = AutoModelForSequenceClassification.from_pretrained(model_dir)

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.model.eval()

        config = getattr(self.model, "config", None)
        if config and getattr(config, "id2label", None):
            self.id2label = {int(k): v.lower() for k, v in config.id2label.items()}
        else:
            self.id2label = {0: "ham", 1: "spam"}

    def predict(self, text):
        try:
            inputs = self.tokenizer(text, return_tensors="pt", truncation=True, padding=True).to(self.device)
            with torch.no_grad():
                outputs = self.model(**inputs)
            probs = torch.softmax(outputs.logits, dim=1)
            label_idx = torch.argmax(probs, dim=1).item()
            confidence = probs[0][label_idx].item()
            label_raw = self.id2label.get(label_idx, "ham")
            label_name = "SPAM" if "spam" in label_raw else "HAM"
            return {"label": label_name, "confidence": confidence}
        except Exception as e:
            print(f"[MultilingualModel] Prediction failed: {e}")
            traceback.print_exc()
            return {"label": "UNKNOWN", "confidence": 0.0}

    def predict_batch(self, texts):
        try:
            inputs = self.tokenizer(texts, return_tensors="pt", truncation=True, padding=True).to(self.device)
            with torch.no_grad():
                outputs = self.model(**inputs)
            probs = torch.softmax(outputs.logits, dim=1)
            results = []
            for i in range(len(texts)):
                label_idx = torch.argmax(probs[i]).item()
                confidence = probs[i][label_idx].item()
                label_raw = self.id2label.get(label_idx, "ham")
                label_name = "SPAM" if "spam" in label_raw else "HAM"
                results.append({"label": label_name, "confidence": confidence})
            return results
        except Exception as e:
            print(f"[MultilingualModel] Batch prediction failed: {e}")
            traceback.print_exc()
            return [{"label": "UNKNOWN", "confidence": 0.0} for _ in texts]
