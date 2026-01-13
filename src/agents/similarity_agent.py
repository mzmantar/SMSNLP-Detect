import os
import traceback
from typing import List, Dict, Optional

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel
from src.data.dataset_loader import DatasetLoader


class SimilarityAgent:
    """
    Agent de similarité pour rechercher les SMS proches dans un corpus.
    """
    def __init__(self, model_dir: str = "models/xlm_roberta/",
                 dataset_path: str = "data/Spam SMS Collection",
                 device: Optional[str] = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.texts: List[str] = []
        self.labels: List[int] = []
        self.embeddings: Optional[torch.Tensor] = None

        env_model = os.getenv('XLM_MODEL_DIR') or os.getenv('XLM_MODEL')
        if env_model:
            model_dir = env_model

        def _resolve_path(p: str) -> str:
            p = os.path.expanduser(p)
            if os.path.isabs(p):
                return p
            repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
            return os.path.abspath(os.path.join(repo_root, p))

        def _select_model_dir(path: str) -> str:
            try:
                if os.path.isdir(path):
                    best = os.path.join(path, 'best_model')
                    if os.path.isdir(best):
                        return best
                    for fname in ('config.json', 'tokenizer.json', 'pytorch_model.bin', 'model.safetensors'):
                        if os.path.exists(os.path.join(path, fname)):
                            return path
                    children = [c for c in os.listdir(path) if os.path.isdir(os.path.join(path, c))]
                    if len(children) == 1:
                        return _select_model_dir(os.path.join(path, children[0]))
            except Exception:
                pass
            return path

        try:
            model_dir = _resolve_path(model_dir)
            model_dir = _select_model_dir(model_dir)
            self.tokenizer = AutoTokenizer.from_pretrained(model_dir, fix_mistral_regex=True)
            self.model = AutoModel.from_pretrained(model_dir)
            self.model.to(self.device)
            self.model.eval()
        except Exception as e:
            print(f"[SimilarityAgent] Failed to load model: {e}")
            traceback.print_exc()
            self.tokenizer = None
            self.model = None

        try:
            if not os.path.isabs(dataset_path):
                repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
                dataset_path = os.path.abspath(os.path.join(repo_root, dataset_path))
            file_path = dataset_path
            if os.path.isdir(dataset_path):
                file_path = os.path.join(dataset_path, "SMSSpamCollection")
            loader = DatasetLoader(file_path)
            df = loader.load_csv()
            corpus = loader.build_corpus()
            self.texts = list(corpus)
            self.labels = list(df['label']) if 'label' in df.columns else []
            if self.texts and self.tokenizer and self.model:
                self.embeddings = self._compute_embeddings(self.texts)
            else:
                print("[SimilarityAgent] Dataset empty or model/tokenizer missing; embeddings not computed.")
        except Exception as e:
            print(f"[SimilarityAgent] Failed to load dataset: {e}")
            traceback.print_exc()
            self.texts = []
            self.labels = []
            self.embeddings = None

    def _compute_embeddings(self, texts: List[str], batch_size: int = 32) -> torch.Tensor:
        all_emb = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            inputs = self.tokenizer(batch, return_tensors='pt', padding=True, truncation=True).to(self.device)
            with torch.no_grad():
                out = self.model(**inputs)
            last = out.last_hidden_state
            mask = inputs['attention_mask'].unsqueeze(-1)
            summed = (last * mask).sum(dim=1)
            counts = mask.sum(dim=1).clamp(min=1)
            emb = (summed / counts).cpu()
            all_emb.append(emb)
        return torch.cat(all_emb, dim=0)

    def embed_text(self, text: str) -> torch.Tensor:
        inputs = self.tokenizer(text, return_tensors='pt', padding=True, truncation=True).to(self.device)
        with torch.no_grad():
            out = self.model(**inputs)
        last = out.last_hidden_state
        mask = inputs['attention_mask'].unsqueeze(-1)
        summed = (last * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1)
        return (summed / counts).cpu().squeeze(0)

    def find_similar(self, text: str, top_k: int = 3) -> List[Dict]:
        if self.embeddings is None or not self.texts:
            return []
        q = self.embed_text(text)
        sims = F.cosine_similarity(self.embeddings, q.unsqueeze(0), dim=1)
        vals, idx = sims.topk(min(top_k, sims.size(0)))
        results = []
        for v, i in zip(vals.tolist(), idx.tolist()):
            results.append({
                'text': self.texts[i],
                'label': int(self.labels[i]) if self.labels else None,
                'similarity': float(v)
            })
        return results

    def decide_from_similarity(self, text: str, threshold: float = 0.75) -> Optional[Dict]:
        sims = self.find_similar(text, top_k=5)
        if not sims:
            return None
        top = sims[0]
        if top['similarity'] >= threshold and top['label'] is not None:
            return {
                'label': 'HAM' if top['label'] == 0 else 'SPAM',
                'confidence': top['similarity'],
                'source': 'similarity'
            }
        return None
