## Détection de SMS SPAM / Phishing (Multilingue)

Solution end-to-end pour détecter le SPAM / phishing dans les SMS : fine-tuning XLM-RoBERTa, enrichi par des agents (raisonnement, similarité, correction orthographique), exposé via FastAPI et instrumenté avec MLflow/ZenML.  
Public cible : équipes data/ML souhaitant entraîner, déployer et monitorer un modèle multilingue.

---

### Vue d’ensemble
- **Modèle** : XLM-RoBERTa fine-tuné binaire (HAM / SPAM), heuristique phishing intégrée.
- **Agents** : classification, similarité (embeddings), correction orthographique, raisonnement (seuil de confiance).
- **API** : FastAPI (`/predict`, `/health`, `/drift`, `/models/...`) avec journalisation MLflow.
- **MLOps** : ZenML (pipeline), Optuna (HPO), MLflow (tracking, artefacts).
- **Drift** : PSI sur la distribution des labels entre baseline et échantillon.

---

### Arborescence clé
- `data/Spam SMS Collection` : corpus TSV (`label<TAB>message`).
- `models/`
  - `xlm_roberta/` : modèle fine-tuné (ex. `best_model/`).
  - `fasttext_lang_detect/lid.176.ftz` : détection de langue.
  - `nltk_data/` : stopwords/wordnet locaux.
- `src/`
  - `utils/train_xlm_roberta.py` : pipeline d’entraînement ZenML + Optuna + MLflow.
  - `data/dataset_loader.py` : chargement, nettoyage, split.
  - `agents/*.py` : classification, similarité, orthographe, raisonnement, modèle XLM-R.
- `api/` : FastAPI (`main.py`, `drift.py`, `models_api.py`).
- `predict.py` : prédiction programmatique (`predict_text`).
- `Dockerfile`, `Dockerfile.mlflow`, `docker-compose.yml` : conteneurisation / orchestration.
- `mlflow.db`, `mlruns/` : méta et artefacts MLflow.

---

### Prérequis
- Python 3.10+ (recommandé).
- PyTorch CPU ou CUDA (installer via `pytorch.org` si GPU).
- Accès réseau pour récupérer les poids HuggingFace si absents en local.

---

### Installation rapide
```bash
python -m venv .venv
source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```
Pour CUDA, suivez les commandes annotées dans `requirements.txt` (section PyTorch/CUDA).

---

### Données
Format attendu (TSV) : `label<TAB>message` avec `ham` / `spam`.  
Prétraitement (`DatasetLoader`) : nettoyage, minuscules, stopwords anglais (NLTK local), lemmatisation, split stratifié train/test.

---

### Entraînement (ZenML + Optuna + MLflow)
Pipeline : `src/utils/train_xlm_roberta.py`
- Modèle de base : `xlm-roberta-base`
- HPO : LR, batch size, epochs, weight decay (Optuna)
- Poids de classe pour déséquilibre
- Early stopping
- Logging MLflow (metrics, params, artefacts)
- Export du meilleur modèle : `models/xlm_roberta/best_model`

Exécution par défaut :
```bash
python -m src.utils.train_xlm_roberta
```
(2 essais Optuna, données `data/Spam SMS Collection`, sortie `models/xlm_roberta/best_model`)

---

### API FastAPI
Lancement local :
```bash
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```
Docs interactives : `http://localhost:8000/docs` (Swagger) ou `/redoc`.

Endpoints principaux :
- `GET /health` : statut.
- `POST /predict` : classification SPAM/HAM + infos langue, orthographe, similarité, raison finale.
- `GET /drift` : PSI entre baseline et échantillon TSV (labels en première colonne).
- `GET /models/...` : inspection des modèles XLM-R présents sur disque.

Exemple `/predict` :
```bash
curl -X POST "http://localhost:8000/predict" ^
  -H "Content-Type: application/json" ^
  -d "{\"text\":\"Votre compte bancaire est bloqué, cliquez ici pour vérifier.\"}"
```

---

### Utilisation programmatique
```python
from predict import predict_text
res = predict_text("Vous avez gagné un iPhone gratuit, cliquez ici !", log=True)
print(res["final_label"], res["final_confidence"])
```

---

### Détection de dérive (PSI)
`/drift?sample_path=...&baseline_path=...&sample_limit=1000`
- Baseline par défaut : `data/Spam SMS Collection`
- Seuils : `<0.1` (no_drift), `<0.25` (moderate_drift), sinon significant_drift.

---

### Variables d’environnement
- `FASTTEXT_MODEL` : chemin vers `lid.176.ftz` (détection de langue).
- `XLM_MODEL_DIR` ou `XLM_MODEL` : chemin du modèle XLM-R (ex. `models/xlm_roberta/best_model`).

---

### Docker / Déploiement
Build et run API (exemple) :
```bash
docker build -t sms-spam-api -f Dockerfile .
docker run -p 8000:8000 sms-spam-api
```
Adapter `docker-compose.yml` si besoin (API + MLflow + éventuel front).

---

### Pistes d’amélioration
- Front-end dédié (soumission SMS, explications).
- Cache d’embeddings pour accélérer la similarité.
- Support multilingue plus riche (stopwords/lemmatisation par langue).
- Tests unitaires & intégration (API, agents, pipeline).

---

### Résumé exécutif
- **But** : filtrage SPAM/phishing SMS multilingue.
- **Cœur** : XLM-RoBERTa fine-tuné + heuristique phishing.
- **Agents** : classification, similarité, orthographe, raisonnement.
- **Ops** : FastAPI + MLflow + ZenML + Optuna + Docker.
- **Monitoring** : drift via PSI et journaux MLflow.

