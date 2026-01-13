from fastapi import FastAPI
from pydantic import BaseModel
from typing import Optional, List, Dict
from dotenv import load_dotenv
from predict import predict_text, init_models
import mlflow
from pathlib import Path
import uuid
import json
from api.drift import router as drift_router
from api.models_api import router as models_router
from fastapi.middleware.cors import CORSMiddleware

load_dotenv()

# ============================================================
# FastAPI app
# ============================================================

app = FastAPI(
    title="SMS NLP Prediction API",
    version="2.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register drift router
app.include_router(drift_router, prefix="/drift", tags=["drift"])
# Register models router
app.include_router(models_router, prefix="/models", tags=["models"])

# ============================================================
# Request / Response schemas
# ============================================================

class PredictRequest(BaseModel):
    text: str
    log: Optional[bool] = False
    log_all: Optional[bool] = False


class PredictResponse(BaseModel):
    id: str
    text: str
    language: str
    language_conf: float
    spellcheck: Dict
    similar_matches: List[Dict]
    raw_classification: Dict
    final_label: str
    final_confidence: float
    reason_source: Optional[str] = "unknown"


# ============================================================
# Startup
# ============================================================

@app.on_event("startup")
def startup_event():
    init_models()
    mlflow_db = Path.cwd() / "mlflow.db"
    artifacts_dir = Path.cwd() / "mlruns"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{mlflow_db.as_posix()}")
    exp_name = "sms_nlp_api"
    client = mlflow.tracking.MlflowClient(tracking_uri=mlflow.get_tracking_uri())
    existing = client.get_experiment_by_name(exp_name)
    if existing is None:
        client.create_experiment(exp_name, artifact_location=artifacts_dir.as_uri())
    mlflow.set_experiment(exp_name)
    return


# ============================================================
# Health check
# ============================================================

@app.get("/health")
def health():
    return {"status": "ok"}


# ============================================================
# Prediction endpoint
# ============================================================

@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    # ID unique pour cette requête
    run_id = str(uuid.uuid4())

    # Appel de la prédiction
    result = predict_text(
        req.text,
        log=req.log,
        log_all=req.log_all
    )

    # Enregistrement complet dans MLflow
    with mlflow.start_run(run_name=f"predict_{run_id}", nested=True):
        mlflow.log_param("request_id", run_id)
        mlflow.log_param("input_text", req.text)
        mlflow.log_param("log_flag", req.log)
        mlflow.log_param("log_all_flag", req.log_all)

        # Log de la classification
        mlflow.log_param("raw_label", result["raw_classification"].get("label", "unknown"))
        mlflow.log_metric("raw_confidence", result["raw_classification"].get("confidence", 0.0))

        # Log du résultat final
        mlflow.log_param("final_label", result["final_label"])
        mlflow.log_metric("final_confidence", result["final_confidence"])

        # Log de la langue détectée
        mlflow.log_param("language", result.get("language", "unknown"))
        mlflow.log_metric("language_conf", result.get("language_conf", 0.0))

        # Log spellcheck
        mlflow.log_text(json.dumps(result.get("spellcheck", {})), artifact_file=f"{run_id}_spellcheck.json")

        # Log similar matches
        mlflow.log_text(json.dumps(result.get("similar_matches", [])), artifact_file=f"{run_id}_similar.json")

    # Ajout de l’ID unique à la réponse
    result["id"] = run_id

    return result
