from fastapi import APIRouter, HTTPException
from pathlib import Path
import json

router = APIRouter()

BASE = Path.cwd() / "models" / "xlm_roberta"


@router.get("/xlm_roberta", tags=["models"])
def list_models():
    if not BASE.exists():
        return {"models": []}
    models = [p.name for p in BASE.iterdir() if p.is_dir()]
    return {"models": models}


@router.get("/xlm_roberta/{model_name}/files", tags=["models"])
def list_files(model_name: str):
    model_dir = BASE / model_name
    if not model_dir.exists():
        raise HTTPException(status_code=404, detail="Model not found")
    files = [str(p.relative_to(model_dir)) for p in model_dir.rglob("*") if p.is_file()]
    return {"model": model_name, "files": files}


@router.get("/xlm_roberta/{model_name}/config", tags=["models"])
def get_config(model_name: str):
    cfg = BASE / model_name / "config.json"
    if not cfg.exists():
        raise HTTPException(status_code=404, detail="config.json not found")
    return json.loads(cfg.read_text(encoding='utf-8'))
