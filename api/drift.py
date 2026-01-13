from fastapi import APIRouter, HTTPException
from typing import Optional, Dict, Any
from pathlib import Path
import csv
import math
from collections import Counter

router = APIRouter()


def read_label_distribution(path: Path, limit: Optional[int] = None) -> Counter:
    if not path.exists():
        raise FileNotFoundError(str(path))
    counts = Counter()
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        reader = csv.reader(f, delimiter="\t")
        for i, row in enumerate(reader):
            if limit is not None and i >= limit:
                break
            if not row:
                continue
            label = row[0].strip().lower()
            counts[label] += 1
    return counts


def compute_psi(baseline: Counter, sample: Counter) -> Dict[str, Any]:
    # union of labels
    labels = sorted(set(list(baseline.keys()) + list(sample.keys())))
    base_total = sum(baseline.values())
    sample_total = sum(sample.values())
    if base_total == 0 or sample_total == 0:
        raise ValueError("Baseline or sample has zero total count")

    eps = 1e-6
    psi = 0.0
    per_label = {}
    for lbl in labels:
        b = baseline.get(lbl, 0) / base_total
        s = sample.get(lbl, 0) / sample_total
        b = max(b, eps)
        s = max(s, eps)
        contrib = (s - b) * math.log(s / b)
        per_label[lbl] = {"baseline_prop": b, "sample_prop": s, "contrib": contrib}
        psi += contrib

    return {"psi": psi, "per_label": per_label}


@router.get("/", summary="Detect drift entre baseline et un échantillon (GET)")
def detect_drift(sample_path: str, baseline_path: Optional[str] = "data/Spam SMS Collection", sample_limit: Optional[int] = 1000):
    """Endpoint GET pour détecter le drift entre la distribution d'étiquettes du jeu de base
    et un échantillon récent. Les fichiers attendus sont au format TSV (label\ttext).
    - `sample_path`: chemin relatif ou absolu vers le fichier d'échantillon.
    - `baseline_path`: chemin vers le fichier baseline (défaut: `data/Spam SMS Collection`).
    - `sample_limit`: nombre maximum de lignes à lire depuis l'échantillon (par défaut 1000).
    """
    base_p = Path(baseline_path)
    samp_p = Path(sample_path)

    # Resolve relative to project cwd
    if not base_p.is_absolute():
        base_p = Path.cwd() / base_p
    if not samp_p.is_absolute():
        samp_p = Path.cwd() / samp_p

    try:
        baseline_counts = read_label_distribution(base_p)
    except FileNotFoundError:
        raise HTTPException(status_code=400, detail=f"Baseline file not found: {base_p}")

    try:
        sample_counts = read_label_distribution(samp_p, limit=sample_limit)
    except FileNotFoundError:
        raise HTTPException(status_code=400, detail=f"Sample file not found: {samp_p}")

    if sum(sample_counts.values()) == 0:
        raise HTTPException(status_code=400, detail="Sample file contains no rows or could not be parsed")

    try:
        res = compute_psi(baseline_counts, sample_counts)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    psi = res["psi"]
    # Simple thresholds
    if psi < 0.1:
        severity = "no_drift"
    elif psi < 0.25:
        severity = "moderate_drift"
    else:
        severity = "significant_drift"

    return {
        "psi": psi,
        "severity": severity,
        "baseline_counts": dict(baseline_counts),
        "sample_counts": dict(sample_counts),
        "per_label": res["per_label"]
    }
