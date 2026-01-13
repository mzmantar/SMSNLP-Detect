import os
import hashlib
import traceback
from threading import Lock
from dotenv import load_dotenv

try:
    import fasttext
except Exception:
    fasttext = None

from src.agents.multilingual_model import MultilingualModel
from src.agents.classifier_agent import ClassifierAgent
from src.agents.reasoning_agent import ReasoningAgent
from src.agents.spellchecker_agent import SpellCheckerAgent
from src.agents.similarity_agent import SimilarityAgent

load_dotenv()

# ============================================================
# Utils
# ============================================================

def _resolve_path(p: str | None) -> str | None:
    if not p:
        return None
    p = os.path.expanduser(p)
    if os.path.isabs(p):
        return p
    base = os.path.dirname(os.path.abspath(__file__))
    return os.path.abspath(os.path.join(base, p))


def _select_model_dir(path: str) -> str:
    try:
        if os.path.isdir(path):
            best = os.path.join(path, "best_model")
            if os.path.isdir(best):
                return best
            for fname in ("config.json", "tokenizer.json", "pytorch_model.bin", "model.safetensors"):
                if os.path.exists(os.path.join(path, fname)):
                    return path
            children = [c for c in os.listdir(path) if os.path.isdir(os.path.join(path, c))]
            if len(children) == 1:
                return _select_model_dir(os.path.join(path, children[0]))
    except Exception:
        pass
    return path


def _hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]


# ============================================================
# Environment variables
# ============================================================

FASTTEXT_MODEL = _resolve_path(os.getenv("FASTTEXT_MODEL"))
XLM_MODEL_DIR = _resolve_path(os.getenv("XLM_MODEL_DIR") or os.getenv("XLM_MODEL"))
if XLM_MODEL_DIR:
    XLM_MODEL_DIR = _select_model_dir(XLM_MODEL_DIR)


# ============================================================
# Globals
# ============================================================

lang_detector = None
ml_model = None
classifier_agent = None
reasoner_agent = None
similarity_agent = None
SPELL_AGENTS: dict[str, SpellCheckerAgent] = {}
MODELS_INITIALIZED = False
_init_lock = Lock()


# ============================================================
# Initialization
# ============================================================

def init_models():
    global lang_detector, ml_model, classifier_agent, reasoner_agent, similarity_agent, MODELS_INITIALIZED

    if MODELS_INITIALIZED:
        return

    with _init_lock:
        if MODELS_INITIALIZED:
            return

        # --- Language detector ---
        try:
            if FASTTEXT_MODEL:
                lang_detector = fasttext.load_model(FASTTEXT_MODEL)
        except Exception as e:
            print(f"[init_models] fastText load failed: {e}")
            traceback.print_exc()
            lang_detector = None

        # --- Multilingual classifier ---
        try:
            if XLM_MODEL_DIR:
                ml_model = MultilingualModel(XLM_MODEL_DIR)
        except Exception as e:
            print(f"[init_models] Multilingual model load failed: {e}")
            traceback.print_exc()
            ml_model = None

        # --- Classifier agent (avec phishing intégré) ---
        try:
            classifier_agent = ClassifierAgent(ml_model) if ml_model else None
        except Exception:
            classifier_agent = None

        # --- Reasoning agent ---
        try:
            reasoner_agent = ReasoningAgent(threshold=0.5)
        except Exception:
            reasoner_agent = None

        # --- Similarity agent ---
        try:
            similarity_agent = SimilarityAgent()
        except Exception:
            similarity_agent = None

        MODELS_INITIALIZED = True


# ============================================================
# Spell checker cache
# ============================================================

def get_spell_agent(lang: str) -> SpellCheckerAgent:
    if lang not in SPELL_AGENTS:
        SPELL_AGENTS[lang] = SpellCheckerAgent(language=lang)
    return SPELL_AGENTS[lang]


# ============================================================
# Main prediction
# ============================================================

def predict_text(sms: str, log: bool = False, log_all: bool = False) -> dict:
    init_models()
    text_id = _hash_text(sms)

    # --- Language detection ---
    lang = "unknown"
    lang_conf = 0.0
    if lang_detector:
        try:
            labels, scores = lang_detector.predict(sms)
            lang = labels[0].replace("__label__", "")
            lang_conf = float(scores[0])
            if lang_conf < 0.7:
                lang = "unknown"
        except Exception:
            lang = "unknown"
            lang_conf = 0.0

    # --- Spell checking ---
    try:
        spell_lang = lang if lang != "unknown" else "en"
        spell_agent = get_spell_agent(spell_lang)
        spell_result = spell_agent.detect(sms)
    except Exception:
        spell_result = {}

    # --- Similarity ---
    sim_matches = []
    sim_decision = None
    if similarity_agent:
        try:
            sim_matches = similarity_agent.find_similar(sms, top_k=3)
            sim_decision = similarity_agent.decide_from_similarity(sms, threshold=0.85)
        except Exception:
            pass

    # --- Classification (ClassifierAgent inclut phishing) ---
    if classifier_agent:
        classification = classifier_agent.classify(sms)
    else:
        classification = {"label": "UNKNOWN", "confidence": 0.0, "reason_source": "none"}

    # --- Priority similarity override ---
    if sim_decision:
        if sim_decision.get("label") == "SPAM" and sim_decision.get("confidence", 0) > 0.9:
            classification = sim_decision
        elif classification.get("label") != "SPAM" and sim_decision.get("confidence", 0) > classification.get("confidence", 0):
            classification = sim_decision

    # --- Reasoning ---
    if reasoner_agent:
        try:
            final = reasoner_agent.evaluate(
                classification, similarity=sim_decision, language=lang, spell_issues=spell_result
            )
        except Exception:
            final = classification
    else:
        final = classification

    # --- Result ---
    result = {
        "id": text_id,
        "text": sms,
        "language": lang,
        "language_conf": float(lang_conf),
        "spellcheck": spell_result,
        "similar_matches": sim_matches or [],
        "raw_classification": classification,
        "final_label": final.get("label"),
        "final_confidence": float(final.get("confidence", 0.0)),
        "reason_source": final.get("reason_source", "none")
    }

    if log:
        print(f"[predict_text] id={text_id} label={result['final_label']} conf={result['final_confidence']:.3f}")
    if log_all:
        print(f"[predict_text] full result: {result}")

    return result