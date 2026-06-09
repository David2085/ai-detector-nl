#!/usr/bin/env python3
"""
features.py - gedeelde feature-extractie voor de /detecteer train/evaluatie-lus.

Een bron van waarheid zodat calibrate.py, evaluate.py en analyse_fouten.py exact
dezelfde feature-vector gebruiken. Twee modi:

  * stdlib (default): de 8 subscores uit detect_stats.analyseer(). Geen dependencies.
  * +model: zeven extra features uit de model-laag-cache (model_features.py), elk
    via een bounded [0,1]-transform zodat alles in dezelfde schaal blijft.

Alle features liggen in [0,1] en hoger = meer AI-richting, zodat een logistische
regressie zonder standaardisatie stabiel traint.
"""

import glob
import hashlib
import os

import detect_stats

# De 8 stdlib-subscores (volgorde is de feature-volgorde).
STDLIB_KEYS = [
    "lexicon_nl", "lexicon_en", "patroon_dekking", "burstiness",
    "structureel", "hedging", "transitie", "chatbot",
]

# De model-laag-features (alleen bij --include-model-features, vereist de cache).
MODEL_KEYS = [
    "ppl_score", "gltr_top10", "gltr_top100", "gltr_rest",
    "logrank_score", "lrr_score", "burst_ppl_score",
]


def feature_namen(include_model=False):
    return STDLIB_KEYS + (MODEL_KEYS if include_model else [])


def tekst_key(tekst):
    """Stabiele sleutel voor de model-cache: sha1 van de ruwe tekst."""
    return hashlib.sha1(tekst.encode("utf-8")).hexdigest()


def lees_map(pad):
    """Lees alle .md/.txt (recursief) met >= 50 woorden. Geeft [(pad, tekst)]."""
    teksten = []
    for ext in ("*.md", "*.txt"):
        for fp in sorted(glob.glob(os.path.join(pad, "**", ext), recursive=True)):
            try:
                with open(fp, "r", encoding="utf-8", errors="replace") as f:
                    t = f.read()
                if len(detect_stats.woorden(t)) >= 50:
                    teksten.append((fp, t))
            except Exception:
                pass
    return teksten


def _clamp01(x):
    return max(0.0, min(1.0, x))


def model_subscores(raw):
    """Zet ruwe model-laag-waarden om naar bounded [0,1]-features (hoger = AI).
    `raw` is het 'geheel'-dict (plus burstiness_cv) uit model_features.py."""
    ppl = raw.get("perplexity")
    gltr = raw.get("gltr_buckets", {})
    lrr = raw.get("lrr")
    mlr = raw.get("mean_log_rank")
    cv = raw.get("burst_ppl_cv")
    return {
        # lagere perplexity = voorspelbaarder = AI; soft bounded, model-onafhankelijk monotoon
        "ppl_score": _clamp01(1.0 / (1.0 + (ppl / 20.0))) if ppl is not None else 0.0,
        "gltr_top10": _clamp01(gltr.get("top10", 0.0)),
        "gltr_top100": _clamp01(gltr.get("top100", 0.0)),
        "gltr_rest": _clamp01(1.0 - gltr.get("rest", 0.0)),  # weinig staart-tokens = AI
        "logrank_score": _clamp01((3.0 - mlr) / 3.0) if mlr is not None else 0.0,
        "lrr_score": _clamp01((lrr - 1.5) / 1.0) if lrr is not None else 0.0,
        "burst_ppl_score": _clamp01((1.5 - cv) / 1.5) if cv is not None else 0.0,
    }


def feature_vector(tekst, model_cache=None, include_model=False):
    """Volledige feature-vector voor een tekst (volgorde = feature_namen())."""
    res = detect_stats.analyseer(tekst)
    sub = res["subscores"]
    vec = [float(sub.get(k, 0.0)) for k in STDLIB_KEYS]
    if include_model:
        raw = (model_cache or {}).get(tekst_key(tekst))
        ms = model_subscores(raw) if raw else {k: 0.0 for k in MODEL_KEYS}
        vec += [float(ms.get(k, 0.0)) for k in MODEL_KEYS]
    return vec


def predict_kans(vec, namen, logreg):
    """Pas een getrainde logreg (config['logreg']) toe op een feature-vector."""
    import math
    z = float(logreg.get("bias", 0.0))
    w = logreg.get("weights", {})
    for naam, x in zip(namen, vec):
        z += float(w.get(naam, 0.0)) * x
    if z < -60:
        return 0.0
    if z > 60:
        return 1.0
    return 1.0 / (1.0 + math.exp(-z))
