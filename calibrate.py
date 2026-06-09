#!/usr/bin/env python3
"""
calibrate.py - train de /detecteer-classifier op gelabelde Nederlandse tekst.

Traint een logistische regressie over de feature-vector uit features.py (8 stdlib-
features, of 15 met --include-model-features). Nieuw t.o.v. v1: een echte
held-out-schatting via k-fold cross-validatie (of een enkele train/test-split),
feature-importance, en een drempel op een vaste lage false-positive-rate.

Gebruik:
    python3 calibrate.py --human training_data/human --ai training_data/ai_generated
    python3 calibrate.py --human h/ --ai a/ --cv 5 --doel-fpr 0.05
    python3 calibrate.py --human h/ --ai a/ --include-model-features   # vereist model-cache

Schrijft config.json (stdlib-only, ook live gebruikt door detect_stats.py) of
config_research.json (met model-features; alleen voor offline analyse, want de
model-laag is niet live beschikbaar in detect_stats.py).

Tip: stop in de mens-map bewust ook eenvoudige/non-native NL-tekst, anders
kalibreer je de bekende bias tegen die schrijvers er niet uit.
"""

import argparse
import json
import math
import os
import random

import detect_stats
import features as F

random.seed(13)


def sigmoid(z):
    if z < -60:
        return 0.0
    if z > 60:
        return 1.0
    return 1.0 / (1.0 + math.exp(-z))


def train(X, y, epochs=3000, lr=0.3, l2=1e-3):
    nf = len(X[0])
    w = [0.0] * nf
    b = 0.0
    m = len(X)
    for _ in range(epochs):
        gw = [0.0] * nf
        gb = 0.0
        for xi, yi in zip(X, y):
            p = sigmoid(b + sum(w[j] * xi[j] for j in range(nf)))
            err = p - yi
            for j in range(nf):
                gw[j] += err * xi[j]
            gb += err
        for j in range(nf):
            w[j] -= lr * (gw[j] / m + l2 * w[j])
        b -= lr * (gb / m)
    return w, b


def kans(xi, w, b):
    return sigmoid(b + sum(w[j] * xi[j] for j in range(len(xi))))


def drempel_op_fpr(scores_mens, doel_fpr):
    s = sorted(scores_mens, reverse=True)
    if not s:
        return 0.5
    k = max(0, int(math.floor(doel_fpr * len(s))) - 1)
    return min(1.0, s[k] + 1e-6) if k < len(s) else 1.0


def stratified_folds(n_mens, n_ai, k):
    """Geef k folds als lijsten van globale indices (mens = 0..n_mens-1, AI = daarna)."""
    mens = list(range(n_mens))
    ai = list(range(n_mens, n_mens + n_ai))
    random.shuffle(mens)
    random.shuffle(ai)
    folds = [[] for _ in range(k)]
    for i, idx in enumerate(mens):
        folds[i % k].append(idx)
    for i, idx in enumerate(ai):
        folds[i % k].append(idx)
    return folds


def metrics(scores, labels, drempel):
    tp = sum(1 for s, y in zip(scores, labels) if y == 1 and s >= drempel)
    fn = sum(1 for s, y in zip(scores, labels) if y == 1 and s < drempel)
    fp = sum(1 for s, y in zip(scores, labels) if y == 0 and s >= drempel)
    tn = sum(1 for s, y in zip(scores, labels) if y == 0 and s < drempel)
    tpr = tp / (tp + fn) if (tp + fn) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    acc = (tp + tn) / len(labels) if labels else 0.0
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "tpr": round(tpr, 3), "fpr": round(fpr, 3), "accuracy": round(acc, 3)}


def main():
    ap = argparse.ArgumentParser(description="Kalibreer /detecteer op NL-teksten.")
    ap.add_argument("--human", required=True)
    ap.add_argument("--ai", required=True)
    ap.add_argument("--doel-fpr", type=float, default=0.05)
    ap.add_argument("--cv", type=int, default=5, help="aantal folds (0 = geen CV, dan --test-split)")
    ap.add_argument("--test-split", type=float, default=0.2, help="gebruikt als --cv 0")
    ap.add_argument("--epochs", type=int, default=3000)
    ap.add_argument("--include-model-features", action="store_true")
    ap.add_argument("--cache", default=os.path.join(os.path.dirname(detect_stats._CONFIG_PAD),
                                                    "training_data", ".model_cache.json"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    include_model = args.include_model_features
    namen = F.feature_namen(include_model)
    cache = {}
    if include_model:
        if os.path.exists(args.cache):
            cache = json.load(open(args.cache, encoding="utf-8"))
        else:
            print(f"WAARSCHUWING: model-cache {args.cache} ontbreekt; model-features worden 0. "
                  f"Draai eerst .venv-deep/bin/python model_features.py.")

    mens = F.lees_map(args.human)
    ai = F.lees_map(args.ai)
    if len(mens) < 4 or len(ai) < 4:
        print(f"Te weinig data: {len(mens)} mens, {len(ai)} AI. Minimaal ~4 elk (liefst tientallen).")
        return

    Xm = [F.feature_vector(t, cache, include_model) for _, t in mens]
    Xa = [F.feature_vector(t, cache, include_model) for _, t in ai]
    X = Xm + Xa
    y = [0.0] * len(mens) + [1.0] * len(ai)

    # ---- Held-out schatting (CV of enkele split) ----
    held_scores, held_labels = [], []
    if args.cv and args.cv >= 2 and len(mens) >= args.cv and len(ai) >= args.cv:
        folds = stratified_folds(len(mens), len(ai), args.cv)
        for vf in range(args.cv):
            test_idx = set(folds[vf])
            tr = [(X[i], y[i]) for i in range(len(X)) if i not in test_idx]
            w, b = train([a for a, _ in tr], [c for _, c in tr], epochs=args.epochs)
            tr_mens = [kans(X[i], w, b) for i in range(len(X)) if i not in test_idx and y[i] == 0]
            thr = drempel_op_fpr(tr_mens, args.doel_fpr)
            for i in sorted(test_idx):
                held_scores.append(kans(X[i], w, b))
                held_labels.append(y[i])
        eval_modus = f"{args.cv}-fold CV"
    else:
        idx = list(range(len(X)))
        random.shuffle(idx)
        ntest = max(1, int(args.test_split * len(idx)))
        test_idx = set(idx[:ntest])
        tr = [(X[i], y[i]) for i in idx if i not in test_idx]
        w, b = train([a for a, _ in tr], [c for _, c in tr], epochs=args.epochs)
        tr_mens = [kans(X[i], w, b) for i in idx if i not in test_idx and y[i] == 0]
        thr = drempel_op_fpr(tr_mens, args.doel_fpr)
        for i in sorted(test_idx):
            held_scores.append(kans(X[i], w, b))
            held_labels.append(y[i])
        eval_modus = f"enkele split ({1 - args.test_split:.0%}/{args.test_split:.0%})"

    # ---- Finaal model op ALLE data + drempel op alle mens-scores ----
    w, b = train(X, y, epochs=args.epochs)
    mens_scores = [kans(X[i], w, b) for i in range(len(mens))]
    drempel = drempel_op_fpr(mens_scores, args.doel_fpr)
    held_m = metrics(held_scores, held_labels, drempel)

    out = args.out or os.path.join(os.path.dirname(detect_stats._CONFIG_PAD),
                                   "config_research.json" if include_model else "config.json")
    cfg = {
        "logreg": {"weights": {namen[j]: round(w[j], 4) for j in range(len(namen))},
                   "bias": round(b, 4)},
        "drempel": round(drempel, 4),
        "meta": {
            "n_mens": len(mens), "n_ai": len(ai),
            "features": namen, "include_model_features": include_model,
            "doel_fpr": args.doel_fpr, "eval_modus": eval_modus,
            "heldout": held_m,
        },
    }
    with open(out, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)

    print(f"Gekalibreerd op {len(mens)} mens + {len(ai)} AI ({len(namen)} features).")
    print(f"Held-out ({eval_modus}) bij drempel {drempel:.3f}: "
          f"accuracy {held_m['accuracy']}, TPR {held_m['tpr']}, FPR {held_m['fpr']} "
          f"(TP {held_m['tp']} FP {held_m['fp']} TN {held_m['tn']} FN {held_m['fn']}).")
    rang = sorted(range(len(namen)), key=lambda j: -abs(w[j]))
    print("Feature-gewichten (sterkste eerst):")
    for j in rang:
        print(f"   {namen[j]:<16} {w[j]:+.2f}")
    print(f"Geschreven naar {out}")
    if not include_model:
        print("detect_stats.py gebruikt dit config.json nu automatisch (kalibratie-veld).")


if __name__ == "__main__":
    main()
