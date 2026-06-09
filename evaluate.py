#!/usr/bin/env python3
"""
evaluate.py - meet de /detecteer-classifier op een gelabelde test-set.

Laadt een config (getraind door calibrate.py), scoort een aparte test-map, en
rapporteert de volledige cijfers: confusion matrix, accuracy, precision, recall,
F1, AUROC en TPR bij een vaste lage FPR (de RAID-norm). Schrijft JSON plus een
leesbaar markdown-rapport.

Gebruik:
    python3 evaluate.py --human test/human --ai test/ai_generated
    python3 evaluate.py --human th/ --ai ta/ --config config_research.json --doel-fpr 0.05
"""

import argparse
import datetime
import json
import os

import detect_stats
import features as F

ART_DIR = os.path.expanduser("~/claude-floor/Claude/Artifacts/detecteer-evals")


def auroc(scores, labels):
    """Rank-gebaseerde AUROC (Mann-Whitney). Geen numpy nodig."""
    paren = sorted(zip(scores, labels), key=lambda t: t[0])
    n = len(paren)
    # gemiddelde rangen (ties)
    rangen = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j < n and paren[j][0] == paren[i][0]:
            j += 1
        gem = (i + 1 + j) / 2.0
        for k in range(i, j):
            rangen[k] = gem
        i = j
    pos = sum(1 for _, y in paren if y == 1)
    neg = n - pos
    if pos == 0 or neg == 0:
        return None
    som_pos = sum(rangen[k] for k in range(n) if paren[k][1] == 1)
    return round((som_pos - pos * (pos + 1) / 2.0) / (pos * neg), 4)


def tpr_bij_fpr(scores, labels, doel_fpr):
    drempels = sorted(set(scores), reverse=True)
    beste = (0.0, 1.0)
    for thr in drempels:
        tp = sum(1 for s, y in zip(scores, labels) if y == 1 and s >= thr)
        fn = sum(1 for s, y in zip(scores, labels) if y == 1 and s < thr)
        fp = sum(1 for s, y in zip(scores, labels) if y == 0 and s >= thr)
        tn = sum(1 for s, y in zip(scores, labels) if y == 0 and s < thr)
        fpr = fp / (fp + tn) if (fp + tn) else 0.0
        tpr = tp / (tp + fn) if (tp + fn) else 0.0
        if fpr <= doel_fpr:
            beste = (tpr, thr)
    return beste


def confusion(scores, labels, drempel):
    tp = sum(1 for s, y in zip(scores, labels) if y == 1 and s >= drempel)
    fn = sum(1 for s, y in zip(scores, labels) if y == 1 and s < drempel)
    fp = sum(1 for s, y in zip(scores, labels) if y == 0 and s >= drempel)
    tn = sum(1 for s, y in zip(scores, labels) if y == 0 and s < drempel)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    acc = (tp + tn) / len(labels) if labels else 0.0
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "accuracy": round(acc, 3), "precision": round(prec, 3),
            "recall": round(rec, 3), "f1": round(f1, 3)}


def main():
    ap = argparse.ArgumentParser(description="Evalueer /detecteer op een test-set.")
    ap.add_argument("--human", required=True)
    ap.add_argument("--ai", required=True)
    ap.add_argument("--config", default=detect_stats._CONFIG_PAD)
    ap.add_argument("--doel-fpr", type=float, default=0.05)
    ap.add_argument("--cache", default=os.path.join(os.path.dirname(detect_stats._CONFIG_PAD),
                                                    "training_data", ".model_cache.json"))
    ap.add_argument("--datum", default=datetime.date.today().isoformat())
    ap.add_argument("--out-dir", default=ART_DIR)
    args = ap.parse_args()

    if not os.path.exists(args.config):
        print(f"Geen config gevonden op {args.config}. Draai eerst calibrate.py.")
        return
    cfg = json.load(open(args.config, encoding="utf-8"))
    namen = cfg.get("meta", {}).get("features", F.STDLIB_KEYS)
    include_model = cfg.get("meta", {}).get("include_model_features", False)
    cache = {}
    if include_model and os.path.exists(args.cache):
        cache = json.load(open(args.cache, encoding="utf-8"))

    mens = F.lees_map(args.human)
    ai = F.lees_map(args.ai)
    if not mens or not ai:
        print(f"Test-set leeg of onvolledig: {len(mens)} mens, {len(ai)} AI.")
        return

    items = [(p, t, 0) for p, t in mens] + [(p, t, 1) for p, t in ai]
    scores, labels = [], []
    for pad, tekst, label in items:
        vec = F.feature_vector(tekst, cache, include_model)
        scores.append(F.predict_kans(vec, namen, cfg["logreg"]))
        labels.append(label)

    drempel = cfg.get("drempel", 0.5)
    conf = confusion(scores, labels, drempel)
    au = auroc(scores, labels)
    tpr_fpr, thr_fpr = tpr_bij_fpr(scores, labels, args.doel_fpr)

    resultaat = {
        "config": args.config, "n_mens": len(mens), "n_ai": len(ai),
        "drempel": drempel, "confusion": conf, "auroc": au,
        "tpr_bij_doel_fpr": {"doel_fpr": args.doel_fpr, "tpr": round(tpr_fpr, 3),
                             "drempel": round(thr_fpr, 4)},
        "features": namen, "include_model_features": include_model,
    }

    os.makedirs(args.out_dir, exist_ok=True)
    md_pad = os.path.join(args.out_dir, f"{args.datum}-eval.md")
    with open(md_pad, "w", encoding="utf-8") as f:
        f.write(f"# /detecteer evaluatie {args.datum}\n\n")
        f.write(f"Config: `{args.config}` ({len(namen)} features, "
                f"model-features: {include_model}).\n")
        f.write(f"Test-set: {len(mens)} mens, {len(ai)} AI. Drempel {drempel:.3f}.\n\n")
        f.write("## Confusion matrix\n\n")
        f.write("|            | voorspeld AI | voorspeld mens |\n|---|---|---|\n")
        f.write(f"| echt AI    | {conf['tp']} (TP) | {conf['fn']} (FN) |\n")
        f.write(f"| echt mens  | {conf['fp']} (FP) | {conf['tn']} (TN) |\n\n")
        f.write("## Cijfers\n\n")
        f.write(f"- Accuracy: {conf['accuracy']}\n- Precision: {conf['precision']}\n")
        f.write(f"- Recall (TPR): {conf['recall']}\n- F1: {conf['f1']}\n")
        f.write(f"- AUROC: {au}\n")
        f.write(f"- TPR bij FPR<= {args.doel_fpr}: {round(tpr_fpr,3)} "
                f"(drempel {round(thr_fpr,4)})\n\n")
        f.write("Lees AUROC los van accuracy: AUROC meet rangschikking ongeacht drempel. "
                "TPR@vaste-FPR is de eerlijke maat voor een onderwijs-context "
                "(weinig valse beschuldigingen).\n")

    print(json.dumps(resultaat, ensure_ascii=False, indent=2))
    print(f"\nRapport: {md_pad}")


if __name__ == "__main__":
    main()
