#!/usr/bin/env python3
"""
analyse_fouten.py - foutenanalyse voor /detecteer.

Toont per misclassificatie WAAROM de detector fout zat: het citaat, de voorspelde
kans, en de features die hem de verkeerde kant op duwden (gewicht x feature-waarde).
Plus concrete bijstel-hints (welke lexicon-woorden/patronen vuurden in mensentekst).
Zo weet je precies wat je boven in detect_stats.py moet aanpassen.

Gebruik:
    python3 analyse_fouten.py --human test/human --ai test/ai_generated
    python3 analyse_fouten.py --human th/ --ai ta/ --config config_research.json
"""

import argparse
import datetime
import json
import os

import detect_stats
import features as F

ART_DIR = os.path.expanduser("~/claude-floor/Claude/Artifacts/detecteer-evals")


def bijdragen(vec, namen, logreg):
    w = logreg.get("weights", {})
    paren = [(naam, float(w.get(naam, 0.0)) * x, x) for naam, x in zip(namen, vec)]
    return sorted(paren, key=lambda t: -abs(t[1]))


def main():
    ap = argparse.ArgumentParser(description="Foutenanalyse voor /detecteer.")
    ap.add_argument("--human", required=True)
    ap.add_argument("--ai", required=True)
    ap.add_argument("--config", default=detect_stats._CONFIG_PAD)
    ap.add_argument("--cache", default=os.path.join(os.path.dirname(detect_stats._CONFIG_PAD),
                                                    "training_data", ".model_cache.json"))
    ap.add_argument("--datum", default=datetime.date.today().isoformat())
    ap.add_argument("--out-dir", default=ART_DIR)
    args = ap.parse_args()

    if not os.path.exists(args.config):
        print(f"Geen config op {args.config}. Draai eerst calibrate.py.")
        return
    cfg = json.load(open(args.config, encoding="utf-8"))
    namen = cfg.get("meta", {}).get("features", F.STDLIB_KEYS)
    include_model = cfg.get("meta", {}).get("include_model_features", False)
    drempel = cfg.get("drempel", 0.5)
    cache = {}
    if include_model and os.path.exists(args.cache):
        cache = json.load(open(args.cache, encoding="utf-8"))

    items = [(p, t, 0) for p, t in F.lees_map(args.human)] + \
            [(p, t, 1) for p, t in F.lees_map(args.ai)]

    fp, fn = [], []
    schuld_fp = {}  # feature -> som bijdrage in false positives
    for pad, tekst, label in items:
        vec = F.feature_vector(tekst, cache, include_model)
        kans = F.predict_kans(vec, namen, cfg["logreg"])
        voorspeld = 1 if kans >= drempel else 0
        if voorspeld == label:
            continue
        bij = bijdragen(vec, namen, cfg["logreg"])
        rec = {"pad": pad, "kans": round(kans, 3), "bijdragen": bij, "tekst": tekst}
        if label == 0:  # mens, maar als AI geflagd
            fp.append(rec)
            for naam, c, _ in bij:
                if c > 0:
                    schuld_fp[naam] = schuld_fp.get(naam, 0.0) + c
        else:  # AI, maar gemist
            fn.append(rec)

    os.makedirs(args.out_dir, exist_ok=True)
    md_pad = os.path.join(args.out_dir, f"{args.datum}-foutenanalyse.md")
    with open(md_pad, "w", encoding="utf-8") as f:
        f.write(f"# /detecteer foutenanalyse {args.datum}\n\n")
        f.write(f"Config `{os.path.basename(args.config)}`, drempel {drempel:.3f}. "
                f"{len(fp)} false positives (mens geflagd als AI), "
                f"{len(fn)} false negatives (AI gemist).\n\n")

        if schuld_fp:
            f.write("## Welke features veroorzaken de valse beschuldigingen\n\n")
            for naam, som in sorted(schuld_fp.items(), key=lambda kv: -kv[1]):
                f.write(f"- `{naam}`: totale foute bijdrage +{round(som,2)}\n")
            f.write("\nOverweeg deze features lager te wegen, of in detect_stats.py de "
                    "lexicon-woorden/patronen te schrappen die in mensentekst vuren.\n\n")

        def blok(titel, lijst, kant):
            f.write(f"## {titel}\n\n")
            if not lijst:
                f.write("Geen.\n\n")
                return
            for r in lijst[:25]:
                f.write(f"### {os.path.basename(r['pad'])} (kans AI = {r['kans']})\n\n")
                top = [b for b in r["bijdragen"] if abs(b[1]) > 1e-6][:5]
                f.write("Sterkste features: " +
                        ", ".join(f"`{n}` {c:+.2f} (waarde {x:.2f})" for n, c, x in top) + "\n\n")
                if kant == "fp":
                    res = detect_stats.analyseer(r["tekst"])
                    hits = list(res["lexicon"]["nl_hits"].items()) + \
                           [(p["naam"], p["hits"]) for p in res["patronen_gevuurd"]]
                    if hits:
                        f.write("Vuurde op (heroverweeg): " +
                                ", ".join(f"{h[0]} ({h[1]})" for h in hits[:8]) + "\n\n")
                fragment = " ".join(r["tekst"].split())[:280]
                f.write(f"> {fragment}\n\n")

        blok("False positives (mensentekst onterecht als AI)", fp, "fp")
        blok("False negatives (AI-tekst gemist)", fn, "fn")
        f.write("---\n\nVerbeterlus: pas het lexicon/de patronen/de weging boven in "
                "`detect_stats.py` aan, of voeg trainingsdata toe, draai daarna opnieuw "
                "`calibrate.py` en `evaluate.py`, en vergelijk de cijfers.\n")

    print(f"{len(fp)} false positives, {len(fn)} false negatives.")
    if schuld_fp:
        top = sorted(schuld_fp.items(), key=lambda kv: -kv[1])[:3]
        print("Grootste FP-veroorzakers: " + ", ".join(f"{n} (+{round(s,2)})" for n, s in top))
    print(f"Rapport: {md_pad}")


if __name__ == "__main__":
    main()
