#!/usr/bin/env python3
"""
model_features.py - bouwt de model-laag-feature-cache voor de train/evaluatie-lus.

Draait in de geisoleerde venv (.venv-deep) want het laadt een Nederlands taalmodel.
Laadt het model EEN keer, scoort alle teksten in de opgegeven mappen, en schrijft
een cache (sha1-van-tekst -> ruwe model-features) die calibrate.py/evaluate.py
(stdlib) daarna lezen via features.py.

Gebruik:
    .venv-deep/bin/python model_features.py training_data/human training_data/ai_generated
    .venv-deep/bin/python model_features.py <map> [<map> ...] --model GroNLP/gpt2-small-dutch \
        --cache training_data/.model_cache.json

Zonder deze cache draait de lus gewoon door op alleen de 8 stdlib-features.
"""

import argparse
import json
import math
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import detect_perplexity as dp
import features as F

DEFAULT_CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "training_data", ".model_cache.json")


def score_tekst(tekst, tok, model):
    st = dp.token_stats(tekst, tok, model, sliding=True)
    if not st:
        return None
    a = dp.aggregeer(st)
    # per-zin perplexity-variatie (steekproef bij veel zinnen)
    zinnen = dp.split_zinnen(tekst)
    if len(zinnen) > 80:
        stap = len(zinnen) / 80.0
        zinnen = [zinnen[int(i * stap)] for i in range(80)]
    ppls = []
    for z in zinnen:
        s = dp.token_stats(z, tok, model)
        if s and len(s["logp"]) >= 3:
            ppls.append(math.exp(-sum(s["logp"]) / len(s["logp"])))
    cv = (statistics.pstdev(ppls) / statistics.mean(ppls)) if len(ppls) >= 3 and statistics.mean(ppls) else None
    a["burst_ppl_cv"] = round(cv, 4) if cv is not None else None
    return a


def main():
    ap = argparse.ArgumentParser(description="Bouw de model-laag-feature-cache.")
    ap.add_argument("dirs", nargs="+", help="mappen met teksten (.md/.txt)")
    ap.add_argument("--model", default=dp.DEFAULT_MODEL)
    ap.add_argument("--cache", default=DEFAULT_CACHE)
    args = ap.parse_args()

    try:
        import torch  # noqa
        import transformers  # noqa
    except Exception as e:
        print(f"FOUT: model-laag niet beschikbaar ({e}). Draai dit met .venv-deep/bin/python.")
        sys.exit(2)

    cache = {}
    if os.path.exists(args.cache):
        try:
            cache = json.load(open(args.cache, encoding="utf-8"))
        except Exception:
            cache = {}

    teksten = []
    for d in args.dirs:
        teksten += F.lees_map(d)
    todo = [(p, t) for (p, t) in teksten if F.tekst_key(t) not in cache]
    print(f"{len(teksten)} teksten, {len(todo)} nieuw te scoren met {args.model}...", flush=True)
    if not todo:
        print("cache al compleet.")
        return

    tok, model = dp.laad_model(args.model)
    for i, (pad, tekst) in enumerate(todo, 1):
        a = score_tekst(tekst, tok, model)
        if a:
            cache[F.tekst_key(tekst)] = a
        if i % 10 == 0 or i == len(todo):
            print(f"  {i}/{len(todo)}", flush=True)

    os.makedirs(os.path.dirname(args.cache), exist_ok=True)
    with open(args.cache, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False)
    print(f"cache geschreven: {args.cache} ({len(cache)} teksten, model {args.model})")


if __name__ == "__main__":
    main()
