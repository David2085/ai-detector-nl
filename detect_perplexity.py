#!/usr/bin/env python3
"""
detect_perplexity.py - de model-gebaseerde detectiesignalen (familie A uit het
onderzoek). Optioneel: vereist `transformers` + een Nederlands causaal taalmodel.

Berekent de signalen die je NIET zonder een taalmodel kunt meten:
  - perplexity en gemiddelde log-likelihood (voorspelbaarheid)
  - mean log-rank en LRR (Log-Likelihood-Log-Rank-Ratio)
  - GLTR rank-buckets (fractie tokens in top-10 / top-100 / top-1000 / rest)
  - per-zin perplexity -> burstiness (stdev over zinnen)
  - optioneel de Binoculars-ratio met een tweede, verwant model

Degradeert netjes: als torch/transformers of het model ontbreekt, print het
{"beschikbaar": false, ...} zodat de /detecteer-skill gewoon doordraait op de
stdlib-laag (detect_stats.py).

Gebruik:
    python3 detect_perplexity.py tekst.md
    python3 detect_perplexity.py --text "..." --model GroNLP/gpt2-small-dutch
    python3 detect_perplexity.py tekst.md --performer GroNLP/gpt2-medium-dutch   # Binoculars

Aanbevolen NL-modellen (klein -> sterk):
    GroNLP/gpt2-small-dutch   (0.1B, CPU-haalbaar, default)
    GroNLP/gpt2-medium-dutch
    BramVanroy/fietje-2        (base + chat: geschikt Binoculars-paar)
    Rijgersberg/GEITje-7B      (sterker, 4-bit aangeraden)

Installatie van de model-laag:
    pip install transformers   (torch staat er al)
"""

import argparse
import json
import math
import re
import statistics
import sys

DEFAULT_MODEL = "GroNLP/gpt2-small-dutch"


def lees_input(args):
    if args.text is not None:
        return args.text
    if args.path in (None, "-"):
        return sys.stdin.read()
    with open(args.path, "r", encoding="utf-8", errors="replace") as f:
        return f.read()


def split_zinnen(tekst):
    stuk = re.sub(r"\s+", " ", tekst.strip())
    ruw = re.split(r"(?<=[.!?])\s+(?=[A-ZÀ-Þ\"'(])", stuk)
    return [z.strip() for z in ruw if len(z.strip()) > 1]


def niet_beschikbaar(reden):
    print(json.dumps({
        "beschikbaar": False,
        "reden": reden,
        "installatie": "pip install transformers  (torch staat er al)",
        "advies": "de /detecteer-skill werkt zonder deze laag door op detect_stats.py",
    }, ensure_ascii=False, indent=2))
    sys.exit(0)


def laad_model(model_naam):
    import torch  # noqa
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_naam)
    model = AutoModelForCausalLM.from_pretrained(model_naam)
    model.eval()
    return tok, model


def _score_window(window_ids, model):
    """Scoor een venster van token-ids; geef per-token log-prob en rang."""
    import torch
    import torch.nn.functional as F
    with torch.no_grad():
        logits = model(window_ids).logits          # [1, T, V]
    shift_logits = logits[0, :-1, :]                # [T-1, V]
    shift_targets = window_ids[0, 1:]               # [T-1]
    log_probs = F.log_softmax(shift_logits, dim=-1)
    tgt_logp = log_probs[range(shift_targets.shape[0]), shift_targets]
    tgt_logit = shift_logits[range(shift_targets.shape[0]), shift_targets].unsqueeze(-1)
    rangen = (shift_logits > tgt_logit).sum(dim=-1) + 1
    return tgt_logp.tolist(), rangen.tolist()


def token_stats(tekst, tok, model, max_len=512, sliding=False):
    """Per-token log-prob en rang. Bij sliding=True wordt de HELE tekst gescoord
    via opeenvolgende vensters (representatief voor lange documenten); anders
    alleen het eerste venster (snel, voor korte tekst en per-zin)."""
    import torch

    ids = tok(tekst, return_tensors="pt").input_ids[0]  # [N], geen truncatie
    n = ids.shape[0]
    if n < 2:
        return None

    if not sliding or n <= max_len:
        window = ids[:max_len].unsqueeze(0)
        logp, rangen = _score_window(window, model)
        return {"logp": logp, "rangen": rangen}

    # niet-overlappende vensters over de volledige sequentie
    alle_logp, alle_rangen = [], []
    for start in range(0, n, max_len):
        window = ids[start:start + max_len].unsqueeze(0)
        if window.shape[1] < 2:
            break
        logp, rangen = _score_window(window, model)
        alle_logp.extend(logp)
        alle_rangen.extend(rangen)
    return {"logp": alle_logp, "rangen": alle_rangen}


def aggregeer(stats):
    logp = stats["logp"]
    rangen = stats["rangen"]
    n = len(logp)
    mean_logp = sum(logp) / n
    perplexity = math.exp(-mean_logp)
    log_rangen = [math.log(r + 1e-9) for r in rangen]
    mean_log_rank = sum(log_rangen) / n
    # LRR = mean(log p) / mean(log rank), beide negatief/positief; volgens DetectLLM
    lrr = (-mean_logp) / (mean_log_rank + 1e-9) if mean_log_rank else None
    # GLTR rank-buckets
    top10 = sum(1 for r in rangen if r <= 10) / n
    top100 = sum(1 for r in rangen if 10 < r <= 100) / n
    top1000 = sum(1 for r in rangen if 100 < r <= 1000) / n
    rest = sum(1 for r in rangen if r > 1000) / n
    return {
        "perplexity": round(perplexity, 2),
        "mean_log_prob": round(mean_logp, 4),
        "mean_log_rank": round(mean_log_rank, 4),
        "lrr": round(lrr, 4) if lrr is not None else None,
        "gltr_buckets": {
            "top10": round(top10, 3),
            "top100": round(top100, 3),
            "top1000": round(top1000, 3),
            "rest": round(rest, 3),
        },
        "n_tokens": n,
    }


def main():
    ap = argparse.ArgumentParser(description="Model-gebaseerde AI-detectiesignalen (optioneel).")
    ap.add_argument("path", nargs="?", help="pad naar tekst, of - voor stdin")
    ap.add_argument("--text", help="losse tekst")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="observer-model (causaal LM)")
    ap.add_argument("--performer", help="tweede model voor Binoculars-ratio (zelfde tokenizer)")
    args = ap.parse_args()
    if args.path is None and args.text is None:
        ap.error("geef een pad, --text of - (stdin)")

    tekst = lees_input(args)

    try:
        import torch  # noqa
    except Exception as e:
        niet_beschikbaar(f"torch niet importeerbaar: {e}")
    try:
        import transformers  # noqa
    except Exception as e:
        niet_beschikbaar(f"transformers niet geinstalleerd: {e}")

    try:
        tok, model = laad_model(args.model)
    except Exception as e:
        niet_beschikbaar(f"model '{args.model}' kon niet laden (download/compat?): {e}")

    stats = token_stats(tekst, tok, model, sliding=True)
    if stats is None:
        niet_beschikbaar("tekst te kort voor token-statistiek")
    geheel = aggregeer(stats)

    # Per-zin perplexity -> burstiness. Bij veel zinnen: een gelijkmatige steekproef
    # (max 150) om de CPU-tijd te beperken zonder de spreiding te vertekenen.
    zinnen = split_zinnen(tekst)
    if len(zinnen) > 150:
        stap = len(zinnen) / 150.0
        zinnen = [zinnen[int(i * stap)] for i in range(150)]
    zin_ppl = []
    for z in zinnen:
        s = token_stats(z, tok, model)
        if s and len(s["logp"]) >= 3:
            mlp = sum(s["logp"]) / len(s["logp"])
            zin_ppl.append(math.exp(-mlp))
    burst = None
    if len(zin_ppl) >= 3:
        burst = {
            "gem_zin_perplexity": round(statistics.mean(zin_ppl), 2),
            "stdev_zin_perplexity": round(statistics.pstdev(zin_ppl), 2),
            "variatiecoefficient": round(statistics.pstdev(zin_ppl) / statistics.mean(zin_ppl), 3),
            "interpretatie": "lage variatie = AI-richting; hoge variatie = menselijk",
        }

    uit = {
        "beschikbaar": True,
        "model": args.model,
        "geheel": geheel,
        "burstiness_perplexity": burst,
        "interpretatie": {
            "perplexity": "laag = voorspelbaar = AI-richting (NB: ook laag bij non-native/eenvoudig)",
            "gltr_top10": "hoge top10-fractie = AI-richting (tokens uit de kop van de verdeling)",
            "lrr": "hoger = AI-richting (DetectLLM)",
        },
    }

    # Optioneel Binoculars
    if args.performer:
        try:
            tok2, perf = laad_model(args.performer)
            import torch
            import torch.nn.functional as F
            ids = tok(tekst, return_tensors="pt", truncation=True, max_length=512).input_ids
            with torch.no_grad():
                obs_logits = model(ids).logits[0, :-1, :]
                perf_logits = perf(ids).logits[0, :-1, :]
            tgt = ids[0, 1:]
            obs_logp = F.log_softmax(obs_logits, dim=-1)
            log_ppl = -obs_logp[range(tgt.shape[0]), tgt].mean().item()
            # cross-perplexity: gemiddelde cross-entropie observer-verdeling vs performer-log-verdeling
            perf_logp = F.log_softmax(perf_logits, dim=-1)
            obs_p = obs_logp.exp()
            x_ppl = -(obs_p * perf_logp).sum(dim=-1).mean().item()
            binoc = log_ppl / x_ppl if x_ppl else None
            uit["binoculars"] = {
                "performer": args.performer,
                "log_perplexity": round(log_ppl, 4),
                "cross_perplexity": round(x_ppl, 4),
                "score": round(binoc, 4) if binoc is not None else None,
                "interpretatie": "lager dan drempel (~0.9 op EN, HERKALIBREER op NL) = AI",
            }
        except Exception as e:
            uit["binoculars"] = {"fout": str(e)}

    print(json.dumps(uit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
