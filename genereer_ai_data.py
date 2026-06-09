#!/usr/bin/env python3
"""
genereer_ai_data.py - reproduceerbare AI-kant voor de trainingsset.

Draait in de venv (.venv-deep). Leest HBO-stijl prompts uit prompts_hbo.txt,
genereert Nederlandse tekst met een lokaal model (default Fietje-2), en schrijft
elk resultaat als .txt naar training_data/ai_generated/. Geen API-kosten.

Gebruik:
    .venv-deep/bin/python genereer_ai_data.py --n 40
    .venv-deep/bin/python genereer_ai_data.py --n 20 --model BramVanroy/fietje-2 --max-new 350

Voor realisme: vul de AI-map ook aan met echte ChatGPT/Claude/Gemini-output
(losse .txt-bestanden) en gehumaniseerde varianten (via /humaniseer). Hoe diverser
de generatoren, hoe beter de detector generaliseert.
"""

import argparse
import os
import sys

SKILL = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(SKILL, "training_data", "ai_generated")


def main():
    ap = argparse.ArgumentParser(description="Genereer NL AI-tekst voor de trainingsset.")
    ap.add_argument("--n", type=int, default=20, help="aantal teksten")
    ap.add_argument("--model", default="BramVanroy/fietje-2")
    ap.add_argument("--prompts", default=os.path.join(SKILL, "prompts_hbo.txt"))
    ap.add_argument("--max-new", type=int, default=320)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--prefix", default="fietje")
    args = ap.parse_args()

    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except Exception as e:
        print(f"FOUT: draai dit met .venv-deep/bin/python (transformers/torch nodig). {e}")
        sys.exit(2)

    prompts = [r.strip() for r in open(args.prompts, encoding="utf-8") if r.strip()]
    if not prompts:
        print("Geen prompts gevonden.")
        return

    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"laden {args.model} op {dev}...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float16 if dev == "mps" else torch.float32).to(dev).eval()
    os.makedirs(args.out, exist_ok=True)

    geschreven = 0
    for i in range(args.n):
        prompt = prompts[i % len(prompts)]
        torch.manual_seed(1000 + i)
        ids = tok(prompt, return_tensors="pt").input_ids.to(dev)
        with torch.no_grad():
            uit = model.generate(
                ids, max_new_tokens=args.max_new, do_sample=True,
                temperature=0.9, top_p=0.95, repetition_penalty=1.15,
                pad_token_id=tok.eos_token_id)
        tekst = tok.decode(uit[0], skip_special_tokens=True).strip()
        pad = os.path.join(args.out, f"{args.prefix}-{i:03d}.txt")
        with open(pad, "w", encoding="utf-8") as f:
            f.write(tekst)
        geschreven += 1
        if (i + 1) % 5 == 0 or i + 1 == args.n:
            print(f"  {i+1}/{args.n}", flush=True)

    print(f"{geschreven} AI-teksten geschreven naar {args.out}")
    print("Tip: voeg ook echte ChatGPT/Claude/Gemini-output en gehumaniseerde varianten toe.")


if __name__ == "__main__":
    main()
