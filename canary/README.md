# canary

Sanity- en regressie-teksten voor `/detecteer`.

* `voorbeeld-ai.md`: een bewust AI-achtige NL-tekst (vol markers). Hoort hoog te
  scoren.
* `voorbeeld-mens.md`: een platte, concrete NL-tekst in een sobere eigen stijl.
  Hoort laag te scoren.

Gebruik als snelle check dat de engine nog werkt en de twee duidelijk
gescheiden blijven:

```bash
python3 ../detect_stats.py voorbeeld-ai.md   | grep -E 'ai_index|band'
python3 ../detect_stats.py voorbeeld-mens.md | grep -E 'ai_index|band'
```

Voor een echte canary tegen false positives: voeg hier pre-2022 menselijke
teksten toe (oude scripties, een stuk uit de Grondwet of de Statenvertaling) en
controleer dat ze niet als AI scoren. Die teksten zitten vaak in de trainingsdata
van taalmodellen en lokken juist false positives uit; ze horen op de whitelist.

Voor kalibratie heb je grotere mappen nodig (tientallen mens- en AI-teksten).
Zie `../README.md` en `../calibrate.py`.
