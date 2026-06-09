# /detecteer

Schat in of een Nederlandse (of Engelse) tekst als AI-geschreven leest, en hoe
een detector zoals Turnitin hem waarschijnlijk behandelt. Bedoeld als zelfcheck
voor je eigen werk, niet om anderen te beschuldigen.

Deze skill is de inverse van een humanizer: elk patroon dat een humanizer
wegpoetst, telt hier als detectie-feature.

> Open source onder de MIT-licentie. Bedoeld voor zelfcheck en onderzoek naar
> AI-tekstdetectie in het Nederlands, uitdrukkelijk niet om iemand te
> beschuldigen. Lees eerst de sectie **Grenzen** onderaan.

## Wat zit erin

| Bestand | Wat het doet | Dependencies |
|---------|--------------|--------------|
| `SKILL.md` | Orchestrator: draait de engines, voegt de kwalitatieve laag en de Turnitin-inschatting toe, levert het rapport. | geen |
| `detect_stats.py` | Meetbare laag: normalisatie/evasie, burstiness, NL+EN marker-lexicon, de 29 humanizer-patronen, hedging, MTLD, heuristische `ai_index`. | alleen Python stdlib |
| `detect_perplexity.py` | Model-laag: perplexity, mean log-prob, log-rank, LRR, GLTR-buckets, per-zin-burstiness, optioneel Binoculars. | `transformers` + een NL causaal model |
| `calibrate.py` | Traint een logistische regressie over de subscores op mappen met bekende mens- en AI-teksten; schrijft `config.json`. | alleen Python stdlib |
| `config.example.json` | Voorbeeld van het kalibratie-formaat. | n.v.t. |
| `canary/` | Voorbeeldteksten (een AI-achtige en een menselijke) als sanity-check. | n.v.t. |

## Installeren

De meetbare laag draait op kale Python 3 (alleen de standaardbibliotheek), dus
voor de basis hoef je niets te installeren:

```bash
git clone https://github.com/David2085/ai-detector-nl.git
cd ai-detector-nl
python3 detect_stats.py canary/voorbeeld-ai.md
```

Wil je het als Claude Code-skill gebruiken (de `/detecteer`-orchestrator met de
kwalitatieve laag erbij), kopieer of symlink de map naar je skills-directory
onder de naam `detecteer`:

```bash
ln -s "$(pwd)" ~/.claude/skills/detecteer
```

De optionele model-laag (perplexity, GLTR, Binoculars) vraagt een Python-venv
met `transformers` en `torch`; zie **De drie lagen, stap 2**.

## Gebruik

Via Claude Code (als skill geïnstalleerd):

```
/detecteer ~/pad/naar/concept.md
```

of inline: "check deze tekst op AI" / "zou Turnitin dit flaggen".

Direct vanaf de command line, vanuit de repo-map (alleen de meetbare laag):

```bash
python3 detect_stats.py concept.md
python3 detect_stats.py --text "losse tekst"
cat concept.md | python3 detect_stats.py -
```

## De drie lagen

1. **Meetbaar (altijd aan).** Telt wat je objectief kunt tellen: de marker-
   vocabulaire, de 29 patronen, zinslengte-variatie (burstiness), hedging,
   structurele tics (em-dash, markdown, emoji, krullen, triaden) en evasie
   (zero-width/homoglyph-tekens). Levert een `ai_index` van 0 tot 100.
2. **Model (optioneel, AL INGESTELD).** Berekent de echte statistische
   vingerafdruk: perplexity, log-rank, LRR, GLTR rank-buckets en per-zin-
   perplexity, met een Nederlands taalmodel. Draait in een geisoleerde venv
   (`.venv-deep`, Python 3.13, `transformers` + `torch`) die naast deze skill
   staat. Het model `GroNLP/gpt2-small-dutch` wordt bij de eerste run gedownload.
   ```bash
   .venv-deep/bin/python detect_perplexity.py concept.md
   ```
   Opbouwen (eenmalig, vanuit de repo-map):
   ```bash
   uv venv .venv-deep --python 3.13
   uv pip install --python .venv-deep/bin/python transformers torch
   ```
   De engine doet een sliding-window over de hele tekst, dus ook lange
   documenten worden representatief gescoord (niet alleen de eerste 512 tokens).
   Sterkere modellen: `GroNLP/gpt2-medium-dutch`, `BramVanroy/fietje-2`,
   `Rijgersberg/GEITje-7B`. Voor de Binoculars-ratio geef je een tweede model
   met dezelfde tokenizer:
   ```bash
   .venv-deep/bin/python detect_perplexity.py concept.md \
     --model BramVanroy/fietje-2 --performer BramVanroy/fietje-2-instruct
   ```
   Let op: `gpt2-small-dutch` is klein, dus absolute perplexity-waarden zijn laag
   en gecomprimeerd. Gebruik de getallen vergelijkend (sectie tegen sectie binnen
   een run), niet als absolute drempel. Formeel rapportproza is sowieso laag-
   perplexity; lees lage perplexity dus als zwak signaal, niet als bewijs.
3. **Kwalitatief (de agent).** Claude leest de tekst, herkent de patronen ook in
   varianten die de regex mist, beoordeelt de stem, en kiest de te markeren
   passages. Plus de Turnitin-inschatting.

## Trainen, evalueren en verbeteren

De `ai_index` scheidt AI-achtige van platte menselijke tekst duidelijk, maar de
absolute drempels zijn ongekalibreerd. Met gelabelde NL-teksten train je hem af
en meet je de kwaliteit. De data zet je in `training_data/` (zie de README daar);
deze ronde zijn de mappen leeg geleverd.

De lus:

```bash
# (optioneel) de sterkere model-features cachen
.venv-deep/bin/python model_features.py training_data/human training_data/ai_generated

# 1. trainen met eerlijke held-out-schatting (k-fold cross-validatie)
python3 calibrate.py --human training_data/human --ai training_data/ai_generated --cv 5 --doel-fpr 0.05
#    voeg --include-model-features toe om perplexity/GLTR/Binoculars mee te wegen
#    (schrijft dan config_research.json i.p.v. het live config.json)

# 2. cijfers op een aparte test-set: confusion matrix, AUROC, TPR@vaste-FPR
python3 evaluate.py --human training_data/test/human --ai training_data/test/ai_generated

# 3. fouten zichtbaar maken: welke teksten/features zaten verkeerd
python3 analyse_fouten.py --human training_data/test/human --ai training_data/test/ai_generated

# 4. pas het lexicon/de patronen/de weging boven in detect_stats.py aan, of voeg
#    data toe, en draai opnieuw vanaf stap 1. Vergelijk de cijfers.
```

`calibrate.py` schrijft `config.json` met een drempel op een vaste lage
false-positive-rate (default 5%). Daarna toont `detect_stats.py` een
gekalibreerde kans in het `kalibratie`-veld. `calibrate.py` rapporteert de
held-out-cijfers (niet de train-cijfers) plus de feature-gewichten, zodat je ziet
welke signalen tellen en of hij overfit.

**Belangrijk:** stop in de mens-map bewust ook eenvoudige en non-native NL-
teksten. Anders kalibreer je de bekende bias tegen die schrijvers er niet uit en
krijg je false positives op precies de groep die het meest geraakt wordt.

### Eigen AI-data genereren

```bash
.venv-deep/bin/python genereer_ai_data.py --n 40
```

Genereert NL-tekst met het lokale model en schrijft die naar
`training_data/ai_generated/`. Vul aan met echte ChatGPT/Claude/Gemini-output en
gehumaniseerde varianten voor realisme.

### Snelle sanity-check

De `canary/`-set is de snelste regressietest: de AI-achtige tekst hoort hoog te
scoren, de menselijke laag. Loopt de scheiding terug na een aanpassing aan het
lexicon of de patronen, dan is er iets stuk.

```bash
python3 detect_stats.py canary/voorbeeld-ai.md   | grep -E 'ai_index|band'
python3 detect_stats.py canary/voorbeeld-mens.md | grep -E 'ai_index|band'
```

## Grenzen (uit het onderzoek)

* Geen enkele detector is betrouwbaar genoeg om als bewijs te dienen. OpenAI
  trok zijn eigen detector in (26% recall). Universiteiten schakelden Turnitin
  uit.
* Lage perplexity en lage diversiteit straffen non-native en eenvoudige
  schrijvers (tot 61% false positives op non-native Engels in Liang et al. 2023).
* Een simpele herschrijving of een humanizer breekt de oppervlaktesignalen.
* Onder ~300 woorden is elk oordeel onbetrouwbaar.
* Gememoriseerde of canonieke teksten (Grondwet, Bijbel, citaten) scoren vals
  als AI. De `canary/`-set en een whitelist vangen de bekende gevallen.
* Turnitin ondersteunt officieel alleen Engels, Spaans en Japans, niet
  Nederlands. De Turnitin-inschatting is daarom een grove indicatie.

Behandel de uitkomst altijd als waarschijnlijkheid met marge, nooit als verdict.
