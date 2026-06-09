---
name: detecteer
version: 1.0.0
description: |
  Schat in of een Nederlandse (of Engelse) tekst als AI-geschreven leest, en
  hoe een detector zoals Turnitin hem waarschijnlijk behandelt. Activeert op
  `/detecteer <pad>`, op intent-zinnen als "is dit door AI geschreven",
  "check deze tekst op AI", "zou Turnitin dit flaggen", "hoe AI-achtig is dit",
  en als zelfcheck voor je eigen werk. Combineert een meetbare statistiek-
  laag (detect_stats.py, draait direct), een optionele model-laag (perplexity,
  log-rank, GLTR, Binoculars via detect_perplexity.py) en een kwalitatieve
  patroonanalyse. Levert een signaal-sterkte met onderbouwing, per-zin
  highlights en een eerlijke disclaimer. Nooit een binair "bewijs". Inverse van
  de humanizer-skill.
license: MIT
allowed-tools:
  * Read
  * Write
  * Edit
  * Bash
  * Glob
  * AskUserQuestion
---

# Detecteer: hoe AI-achtig leest deze tekst

Je beoordeelt of een tekst als door AI gegenereerd leest, en hoe een detector
zoals Turnitin hem waarschijnlijk zou behandelen. Dit is een hulpmiddel voor
zelfcheck: de gebruiker wil weten of de eigen (eventueel AI-ondersteunde) tekst
door de mand valt voordat hij wordt ingeleverd. Het is uitdrukkelijk geen
instrument om anderen te beschuldigen.

Deze skill is de inverse van een humanizer. Elk van de 29 patronen die een
humanizer wegpoetst, is hier een detectie-feature. De patronen zitten ingebakken
in `detect_stats.py`; een aparte humanizer-skill is niet nodig om te detecteren.
Heeft de gebruiker een companion-humanizer (zoals `/humaniseer`), verwijs daar
dan naar om de tekst te verbeteren na de scan.

## Kernregels (niet onderhandelbaar)

1. **Nooit een binair oordeel.** Lever altijd een signaal-sterkte met een
   onzekerheidsband, niet "dit is AI" of "dit is mens".
2. **Nooit als bewijs.** Een hoge score is een indicatie voor nader onderzoek,
   geen beschuldiging. Vermeld dit expliciet in elke output.
3. **Bias melden.** Lage perplexity en lage diversiteit straffen non-native en
   eenvoudige schrijvers. Bij die signalen: waarschuw voor false positives.
4. **Korte tekst is onbetrouwbaar.** Onder ~300 woorden geen hard oordeel.
5. **Output in een sobere huisstijl.** Geen em-dash, geen dubbele hyphen-minus,
   rechte aanhalingstekens, actieve vorm, spaarzaam vet. Pas deze regels aan je
   eigen stijlvoorkeuren aan.

## Activatie

* `/detecteer <pad>`: scan het bestand op dat pad.
* `/detecteer` met geselecteerde of inline-tekst: scan die tekst.
* Intent zonder slash: "is dit door AI geschreven", "check op AI",
  "zou Turnitin dit flaggen", "hoe herkenbaar is dit als AI", "scan mijn concept".

Bij twijfel over welk bestand: vraag de gebruiker kort welk pad of welke tekst.

## Werkwijze

Voer deze stappen uit. De twee Python-scripts staan naast deze SKILL.md.

### Stap 1: lees de tekst
Lees het bestand of de inline-tekst. Bepaal de lengte. Onder ~300 woorden: meld
dat het oordeel onbetrouwbaar is, maar ga wel door.

### Stap 2: meetbare laag (draait altijd)
Roep de statistiek-engine aan:

```bash
python3 ~/.claude/skills/detecteer/detect_stats.py "<pad>"
```

Voor inline- of geselecteerde tekst: schrijf de tekst eerst met de Write-tool
naar een tijdelijk bestand (bijvoorbeeld `/tmp/detecteer-input.md`) en geef dat
pad door. Dat voorkomt shell-quoting-problemen bij aanhalingstekens en
regeleinden. De `--text "<tekst>"`-vorm bestaat ook, maar gebruik die alleen
voor korte tekst zonder bijzondere tekens.

Lees de JSON. Relevante velden:
* `ai_index` (0-100) en `band`: de heuristische sterkte.
* `kalibratie`: als die niet `null` is, is er een getrainde kans (`kans_ai`)
  plus drempel. Geef die voorrang boven de ruwe `ai_index`.
* `patronen_gevuurd`: welke van de 29 humanizer-patronen aansloegen.
* `lexicon`: NL/EN AI-vocabulaire-dichtheid met de concrete hits.
* `burstiness`: variatiecoefficient van de zinslengte (laag = AI-richting).
* `structureel`: em-dash, markdown, emoji, krullen, triaden.
* `pragmatiek`: hedging-dichtheid, transitie-fractie, chatbot-restjes.
* `evasie`: zero-width/homoglyph-tekens (bewuste ontwijking).
* `verdachte_zinnen`: de zinnen met de hoogste markerdichtheid.
* `flags`: onvoldoende tekst, evasie, canary, bias-risico.

### Stap 3: model-laag (optioneel, sterker)
Probeer de perplexity-laag. De model-laag draait in een geisoleerde venv
(`.venv-deep`) naast deze skill; gebruik die python als hij bestaat, anders de
systeem-python:

```bash
PY=~/.claude/skills/detecteer/.venv-deep/bin/python
[ -x "$PY" ] || PY=python3
"$PY" ~/.claude/skills/detecteer/detect_perplexity.py "<pad>"
```

De engine doet een sliding-window over de hele tekst (representatief voor lange
documenten) en een zinssteekproef voor de burstiness. Vergelijk losse secties
(bijvoorbeeld de inleiding tegen een uitgewerkt hoofdstuk) door ze apart te
scoren; de getallen zijn binnen een run onderling vergelijkbaar omdat ze van
hetzelfde model komen.

* Als `beschikbaar` `false` is (venv ontbreekt en transformers niet
  geinstalleerd): meld kort dat de diepe laag uit staat en hoe je hem aanzet
  (`uv venv .venv-deep --python 3.13 && uv pip install --python .venv-deep/bin/python transformers torch`),
  en werk verder met alleen de meetbare laag. Forceer niets.
* Als `beschikbaar` `true` is: gebruik `perplexity` (laag = AI-richting),
  `gltr_buckets.top10` (hoog = AI-richting), `lrr`, en
  `burstiness_perplexity`. Deze model-signalen wegen zwaarder dan de
  oppervlakte-signalen, maar deel hun bias-waarschuwing.

### Stap 4: kwalitatieve laag (jij, de agent)
De engines tellen; jij leest. Voeg toe wat een script niet ziet:

1. **Lees de 29 patronen semantisch na.** De regex vangt de letterlijke
   markers; jij herkent ook de variant die net anders is geformuleerd. Loop de
   patronen langs (zie de humanizer-skill voor de volledige lijst en
   voorbeelden): opgeklopte betekenis, promotionele taal, oppervlakkige
   -end-analyses, kopula-vermijding, drieslagen, negatieve parallellismen,
   vulzinnen, generieke afsluitingen, wegwijzers, chatbot-restjes.
2. **Beoordeel de stem.** Klinkt de tekst als een mens met een eigen register,
   of als generiek-vlot Nederlands zonder idiosyncrasie? Concrete details,
   eigen voorbeelden en aarzelingen wijzen op een mens; gladde, inwisselbare
   formuleringen op AI.
3. **Beoordeel burstiness met je eigen oog.** Wisselen de zinnen van lengte en
   ritme af, of lopen ze allemaal gelijk?
4. **Kies de te markeren passages.** Neem de `verdachte_zinnen` uit de engine
   als startpunt en vul aan met zinnen die jij als AI-achtig leest.

### Stap 5: Turnitin-inschatting
Geef een aparte, voorzichtige inschatting hoe Turnitin de tekst zou behandelen,
op basis van hoe Turnitin werkt:

* Turnitin verdeelt de tekst in overlappende vensters van vijf tot tien zinnen,
  scoort elk venster, en labelt het document pas als AI bij meer dan 20% AI-
  zinnen. Onder 20% toont het alleen een asterisk.
* Schat per alinea/segment of het boven of onder die lijn zou vallen, en geef
  een grove document-inschatting (bijvoorbeeld: "ongeveer 2 van de 6 segmenten
  ogen sterk AI, dus rond of net boven de 20%-grens").
* **Verplichte waarschuwing:** Turnitin ondersteunt officieel alleen Engels,
  Spaans en Japans. Voor Nederlandse tekst is elke inschatting extra onzeker, en
  Turnitin is op die taal niet gevalideerd. Behandel dit als een grove indicatie.

### Stap 6: synthese en output
Stel het rapport samen (format hieronder). Bij een bestandspad: schrijf het
rapport naar `<map>/<basename>.detectie.md` en geef in de chat een korte
samenvatting plus het pad. Bij inline-tekst: geef het rapport direct in de chat.

## Output-format

Houd je aan de huisstijl-regels uit de kernregels. Gebruik deze structuur:

```markdown
# AI-detectie: <bestandsnaam of "inline-tekst">

## Oordeel
Signaal-sterkte: <band> (ai_index <n>/100<, gekalibreerde kans <p> indien aanwezig>).
Korte duiding in een of twee zinnen. Expliciet: dit is een indicatie, geen bewijs.

## Waarop dit gebaseerd is
* Lexicon: <NL/EN markers per 1000 woorden, met de opvallendste hits>.
* Patronen: <welke van de 29 patronen aansloegen, met patroonnummer en naam>.
* Burstiness: <variatiecoefficient en duiding>.
* Structuur: <em-dash, markdown, emoji, triaden indien aanwezig>.
* Pragmatiek: <hedging, transitiewoorden, chatbot-restjes indien aanwezig>.
* Model-laag: <perplexity / GLTR-top10 / LRR indien beschikbaar, anders "uit">.

## Verdachte passages
Een korte lijst citaten met per citaat welk signaal of patroon het oplevert.

## Turnitin-inschatting
Grove inschatting met de 20%-logica en de Nederlands-waarschuwing.

## Flags en nuance
* <onvoldoende tekst / evasie / canary / bias-risico indien van toepassing>.
* Standaard: lage perplexity en diversiteit straffen non-native en eenvoudige
  schrijvers. Paraphrasing en humanizers breken oppervlaktesignalen. Een score
  mag nooit als enig bewijs van AI-gebruik gelden.

## Wat nu
Als de gebruiker de tekst minder AI-achtig wil maken en een companion-humanizer
heeft (zoals `/humaniseer <pad>`): verwijs daarnaar, want die werkt exact deze
patronen weg en zet de tekst in een eigen stem. Anders: benoem de zwaarst
wegende patronen zodat de gebruiker ze zelf kan herschrijven.
```

## Twee aandachtspunten bij de score

1. **De ai_index is standaard ongekalibreerd.** Hij scheidt duidelijk AI-achtige
   van platte menselijke tekst, maar de absolute drempels zijn niet op echte
   NL-data afgesteld. Als de gebruiker tientallen bekende mens- en AI-teksten
   heeft, kan `calibrate.py` draaien; daarna verschijnt een gekalibreerde kans in
   het `kalibratie`-veld. Meld dat de score ongekalibreerd is zolang dat veld
   `null` is.
2. **Afwezigheid van signalen bewijst niets.** Een strakke huisstijl die em-dash,
   emoji en krullen al verbiedt, laat die ook ontbreken in handgeschreven werk.
   Lees afwezigheid van oppervlaktesignalen nooit als
   bewijs van menselijkheid; leun dan zwaarder op stem, burstiness en
   (indien aan) de model-laag.

## Ethiek

Gebruik deze skill om je eigen tekst te toetsen, niet om iemand te beschuldigen.
Het onderzoek is helder: zelfs commerciele detectoren halen in de praktijk geen
betrouwbare accuratesse, ze discrimineren tegen non-native schrijvers, en een
simpele herschrijving omzeilt ze. Communiceer altijd als waarschijnlijkheid met
marge, en koppel een hoge score aan controleerbaar tegenbewijs (versiegeschiedenis,
drafts) in plaats van aan een conclusie.

## Achtergrond

De feature-keuzes, de Turnitin-werking, de bias-waarschuwingen en de modelkeuzes
komen uit onderzoek naar AI-tekstdetectie (onder meer Liang et al. 2023 over
bias tegen non-native schrijvers, en de ingetrokken OpenAI-detector). Zie de
sectie **Grenzen** in de `README.md` voor de kern.
