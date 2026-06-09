# training_data

Gelabelde Nederlandse teksten om de /detecteer-classifier te trainen en te
evalueren. Deze mappen worden leeg geleverd; jij vult ze.

## Mapstructuur

```
training_data/
├── human/            mensgeschreven NL-tekst (label 0)
├── ai_generated/     AI-gegenereerde NL-tekst (label 1)
├── test/
│   ├── human/        aparte hold-out mens (optioneel; anders doet --cv het werk)
│   └── ai_generated/ aparte hold-out AI
├── manifest.example.json   schema voor herkomst-metadata
└── .model_cache.json       (auto, door model_features.py; niet committen)
```

Bestanden: `.md` of `.txt`, minimaal ~50 woorden (liever 150+). Een bestand =
een sample.

## De mens-kant (de schaarse, belangrijke kant)

Gebruik ALLEEN zeker-menselijke tekst. Twee veilige bronnen:

1. **Pre-ChatGPT (voor november 2022) of met-de-hand getypt.** Recent eigen werk
   dat AI-ondersteund of gehumaniseerd is, hoort hier NIET.
2. **Publieke NL-bronnen:**
   - NL-scripties: scripties.uba.uva.nl, studenttheses.uu.nl, Radboud-repository.
     Het dichtst bij HBO-genre. Knip per scriptie een paar lopende-tekst-passages
     van 200 tot 600 woorden (geen voorblad, inhoudsopgave of bronnenlijst).
   - DBNL (dbnl.org): public-domain klassiekers, schone mensentekst als ijkpunt.
   - NL Wikipedia pre-2022: dump op archive.org/details/nlwiki-20210820.

Stop er bewust ook eenvoudige en non-native NL-tekst bij. Anders kalibreer je de
bekende bias tegen die schrijvers er niet uit en krijg je valse positieven op
precies die groep.

## De AI-kant (makkelijk, reproduceerbaar)

Draai de generator-helper met het al gedownloade NL-model:

```bash
# vanuit de repo-map
.venv-deep/bin/python genereer_ai_data.py --n 40
```

Dit leest `prompts_hbo.txt`, genereert NL-tekst en schrijft die naar
`ai_generated/`. Voeg voor realisme ook echte ChatGPT/Claude/Gemini-output toe
(plak losse antwoorden als `.txt`), en gehumaniseerde varianten.

## Daarna: de lus

```bash
# optioneel de sterkere model-features cachen
.venv-deep/bin/python model_features.py training_data/human training_data/ai_generated

python3 calibrate.py --human training_data/human --ai training_data/ai_generated --cv 5
python3 evaluate.py  --human training_data/test/human --ai training_data/test/ai_generated
python3 analyse_fouten.py --human training_data/test/human --ai training_data/test/ai_generated
```

Heb je geen aparte `test/`-map gevuld? Dan geeft `calibrate.py --cv 5` al een
eerlijke held-out-schatting; vul `test/` zodra je genoeg data hebt voor een
echte aparte evaluatie.

## Hoeveel data

Een handvol per klasse geeft indicatieve cijfers. Richt op tientallen per klasse
voor een bruikbare kalibratie, en honderden voor een serieuze. Houd de klassen
ongeveer in balans.
