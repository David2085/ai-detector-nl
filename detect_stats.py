#!/usr/bin/env python3
"""
detect_stats.py - meetbare AI-detectiesignalen voor Nederlandse (en Engelse) tekst.

Pure Python standaardbibliotheek: geen pip-install nodig. Draait overal direct.
Berekent de signalen die je objectief kunt tellen (de families B en C uit het
onderzoek: stylometrisch en lexicaal), plus de 29 humanizer-patronen als features.
De model-gebaseerde signalen (perplexity, log-rank, GLTR, Binoculars) zitten in
het aparte, optionele detect_perplexity.py.

Gebruik:
    python3 detect_stats.py pad/naar/tekst.md
    python3 detect_stats.py --text "losse tekst hier"
    cat tekst.txt | python3 detect_stats.py -

Uitvoer: JSON met meta, evasie, features, gevuurde patronen, verdachte zinnen,
een heuristische ai_index (0-100) met band, en flags. De ai_index is BEWUST
ongekalibreerd en mag nooit als bewijs gelden. Zie README.md.

Dit script is de meet-laag onder de /detecteer-skill. Het is de inverse van de
humanizer-skill: elk patroon dat de humanizer wegpoetst, telt het hier als
detectie-feature.
"""

import argparse
import json
import math
import os
import re
import statistics
import sys
import unicodedata

_CONFIG_PAD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.json")


def laad_config():
    """Optionele kalibratie-config (geschreven door calibrate.py). Geen = defaults."""
    try:
        with open(_CONFIG_PAD, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None

# --------------------------------------------------------------------------- #
#  LEXICONS EN PATRONEN
#  Vrij te bewerken. De NL-markers komen uit de humanizer-skill (29 patronen)
#  en uit NL-vakbronnen; de EN-markers uit de excess-vocabulary-studies
#  (Kobak et al. 2024) en Pangram.
# --------------------------------------------------------------------------- #

# Nederlandse AI-vocabulaire (humanizer patroon 7 + aanvulling). Per woord een
# gewicht: hoger = sterker AI-signaal. Worden als hele woorden gematcht.
NL_AI_WOORDEN = {
    "essentieel": 1.0, "cruciaal": 1.2, "wezenlijk": 1.3, "fundamenteel": 1.0,
    "in toenemende mate": 1.5, "gestoeld op": 1.6, "een rijk palet aan": 2.0,
    "onderstreept": 1.2, "onderstrepen": 1.2, "benadrukt": 0.8, "veelzijdig": 1.0,
    "robuust": 1.0, "naadloos": 1.8, "naadloze": 1.8, "zorgvuldig samengesteld": 1.8,
    "nauwgezet": 1.5, "baanbrekend": 1.5, "transformatief": 1.8, "holistisch": 1.6,
    "faciliteert": 1.3, "faciliteren": 1.2, "mogelijk maken": 0.7, "in lijn met": 0.8,
    "optimaal benutten": 1.3, "toegevoegde waarde": 0.9, "kernwaarde": 1.0,
    "hoeksteen": 1.8, "pijler": 1.4, "pijlers": 1.4, "fundament": 1.0,
    "scala": 1.5, "een scala aan": 1.8, "verheugd": 1.6, "state-of-the-art": 1.6,
    "track record": 1.2, "naar een hoger niveau tillen": 2.0,
    "in een wereld waar": 2.0, "in een tijdperk": 1.8, "ben je klaar om": 1.8,
    "graag laat ik weten": 1.2, "het is van belang om": 1.4,
    "het is van belang om op te merken": 1.8, "een diepgaande weerspiegeling van": 2.0,
    "diepgaande": 0.9, "weerspiegelt": 1.0, "weerspiegelen": 1.0,
    "een keerpunt": 1.2, "een bredere beweging": 1.6, "spelen een belangrijke rol": 0.8,
    "dynamisch": 0.6, "innovatief": 0.6, "divers": 0.5, "significant": 0.5,
    "aanzienlijk": 0.5, "veelbelovend": 0.9, "rooskleurig": 1.4,
    "spannende tijden": 1.6, "in het verschiet": 1.4,
}

# Engelse AI-vocabulaire (excess vocabulary, gewogen op stijging na ChatGPT).
EN_AI_WOORDEN = {
    "delve": 2.2, "delves": 2.2, "delving": 2.0, "intricate": 1.6, "meticulous": 1.6,
    "meticulously": 1.6, "commendable": 1.8, "underscore": 1.5, "underscores": 1.5,
    "showcasing": 1.7, "showcase": 1.0, "tapestry": 2.0, "realm": 1.4, "pivotal": 1.4,
    "testament": 1.4, "paramount": 1.4, "crucial": 0.8, "surpass": 1.2, "elevate": 1.2,
    "foster": 1.0, "fostering": 1.0, "navigate": 0.9, "navigating": 1.0,
    "landscape": 0.9, "resonate": 1.2, "resonates": 1.2, "compelling": 1.0,
    "unwavering": 1.6, "multifaceted": 1.6, "boast": 1.2, "boasts": 1.2,
    "garnered": 1.4, "moreover": 0.8, "furthermore": 0.8, "additionally": 0.6,
    "in conclusion": 1.0, "it is important to note": 1.4, "it's important to note": 1.4,
    "in today's fast-paced world": 2.0, "in the realm of": 1.6, "a testament to": 1.6,
}

# De 29 humanizer-patronen als detectie-features. Per patroon een lijst markers
# (regex, case-insensitief). Bij een match telt het patroon als 'gevuurd'.
HUMANIZER_PATRONEN = {
    1: ("Opgeklopte betekenis/erfenis", [
        r"vormt een wezenlijke schakel", r"een blijvend bewijs van", r"een rijke traditie van",
        r"onderstreept het belang van", r"weerspiegelt een bredere beweging",
        r"markeert een keerpunt", r"geeft uiting aan een diepgewortelde",
        r"vormt een hoeksteen van", r"draagt bij aan de ontwikkeling van",
        r"markeert een keerpunt in de evolutie",
    ]),
    2: ("Opgeklopte bekendheid", [
        r"is uitgebreid besproken in vakbladen", r"geniet brede erkenning",
        r"heeft landelijke aandacht gekregen", r"telt duizenden volgers",
        r"wordt regelmatig geciteerd door experts",
    ]),
    3: ("Oppervlakkige -end-analyses", [
        r",\s+\w*(?:end|erend)\s+(?:voor|aan|tot)\b",
        r"\b(?:onderstrepend|benadrukkend|weerspiegelend|bijdragend aan|zorgend voor|mogelijk makend|illustrerend|omvattend|bevorderend)\b",
    ]),
    4: ("Promotionele/reclame-taal", [
        r"een rijk palet aan", r"gelegen in het hart van", r"biedt een indrukwekkende",
        r"kenmerkt zich door een dynamische", r"ademt een sfeer van",
        r"vormt een unieke combinatie van", r"bruist van", r"een must voor",
        r"een ware ontdekking",
    ]),
    5: ("Vage attributies / weasel", [
        r"uit de literatuur blijkt", r"deskundigen wijzen erop", r"branche-experts geven aan",
        r"verschillende bronnen melden", r"het is algemeen bekend dat",
        r"gerenommeerde onderzoeken tonen aan",
    ]),
    6: ("Formulaïsche uitdagingen/toekomst", [
        r"ondanks deze uitdagingen", r"kent het project enkele uitdagingen",
        r"het is van belang dat de organisatie blijft inzetten op",
        r"met het oog op de toekomst", r"in een steeds veranderende omgeving",
    ]),
    7: ("Nederlandse AI-vocabulaire", [
        r"het is van belang om op te merken", r"een naadloze samenwerking",
        r"een cruciale pijler", r"een diepgaande weerspiegeling van", r"gestoeld op",
        r"een rijk palet aan", r"naar een hoger niveau tillen",
    ]),
    8: ("Kopula-vermijding", [
        r"\b(?:dient als|fungeert als|staat voor|belichaamt|vertegenwoordigt|kent een|telt een|beschikt over)\b",
    ]),
    9: ("Negatieve parallellismen", [
        r"niet alleen\b[^.]{0,80}\bmaar (?:ook )?",
        r"het gaat niet zozeer om\b", r"\bzonder gedoe\b", r"\bgeen verrassingen\b",
        r"\bzonder concessies\b",
    ]),
    10: ("Drieslag-dwang", [
        r"\b\w+,\s+\w+\s+en\s+\w+\.",  # losse drieslag eindigend op punt
    ]),
    12: ("Onechte reeksen (van X tot Y)", [
        r"\bvan\s+\w[\w\s]{0,30}\s+tot\s+\w[\w\s]{0,30},\s+van\s+",
        r"\bvan het koffieapparaat tot\b",
    ]),
    13: ("Lijdende vorm / onderwerploos", [
        r"\ber wordt\b[^.]{0,60}\b(?:uitgevoerd|geregeld|gewerkt|gekeken|verwerkt)\b",
        r"\bworden\b[^.]{0,40}\b(?:uitgevoerd|verwerkt|gerealiseerd|gefaciliteerd)\b",
    ]),
    14: ("Em-dash-overgebruik", [r"—", r"\s--\s"]),
    18: ("Emoji-decoraties", [
        r"[\U0001F300-\U0001FAFF☀-➿✅❌✨\U0001F680]",
    ]),
    19: ("Krullende aanhalingstekens", [r"[‘’“”]"]),
    20: ("Chatbot-restjes", [
        r"\bNatuurlijk!", r"\bZeker!", r"\bGoede vraag!", r"\bHieronder vind je\b",
        r"\bHoop dat dit helpt", r"\bLaat me weten of\b", r"\bWil je dat ik\b",
        r"\bAls je nog vragen hebt\b", r"\bCertainly[!,]", r"\bI'd be happy to\b",
        r"\bI hope this helps\b",
    ]),
    21: ("Kennis-cutoff-disclaimers", [
        r"voor zover bekend", r"op basis van beschikbare informatie",
        r"de gegevens uit recente bronnen", r"hoewel specifieke details ontbreken",
        r"tot op heden gepubliceerde data", r"as an ai\b", r"as of my last",
    ]),
    22: ("Sycofantische toon", [
        r"\bGoede vraag!", r"je hebt helemaal gelijk", r"een uitstekend punt",
        r"\bgreat question\b", r"you're absolutely right",
    ]),
    23: ("Vulzinnen", [
        r"om dit doel te bereiken", r"vanwege het feit dat", r"op dit moment in de tijd",
        r"in het geval dat", r"heeft de mogelijkheid om", r"in de context van de huidige situatie",
        r"met betrekking tot dit onderwerp",
    ]),
    24: ("Slaan om de hete brij", [
        r"zou (?:mogelijk )?gesteld kunnen worden dat",
        r"wellicht enige invloed zou kunnen hebben", r"in sommige gevallen wellicht",
    ]),
    25: ("Generieke positieve afsluiting", [
        r"de toekomst ziet er rooskleurig uit", r"spannende tijden liggen in het verschiet",
        r"samen gaan we deze uitdaging tegemoet", r"ziet er veelbelovend uit voor de toekomst",
    ]),
    26: ("Anglicistische koppeltekens", [
        r"\bmulti-disciplinair", r"\bdata-gedreven\b", r"\bklant-gericht",
        r"\bend-to-end\b", r"\bstate-of-the-art\b",
    ]),
    27: ("Persuasieve autoriteits-trucs", [
        r"waar het werkelijk om gaat", r"\bin de kern\b", r"\bin essentie\b",
        r"fundamenteel gezien", r"wat hier eigenlijk speelt", r"de echte vraag is",
        r"de werkelijke kwestie is",
    ]),
    28: ("Wegwijzers/aankondigingen", [
        r"laten we eens kijken naar", r"in dit hoofdstuk bespreek ik", r"hieronder volgt",
        r"\bAllereerst\b", r"vervolgens behandel ik", r"\bTot slot\b",
        r"\blet's (?:take a )?look at\b",
    ]),
}

# Hedge-markers (overmatig nuanceren) - patroon 24 + algemeen.
HEDGES = [
    r"\bzou kunnen\b", r"\bwellicht\b", r"\bmogelijk\b", r"\bin sommige gevallen\b",
    r"\bnaar verwachting\b", r"\bin zekere mate\b", r"\benigszins\b", r"\blijkt te\b",
    r"\bzou kunnen suggereren\b", r"\bover het algemeen\b", r"\bdoorgaans\b",
    r"\bmay\b", r"\bcould\b", r"\bmight\b", r"\bit seems\b", r"\bit appears\b",
    r"\bsuggests that\b",
]

# Transitiewoorden aan zinsbegin (overmatige connectoren).
TRANSITIES_NL = [
    "bovendien", "daarnaast", "tevens", "echter", "bijgevolg", "kortom", "allereerst",
    "vervolgens", "tot slot", "ten eerste", "ten tweede", "desalniettemin", "evenwel",
    "voorts", "tenslotte", "samenvattend", "al met al",
]
TRANSITIES_EN = [
    "moreover", "furthermore", "additionally", "however", "consequently", "ultimately",
    "in addition", "as a result", "in conclusion", "firstly", "secondly", "finally",
    "nevertheless", "therefore", "thus",
]

# Nederlandse functiewoorden (stylometrie, inhouds-onafhankelijk).
NL_FUNCTIEWOORDEN = set("""
de het een en of maar want dus van voor met op aan bij door naar uit over onder tussen
tegen tijdens binnen buiten zonder om te als dat die deze dit dan toch ook nog wel niet
geen is zijn was waren wordt worden werd is heeft hebben had hadden kan kunnen kon zou
zal zullen moet moeten mag mogen ik jij hij zij wij jullie men je ze we mijn jouw zijn
haar onze hun er hier daar waar wie wat hoe waarom welke zo meer minst zeer heel
""".split())

EN_FUNCTIEWOORDEN = set("""
the a an and or but of for with on at by to from in into over under between against during
that this these those is are was were be been being has have had do does did can could
would will shall must may might i you he she we they it my your his her our their there
""".split())

# Bekende canonieke teksten (canary): mogen NOOIT als AI scoren. Korte fingerprints.
CANARY_FINGERPRINTS = [
    "in den beginne schiep god", "wij het volk", "artikel 1 allen die zich",
    "we the people", "four score and seven years",
]

# Zero-width en exotische tekens (evasie).
ZERO_WIDTH = ["​", "‌", "‍", "﻿", "⁠", "­"]
EXOTISCH_UNICODE = re.compile(r"[←-⇿∀-⋿⨀-⫿]")


# --------------------------------------------------------------------------- #
#  HULPFUNCTIES
# --------------------------------------------------------------------------- #

def lees_input(args):
    if args.text is not None:
        return args.text
    if args.path == "-" or args.path is None:
        return sys.stdin.read()
    with open(args.path, "r", encoding="utf-8", errors="replace") as f:
        return f.read()


def split_zinnen(tekst):
    # Eenvoudige zinssegmentatie; goed genoeg voor NL-proza.
    stuk = re.sub(r"\s+", " ", tekst.strip())
    ruw = re.split(r"(?<=[.!?])\s+(?=[A-ZÀ-Þ\"'(])", stuk)
    return [z.strip() for z in ruw if len(z.strip()) > 1]


def woorden(tekst):
    return re.findall(r"[0-9A-Za-zÀ-ÿ]+(?:[-'][0-9A-Za-zÀ-ÿ]+)*", tekst)


def tel_regex(patroon, tekst):
    return len(re.findall(patroon, tekst, flags=re.IGNORECASE))


def tel_frase_woorden(lexicon, tekst):
    """Tel gewogen lexicon-hits; geeft (gewogen_score, hits_per_woord)."""
    laag = tekst.lower()
    totaal = 0.0
    hits = {}
    for frase, gewicht in lexicon.items():
        if " " in frase:
            n = laag.count(frase)
        else:
            n = len(re.findall(r"\b" + re.escape(frase) + r"\b", laag))
        if n:
            hits[frase] = n
            totaal += n * gewicht
    return totaal, hits


def mtld(tokens, drempel=0.72):
    """Measure of Textual Lexical Diversity (lengte-gecorrigeerd)."""
    if len(tokens) < 10:
        return None

    def doorloop(seq):
        factoren = 0.0
        types = set()
        teller = 0
        for tok in seq:
            teller += 1
            types.add(tok)
            ttr = len(types) / teller
            if ttr <= drempel:
                factoren += 1
                teller = 0
                types = set()
        if teller > 0:
            rest_ttr = len(types) / teller
            if (1 - drempel) != 0:
                factoren += (1 - rest_ttr) / (1 - drempel)
        return len(seq) / factoren if factoren else len(seq)

    low = [t.lower() for t in tokens]
    voor = doorloop(low)
    terug = doorloop(list(reversed(low)))
    return round((voor + terug) / 2, 1)


def gok_taal(tokens):
    low = [t.lower() for t in tokens]
    nl = sum(1 for t in low if t in NL_FUNCTIEWOORDEN)
    en = sum(1 for t in low if t in EN_FUNCTIEWOORDEN)
    return "nl" if nl >= en else "en"


def clamp01(x):
    return max(0.0, min(1.0, x))


# --------------------------------------------------------------------------- #
#  HOOFDANALYSE
# --------------------------------------------------------------------------- #

def analyseer(tekst):
    genorm = unicodedata.normalize("NFKC", tekst)
    zinnen = split_zinnen(tekst)
    toks = woorden(tekst)
    n_woorden = len(toks)
    n_zinnen = max(1, len(zinnen))
    per_1000 = (1000.0 / n_woorden) if n_woorden else 0.0
    taal = gok_taal(toks)

    # ---- Evasie / normalisatie ----
    zw = sum(tekst.count(z) for z in ZERO_WIDTH)
    exotisch = len(EXOTISCH_UNICODE.findall(tekst))
    # homoglyphs: Cyrillische/Griekse letters tussen Latijnse woorden
    homoglyph = len(re.findall(r"[Ѐ-ӿͰ-Ͽ]", tekst))
    evasie = {
        "zero_width_chars": zw,
        "exotische_unicode": exotisch,
        "homoglyphs": homoglyph,
        "verdacht": bool(zw or homoglyph),
    }

    # ---- Burstiness (zinslengte) ----
    lengtes = [len(woorden(z)) for z in zinnen] or [0]
    gem_len = statistics.mean(lengtes)
    sd_len = statistics.pstdev(lengtes) if len(lengtes) > 1 else 0.0
    cv_len = (sd_len / gem_len) if gem_len else 0.0
    burst = {
        "gem_zinslengte": round(gem_len, 1),
        "stdev_zinslengte": round(sd_len, 1),
        "variatiecoefficient": round(cv_len, 3),
        "bereik": [min(lengtes), max(lengtes)],
        "interpretatie": "laag/uniform (AI-richting)" if cv_len < 0.5 else "menselijke spreiding",
    }

    # ---- Lexicon ----
    nl_score, nl_hits = tel_frase_woorden(NL_AI_WOORDEN, tekst)
    en_score, en_hits = tel_frase_woorden(EN_AI_WOORDEN, tekst)
    lexicon = {
        "nl_marker_gewicht": round(nl_score, 1),
        "nl_markers_per_1000w": round(nl_score * per_1000, 2),
        "nl_hits": dict(sorted(nl_hits.items(), key=lambda kv: -kv[1])[:15]),
        "en_marker_gewicht": round(en_score, 1),
        "en_markers_per_1000w": round(en_score * per_1000, 2),
        "en_hits": dict(sorted(en_hits.items(), key=lambda kv: -kv[1])[:15]),
    }

    # ---- 29 patronen ----
    patronen_gevuurd = []
    for nr, (naam, regexen) in sorted(HUMANIZER_PATRONEN.items()):
        n = sum(tel_regex(rx, tekst) for rx in regexen)
        if n:
            patronen_gevuurd.append({"patroon": nr, "naam": naam, "hits": n})
    patroon_dekking = len(patronen_gevuurd)

    # ---- Structurele markers ----
    em_dash = tekst.count("—") + len(re.findall(r"\s--\s", tekst))
    markdown_bold = len(re.findall(r"\*\*[^*\n]{1,60}\*\*", tekst))
    md_headers = len(re.findall(r"(?m)^#{1,6}\s", tekst))
    bullets = len(re.findall(r"(?m)^\s*[-*•]\s", tekst))
    curly = len(re.findall(r"[‘’“”]", tekst))
    emoji = len(re.findall(r"[\U0001F300-\U0001FAFF☀-➿✅❌✨]", tekst))
    triaden = len(re.findall(r"\b[\wÀ-ÿ]+,\s+[\wÀ-ÿ]+\s+en\s+[\wÀ-ÿ]+\b", tekst))
    niet_alleen = tel_regex(r"niet alleen\b[^.]{0,80}\bmaar", tekst)
    structureel = {
        "em_dash": em_dash,
        "markdown_bold": markdown_bold,
        "markdown_headers": md_headers,
        "bullets": bullets,
        "krullende_quotes": curly,
        "emoji": emoji,
        "triaden": triaden,
        "niet_alleen_maar": niet_alleen,
    }

    # ---- Hedging + transitie + chatbot ----
    hedge_n = sum(tel_regex(rx, tekst) for rx in HEDGES)
    trans = TRANSITIES_NL if taal == "nl" else TRANSITIES_EN
    zin_start_trans = sum(
        1 for z in zinnen if z.split() and z.split()[0].lower().strip(",.:;") in trans
    )
    trans_frac = zin_start_trans / n_zinnen
    chatbot = sum(tel_regex(rx, tekst) for rx in HUMANIZER_PATRONEN[20][1])
    pragmatiek = {
        "hedges": hedge_n,
        "hedges_per_1000w": round(hedge_n * per_1000, 2),
        "transitie_zinstart_fractie": round(trans_frac, 3),
        "chatbot_restjes": chatbot,
    }

    # ---- Diversiteit ----
    types = len({t.lower() for t in toks})
    ttr = (types / n_woorden) if n_woorden else 0.0
    diversiteit = {
        "type_token_ratio": round(ttr, 3),
        "mtld": mtld(toks),
        "let_op": "lexicale diversiteit is dubbelzinnig en bias-gevoelig; ondersteunend",
    }

    # ---- Verdachte zinnen (top markerdichtheid) ----
    def zin_score(z):
        s = 0.0
        s += tel_frase_woorden(NL_AI_WOORDEN, z)[0]
        s += tel_frase_woorden(EN_AI_WOORDEN, z)[0]
        for _, (_, rx) in HUMANIZER_PATRONEN.items():
            s += 0.7 * sum(tel_regex(r, z) for r in rx)
        return s
    gescoord = sorted(((zin_score(z), z) for z in zinnen), key=lambda kv: -kv[0])
    verdachte = [{"score": round(s, 1), "zin": z[:300]} for s, z in gescoord[:5] if s > 0]

    # ---- Canary-check ----
    laag = tekst.lower()
    canary = any(fp in laag for fp in CANARY_FINGERPRINTS)

    # ---- Heuristische ai_index (0-100), BEWUST ONGEKALIBREERD ----
    sub = {
        "lexicon_nl": clamp01(lexicon["nl_markers_per_1000w"] / 12.0),
        "lexicon_en": clamp01(lexicon["en_markers_per_1000w"] / 12.0),
        "patroon_dekking": clamp01(patroon_dekking / 10.0),
        "burstiness": clamp01((0.6 - cv_len) / 0.6) if n_zinnen >= 4 else 0.0,
        "structureel": clamp01((em_dash + markdown_bold * 0.5 + emoji * 1.5 +
                                curly * 0.5 + triaden * 0.4) * per_1000 / 8.0),
        "hedging": clamp01(pragmatiek["hedges_per_1000w"] / 15.0),
        "transitie": clamp01(trans_frac / 0.25),
        "chatbot": clamp01(chatbot / 1.0),
    }
    gewichten = {
        "lexicon_nl": 0.20 if taal == "nl" else 0.05,
        "lexicon_en": 0.05 if taal == "nl" else 0.20,
        "patroon_dekking": 0.22,
        "burstiness": 0.13,
        "structureel": 0.15,
        "hedging": 0.10,
        "transitie": 0.08,
        "chatbot": 0.07,
    }
    ai_index = round(100 * sum(sub[k] * gewichten[k] for k in sub), 1)

    if ai_index < 20:
        band = "laag (eerder menselijk)"
    elif ai_index < 45:
        band = "verhoogd (gemengde signalen)"
    elif ai_index < 70:
        band = "hoog (AI-richting)"
    else:
        band = "sterk (sterke AI-richting)"

    # ---- Optionele gekalibreerde kans (logistische regressie over subscores) ----
    kalibratie = None
    cfg = laad_config()
    if cfg and isinstance(cfg.get("logreg"), dict):
        lr = cfg["logreg"]
        z = float(lr.get("bias", 0.0))
        for k, w in lr.get("weights", {}).items():
            z += float(w) * sub.get(k, 0.0)
        kans = 1.0 / (1.0 + math.exp(-z))
        drempel = float(cfg.get("drempel", 0.5))
        kalibratie = {
            "kans_ai": round(kans, 3),
            "drempel": drempel,
            "boven_drempel": kans >= drempel,
            "gekalibreerd_op": cfg.get("meta", {}),
        }

    # ---- Flags ----
    flags = []
    if n_woorden < 300:
        flags.append("ONVOLDOENDE TEKST (<300 woorden): score onbetrouwbaar, geen hard oordeel")
    if evasie["verdacht"]:
        flags.append("EVASIE: zero-width/homoglyph-tekens gevonden, mogelijk bewust ontwijken")
    if canary:
        flags.append("CANARY: lijkt een bekende canonieke menselijke tekst (whitelist)")
    if cv_len < 0.5 and ttr < 0.45:
        flags.append("BIAS-RISICO: lage variatie + lage diversiteit kan ook non-native/eenvoudige mens zijn")

    return {
        "meta": {
            "woorden": n_woorden,
            "zinnen": len(zinnen),
            "taal_gok": taal,
            "nfkc_genormaliseerd_verschilt": genorm != tekst,
        },
        "evasie": evasie,
        "burstiness": burst,
        "lexicon": lexicon,
        "patronen_gevuurd": patronen_gevuurd,
        "patroon_dekking": patroon_dekking,
        "structureel": structureel,
        "pragmatiek": pragmatiek,
        "diversiteit": diversiteit,
        "verdachte_zinnen": verdachte,
        "subscores": {k: round(v, 3) for k, v in sub.items()},
        "ai_index": ai_index,
        "band": band,
        "kalibratie": kalibratie,
        "flags": flags,
        "disclaimer": (
            "ai_index is een ONGEKALIBREERDE heuristiek en GEEN bewijs. Lage perplexity/"
            "diversiteit straft non-native en eenvoudige schrijvers. Paraphrasing/humanizers "
            "breken oppervlaktesignalen. Gebruik dit als indicatie, nooit als beschuldiging. "
            "Voor de model-laag (perplexity, log-rank, Binoculars): zie detect_perplexity.py."
        ),
    }


def main():
    ap = argparse.ArgumentParser(description="Meetbare AI-detectiesignalen (stdlib).")
    ap.add_argument("path", nargs="?", help="pad naar tekstbestand, of - voor stdin")
    ap.add_argument("--text", help="losse tekst in plaats van een bestand")
    ap.add_argument("--compact", action="store_true", help="compacte JSON")
    args = ap.parse_args()
    if args.path is None and args.text is None:
        ap.error("geef een bestandspad, --text of - (stdin)")
    tekst = lees_input(args)
    resultaat = analyseer(tekst)
    indent = None if args.compact else 2
    print(json.dumps(resultaat, ensure_ascii=False, indent=indent))


if __name__ == "__main__":
    main()
