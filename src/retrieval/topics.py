"""
src/retrieval/topics.py
-----------------------
The rice pests and diseases the assistant knows about, with the different
names people use for each one.

find_topics(text) returns every topic named in a piece of text.
  - At ingest it tags each chunk (stored as metadata "topics").
  - At query time it reads the question, so search can look at the
    chunks about that pest/disease first.

A generic name such as "planthopper" maps to all its specific topics.
The longest name wins, so "brown planthopper" only gives brown planthopper.
"""

import re
from typing import Dict, List

# topic -> names that mean this topic (lower case)
TOPICS: Dict[str, List[str]] = {
    # ── Fungal diseases ─────────────────────────────────────────
    "blast": ["blast", "neck blast", "leaf blast", "panicle blast", "pyricularia", "magnaporthe"],
    "brown spot": ["brown spot", "bipolaris", "helminthosporium", "cochliobolus"],
    "narrow brown leaf spot": ["narrow brown leaf spot", "cercospora"],
    "leaf scald": ["leaf scald", "microdochium"],
    "sheath blight": ["sheath blight", "rhizoctonia"],
    "sheath rot": ["sheath rot", "sarocladium"],
    "false smut": ["false smut", "ustilaginoidea"],
    "kernel smut": ["kernel smut", "tilletia"],
    "leaf smut": ["leaf smut", "entyloma"],
    "bakanae": ["bakanae", "foot rot"],
    "stem rot": ["stem rot", "sclerotium oryzae"],
    "udbatta": ["udbatta"],
    "downy mildew": ["downy mildew"],
    "grain discoloration": ["grain discoloration", "grain discolouration", "dirty panicle"],
    "seedling blight": ["seedling blight"],
    "red stripe": ["red stripe"],
    "stackburn": ["stackburn"],
    "eyespot": ["eyespot"],
    "aggregate sheath spot": ["aggregate sheath spot"],
    "sheath spot": ["sheath spot"],
    "sheath blotch": ["sheath blotch"],
    "sheath net-blotch": ["sheath net blotch"],
    "sheath brown rot": ["sheath brown rot"],
    "crown sheath rot": ["crown sheath rot"],
    "fusarium sheath rot": ["fusarium sheath rot"],
    "collar rot": ["collar rot"],
    "seedling rot": ["seedling rot"],
    "seed rot": ["seed rot"],
    "black kernel": ["black kernel"],
    "glume blight": ["glume blight"],
    "red blotch": ["red blotch"],
    "speckled blotch": ["speckled blotch"],
    "minute leaf and grain spot": ["minute leaf and grain spot"],
    "scab": ["scab"],
    "ear blight": ["ear blight"],
    # ── Bacterial diseases ──────────────────────────────────────
    "bacterial blight": ["bacterial blight", "bacterial leaf blight", "blb", "kresek", "xanthomonas oryzae pv. oryzae"],
    "bacterial leaf streak": ["bacterial leaf streak", "xanthomonas oryzae pv. oryzicola"],
    "bacterial grain rot": ["grain rot", "burkholderia glumae", "glumae"],
    "bacterial palea browning": ["palea browning", "pantoea ananatis", "ananatis"],
    "bacterial sheath rot": ["bacterial sheath rot"],
    "stem necrosis": ["stem necrosis"],
    # ── Virus and phytoplasma diseases ──────────────────────────
    "tungro": ["tungro", "rtbv", "rtsv"],
    "grassy stunt": ["grassy stunt"],
    "ragged stunt": ["ragged stunt"],
    "yellow dwarf": ["yellow dwarf"],
    "orange leaf": ["orange leaf"],
    "hoja blanca": ["hoja blanca"],
    "gall dwarf": ["gall dwarf"],
    "black-streaked dwarf": ["black streaked dwarf"],
    "stripe virus": ["stripe virus"],
    # ── Nematodes ───────────────────────────────────────────────
    "root-knot nematode": ["root knot nematode", "root knot", "meloidogyne"],
    "white tip nematode": ["white tip nematode", "white tip", "aphelenchoides"],
    "ufra": ["ufra", "stem nematode", "ditylenchus"],
    "cyst nematode": ["cyst nematode", "heterodera"],
    "rice root nematode": ["rice root nematode", "hirschmanniella"],
    # ── Insect pests ────────────────────────────────────────────
    "brown planthopper": ["brown planthopper", "bph", "nilaparvata"],
    "whitebacked planthopper": ["white backed planthopper", "wbph", "sogatella"],
    "small brown planthopper": ["small brown planthopper", "sbph", "laodelphax"],
    "green leafhopper": ["green leafhopper", "glh", "nephotettix"],
    "zigzag leafhopper": ["zigzag leafhopper", "recilia"],
    "stem borer": ["stem borer", "stemborer", "yellow stem borer", "pink stem borer", "ysb",
                   "scirpophaga", "sesamia", "chilo", "dead heart", "white ear", "whitehead"],
    "leaf folder": ["leaf folder", "leaffolder", "leaf roller", "cnaphalocrocis"],
    "gall midge": ["gall midge", "orseolia", "silver shoot"],
    "rice hispa": ["hispa", "dicladispa"],
    "rice bug": ["rice bug", "gundhi bug", "earhead bug", "leptocorisa"],
    "caseworm": ["caseworm", "case worm", "nymphula"],
    "whorl maggot": ["whorl maggot", "hydrellia"],
    "thrips": ["thrips"],
    "armyworm": ["armyworm", "army worm", "mythimna", "spodoptera", "swarming caterpillar", "ear cutting caterpillar"],
    "cutworm": ["cutworm"],
    "black bug": ["black bug", "scotinophara"],
    "mealybug": ["mealybug", "mealy bug"],
    "root aphid": ["root aphid"],
    "root grub": ["root grub"],
    "termite": ["termite", "white ant"],
    "mole cricket": ["mole cricket"],
    "field cricket": ["field cricket"],
    "grasshopper": ["grasshopper", "locust"],
    "rice skipper": ["skipper"],
    "green semilooper": ["semilooper"],
    "greenhorned caterpillar": ["greenhorned caterpillar", "green horned caterpillar"],
    "panicle mite": ["panicle mite", "steneotarsonemus"],
    "green stinkbug": ["stinkbug", "stink bug", "nezara"],
    # ── Other pests ─────────────────────────────────────────────
    "ants": ["ant"],
    "rats": ["rat", "rodent"],
    "birds": ["bird"],
    "golden apple snail": ["snail", "pomacea"],
    "weeds": ["weed"],
}

# Generic names that cover several topics
GENERIC: Dict[str, List[str]] = {
    "planthopper": ["brown planthopper", "whitebacked planthopper", "small brown planthopper"],
    "leafhopper": ["green leafhopper", "zigzag leafhopper"],
    "nematode": ["root-knot nematode", "white tip nematode", "ufra", "cyst nematode", "rice root nematode"],
}


def _build():
    name_to_topics: Dict[str, List[str]] = {}
    for topic, names in TOPICS.items():
        for name in names:
            name_to_topics.setdefault(name, []).append(topic)
    for name, topics in GENERIC.items():
        name_to_topics.setdefault(name, []).extend(topics)

    # Longest names first, so "brown planthopper" is matched before "planthopper".
    # A space in a name also matches a hyphen or no space ("leaf folder", "leaf-folder", "leaffolder").
    # An optional "s" allows plurals (not "es": "rat" + "es" would match "rates").
    parts = []
    for name in sorted(name_to_topics, key=len, reverse=True):
        parts.append(r"[\s-]?".join(re.escape(word) for word in name.split()))
    pattern = re.compile(r"\b(" + "|".join(parts) + r")s?\b", re.IGNORECASE)

    lookup = {}
    for name, topics in name_to_topics.items():
        key = re.sub(r"[\s-]", "", name)
        lookup[key] = topics
    return pattern, lookup


_PATTERN, _LOOKUP = _build()


def find_topics(text: str) -> List[str]:
    """Return the topics named in the text (sorted, no duplicates)."""
    found = set()
    for match in _PATTERN.finditer(text):
        key = re.sub(r"[\s-]", "", match.group(1).lower())
        found.update(_LOOKUP.get(key, []))
    return sorted(found)
