"""Russian city dictionary and extraction helpers.

Maps canonical city names to their declension aliases, Avito URL slug and
HeadHunter area ID. Used to recover a city directly from free user text (so the
bot never silently falls back to Moscow) and to build per-city search requests.
"""

import re
from typing import Any, Optional

# Canonical (lowercase) city -> inflection-tolerant aliases, matched at a word
# start so "иркутск" also matches "в Иркутске" and "Иркутска".
CITY_ALIASES: dict[str, tuple[str, ...]] = {
    "москва": ("москв", "moscow"),
    "санкт-петербург": (
        "санкт-петербург",
        "петербург",
        "спб",
        "питер",
        "saint petersburg",
    ),
    "новосибирск": ("новосибирск",),
    "екатеринбург": ("екатеринбург",),
    "казань": ("казан",),
    "нижний новгород": ("нижний новгород",),
    "челябинск": ("челябинск",),
    "самара": ("самар",),
    "омск": ("омск",),
    "ростов-на-дону": ("ростов-на-дону", "ростов"),
    "уфа": ("уфа", "уфе", "уфы"),
    "красноярск": ("красноярск",),
    "воронеж": ("воронеж",),
    "пермь": ("перм",),
    "волгоград": ("волгоград",),
    "краснодар": ("краснодар",),
    "саратов": ("саратов",),
    "тюмень": ("тюмен",),
    "иркутск": ("иркутск",),
    "хабаровск": ("хабаровск",),
    "владивосток": ("владивосток",),
    "ярославль": ("ярославл",),
    "томск": ("томск",),
    "кемерово": ("кемеров",),
    "рязань": ("рязан",),
    "астрахань": ("астрахан",),
    "пенза": ("пенз",),
    "липецк": ("липецк",),
    "киров": ("киров",),
    "тула": ("тула", "туле", "тулы"),
    "калининград": ("калининград",),
    "курск": ("курск",),
    "сочи": ("сочи",),
    "ставрополь": ("ставропол",),
    "улан-удэ": ("улан-удэ",),
    "тверь": ("тверь", "твери"),
    "брянск": ("брянск",),
    "белгород": ("белгород",),
    "сургут": ("сургут",),
    "архангельск": ("архангельск",),
    "калуга": ("калуг",),
    "смоленск": ("смоленск",),
    "курган": ("курган",),
    "мурманск": ("мурманск",),
    "тамбов": ("тамбов",),
    "петрозаводск": ("петрозаводск",),
    "кострома": ("костром",),
    "севастополь": ("севастопол",),
    "симферополь": ("симферопол",),
    "якутск": ("якутск",),
    "махачкала": ("махачкал",),
    "иваново": ("иваново",),
    "тольятти": ("тольятти",),
    "барнаул": ("барнаул",),
    "ульяновск": ("ульяновск",),
    "ижевск": ("ижевск",),
    "чебоксары": ("чебоксар",),
    "череповец": ("череповец",),
    "подольск": ("подольск",),
    "чита": ("чита", "чите", "читу"),
    "новокузнецк": ("новокузнецк",),
    "магнитогорск": ("магнитогорск",),
}

# Canonical city -> Avito URL slug (only cities whose slug is known).
CITY_SLUGS: dict[str, str] = {
    "москва": "moskva",
    "санкт-петербург": "sankt-peterburg",
    "екатеринбург": "ekaterinburg",
    "новосибирск": "novosibirsk",
    "иркутск": "irkutsk",
    "казань": "kazan",
    "нижний новгород": "nizhniy_novgorod",
    "челябинск": "chelyabinsk",
    "самара": "samara",
    "омск": "omsk",
    "ростов-на-дону": "rostov-na-donu",
    "уфа": "ufa",
    "красноярск": "krasnoyarsk",
    "воронеж": "voronezh",
    "пермь": "perm",
    "волгоград": "volgograd",
    "краснодар": "krasnodar",
}

# Canonical city -> HeadHunter area ID (fast path; unknown cities are resolved
# dynamically via api.hh.ru/suggests/areas).
CITY_AREA_IDS: dict[str, int] = {
    "москва": 1,
    "санкт-петербург": 2,
    "екатеринбург": 3,
    "новосибирск": 4,
    "иркутск": 35,
    "казань": 88,
    "нижний новгород": 66,
    "челябинск": 104,
    "самара": 78,
    "омск": 68,
    "ростов-на-дону": 76,
    "уфа": 99,
    "красноярск": 54,
    "воронеж": 26,
    "пермь": 72,
    "волгоград": 24,
    "краснодар": 53,
}

# Avito slug used when no city is known -> search across all of Russia.
ALL_RUSSIA_SLUG = "rossiya"

# (alias, canonical) pairs sorted longest-first so multi-word names win.
_ALIAS_INDEX: list[tuple[str, str]] = sorted(
    (
        (alias, canonical)
        for canonical, aliases in CITY_ALIASES.items()
        for alias in aliases
    ),
    key=lambda pair: len(pair[0]),
    reverse=True,
)


def _normalize(text: str) -> str:
    """Lowercase, replace ``ё`` with ``е`` and trim."""
    return text.strip().lower().replace("ё", "е")


def _canonical(city: str) -> str:
    """Resolve any known city name/alias to its canonical form."""
    normalized = _normalize(city)
    if normalized in CITY_ALIASES:
        return normalized
    for canonical, aliases in CITY_ALIASES.items():
        if normalized in aliases:
            return canonical
    return normalized


def extract_city(text: str) -> Optional[str]:
    """Return the canonical city mentioned in ``text`` (or None)."""
    if not text:
        return None
    lowered = _normalize(text)
    for alias, canonical in _ALIAS_INDEX:
        if re.search(r"\b" + re.escape(alias), lowered):
            return canonical
    return None


def recover_city(filters: dict[str, Any]) -> Optional[str]:
    """Return the search city, extracting it from the request text if needed.

    Prefers an explicit ``city`` filter; otherwise scans the raw request text and
    keyword fields for a known Russian city so a missing/empty city never
    silently degrades to Moscow.
    """
    explicit = (filters.get("city") or "").strip()
    if explicit:
        return _canonical(explicit)

    parts: list[Any] = [filters.get("raw_text")]
    parts.extend(filters.get("keywords") or [])
    parts.extend(filters.get("keywords_list") or [])
    parts.extend(filters.get("must_have") or [])
    blob = " ".join(str(p) for p in parts if p)
    return extract_city(blob)


def city_slug(city: Optional[str]) -> Optional[str]:
    """Return the Avito URL slug for a city, or None if unknown."""
    if not city:
        return None
    return CITY_SLUGS.get(_canonical(city))


def city_area(city: Optional[str]) -> Optional[int]:
    """Return the HeadHunter area ID for a city, or None if unknown."""
    if not city:
        return None
    return CITY_AREA_IDS.get(_canonical(city))
