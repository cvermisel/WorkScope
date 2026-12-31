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

# Canonical city -> region/oblast/krai (for strict geographic filtering).
# Cities in the same region are considered local (suburbs allowed).
CITY_REGIONS: dict[str, str] = {
    "москва": "московская область",
    "санкт-петербург": "ленинградская область",
    "новосибирск": "новосибирская область",
    "екатеринбург": "свердловская область",
    "казань": "республика татарстан",
    "нижний новгород": "нижегородская область",
    "челябинск": "челябинская область",
    "самара": "самарская область",
    "омск": "омская область",
    "ростов-на-дону": "ростовская область",
    "уфа": "республика башкортостан",
    "красноярск": "красноярский край",
    "воронеж": "воронежская область",
    "пермь": "пермский край",
    "волгоград": "волгоградская область",
    "краснодар": "краснодарский край",
    "саратов": "саратовская область",
    "тюмень": "тюменская область",
    "иркутск": "иркутская область",
    "хабаровск": "хабаровский край",
    "владивосток": "приморский край",
    "ярославль": "ярославская область",
    "томск": "томская область",
    "кемерово": "кемеровская область",
    "рязань": "рязанская область",
    "астрахань": "астраханская область",
    "пенза": "пензенская область",
    "липецк": "липецкая область",
    "киров": "кировская область",
    "тула": "тульская область",
    "калининград": "калининградская область",
    "курск": "курская область",
    "сочи": "краснодарский край",
    "ставрополь": "ставропольский край",
    "улан-удэ": "республика бурятия",
    "тверь": "тверская область",
    "брянск": "брянская область",
    "белгород": "белгородская область",
    "сургут": "ханты-мансийский автономный округ",
    "архангельск": "архангельская область",
    "калуга": "калужская область",
    "смоленск": "смоленская область",
    "курган": "курганская область",
    "мурманск": "мурманская область",
    "тамбов": "тамбовская область",
    "петрозаводск": "республика карелия",
    "кострома": "костромская область",
    "севастополь": "севастополь",
    "симферополь": "республика крым",
    "якутск": "республика саха (якутия)",
    "махачкала": "республика дагестан",
    "иваново": "ивановская область",
    "тольятти": "самарская область",
    "барнаул": "алтайский край",
    "ульяновск": "ульяновская область",
    "ижевск": "республика удмуртия",
    "чебоксары": "республика чувашия",
    "череповец": "вологда",
    "подольск": "московская область",
    "чита": "забайкальский край",
    "новокузнецк": "кемеровская область",
    "магнитогорск": "челябинская область",
    # Commuter suburbs / nearby towns (allowed as local for the target city).
    "химки": "московская область",
    "мытищи": "московская область",
    "балашиха": "московская область",
    "люберцы": "московская область",
    "ангарск": "иркутская область",
    "шелехов": "иркутская область",
    "усолье-сибирское": "иркутская область",
    "черемхово": "иркутская область",
    "слюдянка": "иркутская область",
    "байкальск": "иркутская область",
    "железногорск": "красноярский край",
    "дивногорск": "красноярский край",
    "сосновоборск": "красноярский край",
    "копейск": "челябинская область",
    "миасс": "челябинская область",
    "верхняя пышма": "свердловская область",
    "первоуральск": "свердловская область",
    "березовский": "свердловская область",
    "бердск": "новосибирская область",
    "искитим": "новосибирская область",
    "зеленодольск": "республика татарстан",
    "дзержинск": "нижегородская область",
    "сызрань": "самарская область",
    "батайск": "ростовская область",
    "стерлитамак": "республика башкортостан",
    "краснокамск": "пермский край",
    "волжский": "волгоградская область",
    "энгельс": "саратовская область",
    "северск": "томская область",
    "новомосковск": "тульская область",
    "старый оскол": "белгородская область",
    "новочебоксарск": "республика чувашия",
    # Distant same-region cities (recognized so we can reject them explicitly).
    "братск": "иркутская область",
    "усть-илимск": "иркутская область",
    "бодайбо": "иркутская область",
    "тайшет": "иркутская область",
    "нижнеудинск": "иркутская область",
    "тулун": "иркутская область",
    "норильск": "красноярский край",
    "ачинск": "красноярский край",
    "канск": "красноярский край",
}

# Commuter suburbs / nearby towns grouped by their main city.
# ONLY these (plus the target city itself) are treated as "local" for search.
# Distant same-oblast cities (>~150 km, e.g. Братск for Иркутск, Норильск for
# Красноярск, Магнитогорск for Челябинск) are intentionally NOT listed here.
REGIONAL_SUBURBS: dict[str, tuple[str, ...]] = {
    "москва": ("химки", "мытищи", "балашиха", "люберцы", "подольск"),
    "иркутск": ("ангарск", "шелехов", "усолье-сибирское", "черемхово", "слюдянка", "байкальск"),
    "челябинск": ("копейск", "миасс"),
    "екатеринбург": ("верхняя пышма", "первоуральск", "березовский"),
    "новосибирск": ("бердск", "искитим"),
    "казань": ("зеленодольск",),
    "нижний новгород": ("дзержинск",),
    "самара": ("тольятти", "сызрань"),
    "ростов-на-дону": ("батайск",),
    "уфа": ("стерлитамак",),
    "красноярск": ("железногорск", "дивногорск", "сосновоборск"),
    "воронеж": ("нововоронеж",),
    "пермь": ("краснокамск",),
    "волгоград": ("волжский",),
    "краснодар": ("сочи",),
    "саратов": ("энгельс",),
    "томск": ("северск",),
    "тула": ("новомосковск",),
    "белгород": ("старый оскол",),
    "чебоксары": ("новочебоксарск",),
}

# Avito slug used when no city is known -> search across all of Russia.
ALL_RUSSIA_SLUG = "rossiya"

# Extra stem aliases for nearby/distant towns (so inflected forms also match).
_SUBURB_STEMS: dict[str, tuple[str, ...]] = {
    "химки": ("химк",),
    "мытищи": ("мытищ",),
    "балашиха": ("балаших",),
    "люберцы": ("люберц",),
    "ангарск": ("ангарск",),
    "шелехов": ("шелехов",),
    "усолье-сибирское": ("усолье-сибирск", "усолье"),
    "черемхово": ("черемхов",),
    "слюдянка": ("слюдянк",),
    "байкальск": ("байкальск",),
    "железногорск": ("железногорск",),
    "дивногорск": ("дивногорск",),
    "сосновоборск": ("сосновоборск",),
    "копейск": ("копейск",),
    "миасс": ("миасс",),
    "верхняя пышма": ("верхняя пышм",),
    "первоуральск": ("первоуральск",),
    "березовский": ("березовск",),
    "бердск": ("бердск",),
    "искитим": ("искитим",),
    "зеленодольск": ("зеленодольск",),
    "дзержинск": ("дзержинск",),
    "сызрань": ("сызран",),
    "батайск": ("батайск",),
    "стерлитамак": ("стерлитамак",),
    "краснокамск": ("краснокамск",),
    "волжский": ("волжск",),
    "энгельс": ("энгельс",),
    "северск": ("северск",),
    "новомосковск": ("новомосковск",),
    "старый оскол": ("старый оскол",),
    "новочебоксарск": ("новочебоксарск",),
    "нововоронеж": ("нововоронеж",),
    "братск": ("братск",),
    "усть-илимск": ("усть-илимск",),
    "бодайбо": ("бодайб",),
    "тайшет": ("тайшет",),
    "нижнеудинск": ("нижнеудинск",),
    "тулун": ("тулун",),
    "норильск": ("норильск",),
    "ачинск": ("ачинск",),
    "канск": ("канск",),
}

# (alias, canonical) pairs sorted longest-first so multi-word names win.
_ALIAS_INDEX: list[tuple[str, str]] = sorted(
    (
        (alias, canonical)
        for canonical, aliases in {**CITY_ALIASES, **_SUBURB_STEMS}.items()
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
    if normalized in CITY_ALIASES or normalized in _SUBURB_STEMS:
        return normalized
    for canonical, aliases in {**CITY_ALIASES, **_SUBURB_STEMS}.items():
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


# Relocation-target context, e.g. "готов к переезду в Иркутск" / "переехать в Москву".
# A city immediately following such a phrase is a DESTINATION, not residence.
_RELOCATION_TARGET_PREFIX_RE = re.compile(
    r"(?:переезд\w*|переезду|переехать|переезжать|релокац\w*|relocat\w*)"
    r"[\s\w\-]{0,25}?\b(?:в|во)\s+(?:г\.?\s*|город\s+)?$",
    re.IGNORECASE,
)


def extract_all_cities(text: str, *, exclude_relocation_targets: bool = False) -> list[str]:
    """Return canonical cities mentioned in ``text`` (deduped, order kept).

    When ``exclude_relocation_targets`` is True, cities that only appear as the
    destination of a relocation phrase ("готов к переезду в Иркутск") are skipped
    so they are never mistaken for proof of local residence.
    """
    if not text:
        return []
    lowered = _normalize(text)
    matches: list[tuple[int, str]] = []
    for alias, canonical in _ALIAS_INDEX:
        for m in re.finditer(r"\b" + re.escape(alias), lowered):
            matches.append((m.start(), canonical))
    matches.sort(key=lambda pair: pair[0])

    found: list[str] = []
    seen: set[str] = set()
    for pos, canonical in matches:
        if canonical in seen:
            continue
        if exclude_relocation_targets:
            prefix = lowered[max(0, pos - 60):pos]
            if _RELOCATION_TARGET_PREFIX_RE.search(prefix):
                continue
        seen.add(canonical)
        found.append(canonical)
    return found


# Patterns that indicate an actual residence/location (not a relocation target).
_RESIDENCE_MARKERS_RE = re.compile(
    r"(?:г\.|гор\.|город\s+проживания|проживаю|проживает|проживание|"
    r"место\s+проживания|место\s+жительства|локация|location|"
    r"адрес|резидент|живу|жив[её]т|живем|нахожусь|находится)\s*[:\-]?\s*",
    re.IGNORECASE,
)
_LEADING_TAIL_PREP_RE = re.compile(r"^(?:в|во|из|г\.?|город)\s+", re.IGNORECASE)


def extract_residence_city(text: str) -> Optional[str]:
    """Best-effort extraction of the candidate's actual city of residence.

    Prefers explicit residence markers ("г. Иркутск", "проживает: Москва",
    "проживаю в Москве"), then a leading city token ("Москва, готов к переезду").
    Falls back to None when no residence city is found.
    """
    if not text:
        return None
    lowered = _normalize(text)
    for match in _RESIDENCE_MARKERS_RE.finditer(lowered):
        tail = lowered[match.end(): match.end() + 80]
        tail = _LEADING_TAIL_PREP_RE.sub("", tail.strip())
        for alias, canonical in _ALIAS_INDEX:
            if re.match(re.escape(alias), tail):
                return canonical
    # Common HH/Google snippet format: "Иркутск, готов к переезду..." (city first).
    # Only accept a leading city when it is NOT itself a relocation destination.
    head = lowered[:60]
    head_cities = extract_all_cities(head, exclude_relocation_targets=True)
    if head_cities:
        for alias, canonical in _ALIAS_INDEX:
            if canonical == head_cities[0] and re.match(r"^\s*" + re.escape(alias), head):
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


def city_region(city: Optional[str]) -> Optional[str]:
    """Return the region/oblast/krai for a city, or None if unknown."""
    if not city:
        return None
    return CITY_REGIONS.get(_canonical(city))


def is_same_region_or_suburb(
    target_city: Optional[str], candidate_city: Optional[str]
) -> bool:
    """Check if candidate_city is local to target_city (same city or commuter suburb).

    Returns True when:
    - candidate_city is the same as target_city
    - candidate_city is a known nearby commuter suburb/town of target_city

    Returns False when:
    - Either city is None/empty
    - candidate_city is a distant same-oblast city (>~150 km, e.g. Bratsk vs Irkutsk)
    - Cities are in different regions or relationship is unknown (conservative)
    """
    if not target_city or not candidate_city:
        return False

    target_norm = _canonical(target_city)
    candidate_norm = _canonical(candidate_city)

    # Same city
    if target_norm == candidate_norm:
        return True

    # Known commuter suburb of target
    suburbs = REGIONAL_SUBURBS.get(target_norm, ())
    if candidate_norm in suburbs:
        return True

    # Reverse: target is a known suburb of candidate
    for main_city, suburbs_list in REGIONAL_SUBURBS.items():
        if target_norm in suburbs_list and candidate_norm == main_city:
            return True

    # Different regions are always non-local.
    target_region = CITY_REGIONS.get(target_norm)
    candidate_region = CITY_REGIONS.get(candidate_norm)
    if target_region and candidate_region and target_region != candidate_region:
        return False

    # Same-region but not a known commuter suburb (e.g. Братск for Иркутск in a
    # large oblast, or any unknown relationship): be conservative and reject.
    return False


def is_distant_city(
    target_city: Optional[str], candidate_city: Optional[str]
) -> bool:
    """Check if candidate_city is in a completely different region from target_city.

    Returns True when the cities are in different regions (e.g., searching for
    Якутск but candidate is in Чебоксары). Returns False when they're in the
    same region or when region information is unavailable (conservative).
    """
    if not target_city or not candidate_city:
        return False

    target_norm = _canonical(target_city)
    candidate_norm = _canonical(candidate_city)

    # Same city is not distant
    if target_norm == candidate_norm:
        return False

    # Check suburbs - if candidate is a suburb, it's not distant
    suburbs = REGIONAL_SUBURBS.get(target_norm, ())
    if candidate_norm in suburbs:
        return False

    target_region = CITY_REGIONS.get(target_norm)
    candidate_region = CITY_REGIONS.get(candidate_norm)

    # If either region is unknown, we can't be sure - be conservative
    if not target_region or not candidate_region:
        return False

    # Different regions = distant
    return target_region != candidate_region
