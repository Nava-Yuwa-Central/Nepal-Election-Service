from typing import Optional, Dict, Union, List

# Base maps
GENDER_MAP = {
    "male": {"en": "Male", "ne": "पुरुष"},
    "female": {"en": "Female", "ne": "महिला"},
    "other": {"en": "Other", "ne": "अन्य"},
}

STATE_MAP = {
    "koshi": {"en": "Koshi Province", "ne": ["कोशी प्रदेश", "प्रदेश न. १"]},
    "madhesh": {"en": "Madhesh Province", "ne": ["मधेश प्रदेश", "प्रदेश न. २"]},
    "bagmati": {"en": "Bagmati Province", "ne": ["बागमती प्रदेश", "प्रदेश न. ३"]},
    "gandaki": {"en": "Gandaki Province", "ne": ["गण्डकी प्रदेश", "प्रदेश न. ४"]},
    "lumbini": {"en": "Lumbini Province", "ne": ["लुम्बिनी प्रदेश", "प्रदेश न. ५"]},
    "karnali": {"en": "Karnali Province", "ne": ["कर्णाली प्रदेश", "प्रदेश न. ६"]},
    "sudurpashchim": {"en": "Sudurpashchim Province", "ne": ["सुदूरपश्चिम प्रदेश", "प्रदेश न. ७"]},
}

ENUM_MAPPERS = {
    "gender": GENDER_MAP,
    "state": STATE_MAP,
    # Add other enums here
}

# Build reverse maps automatically
REVERSE_ENUM_MAPPERS: Dict[str, Dict[str, str]] = {}
for enum_name, enum_dict in ENUM_MAPPERS.items():
    reverse_map = {}
    for k, v in enum_dict.items():
        ne_val = v["ne"]
        if isinstance(ne_val, list):
            for variant in ne_val:
                reverse_map[variant.strip()] = k
        else:
            reverse_map[ne_val.strip()] = k
    REVERSE_ENUM_MAPPERS[enum_name] = reverse_map

def map_bilingual_enum_value(enum_name: str, value: str) -> Optional[Dict[str, str]]:
    """
    Map enum value to bilingual dict.
    Accepts either English (canonical) or Nepali value.
    """
    enum_name = enum_name.lower()
    value_clean = value.strip()

    enum_dict = ENUM_MAPPERS.get(enum_name)
    if not enum_dict:
        return None

    # Try direct English key (lowercased)
    res = enum_dict.get(value_clean.lower())
    if res:
        return res

    # Try reverse lookup from Nepali value
    reverse_map = REVERSE_ENUM_MAPPERS.get(enum_name, {})
    canonical_key = reverse_map.get(value_clean)
    if canonical_key:
        return enum_dict.get(canonical_key)

    return None