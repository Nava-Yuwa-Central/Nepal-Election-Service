import json
from pathlib import Path
from typing import Dict, Optional

# Base directory for all location entities
DB_PATH = Path(__file__).resolve().parents[3] / "nes-db" / "v2" / "entity" / "location"

def _load_locations() -> Dict[str, Dict[str, str]]:
    """
    Loads all bilingual location names from JSON files under the location DB.
    Returns a dict mapping Nepali name -> { 'en': str, 'ne': str, 'slug': str }.
    Handles cases where name_entry["ne"] and name_entry["en"] are objects with "full".
    """
    ne_lookup_map = {}

    # Traverse all subdirectories (province, district, municipality, etc.)
    for json_path in DB_PATH.rglob("*.json"):
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            slug = data.get("slug")
            names = data.get("names", [])
            if not slug or not names:
                continue

            for name_entry in names:
                # Handle both string and object forms for "ne" and "en"
                ne_val = name_entry.get("ne")
                en_val = name_entry.get("en")
                ne_full = None
                en_full = None
                if isinstance(ne_val, dict):
                    ne_full = ne_val.get("full")
                elif isinstance(ne_val, str):
                    ne_full = ne_val
                if isinstance(en_val, dict):
                    en_full = en_val.get("full")
                elif isinstance(en_val, str):
                    en_full = en_val
                if ne_full:
                    ne_lookup_map[ne_full.strip()] = {
                        "ne": ne_full.strip(),
                        "en": en_full.strip() if en_full else "",
                        "slug": slug
                    }

        except Exception as e:
            print(f"Failed to load {json_path}: {e}")
            continue

    return ne_lookup_map

# Cache at module import
NE_LOOKUP_MAP = _load_locations()

def map_bilingual_location(name_or_slug: str) -> Optional[Dict[str, str]]:
    """
    Look up a location by Nepali name or slug and return bilingual mapping.
    Returns {'ne': ..., 'en': ..., 'slug': ...} or None if not found.
    """
    if not name_or_slug:
        return None

    key = name_or_slug.strip()

    # 1. Exact Nepali name match
    if key in NE_LOOKUP_MAP:
        return NE_LOOKUP_MAP[key]

    # 2. Exact slug match
    for entry in NE_LOOKUP_MAP.values():
        if entry["slug"].lower() == key.lower():
            return entry

    # 3. Fuzzy match on English or Nepali
    for entry in NE_LOOKUP_MAP.values():
        if key.lower() in entry["en"].lower() or key in entry["ne"]:
            return entry

    return None