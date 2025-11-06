"""
Search and matching toolkit for entity management and API use.

Provides:
- Fuzzy name search for identifying duplicates or matching imported data.
- Enum / attribute bilingual mapping lookup.
- Unified search interface for API clients (person, organization, location).
"""

import difflib
from typing import List, Dict, Any, Optional, Union

from nes.core.models.entity import Entity
from nes.core.models.location import Location
from nes.core.models.person import Gender


# -------------------------------
# 1. Fuzzy Entity Name Search
# -------------------------------

def search_entities_by_name(
    query: str,
    entities: List[Entity],
    threshold: float = 0.7,
    limit: int = 20,
) -> List[Dict[str, Any]]:
    """
    Fuzzy search entities by name across all entity types.
    Useful for deduplication or identifying pre-existing entities during import.

    Args:
        query: The name or partial name to search for.
        entities: List of Entity objects.
        threshold: Minimum similarity ratio (0.0–1.0).
        limit: Max number of results.

    Returns:
        List of matching entities with similarity scores.
    """
    normalized_query = query.strip().lower()
    results = []

    for entity in entities:
        for name in entity.names:
            en_name = getattr(name.en, "full", None)
            ne_name = getattr(name.ne, "full", None)

            for candidate in filter(None, [en_name, ne_name]):
                candidate_normalized = candidate.strip().lower()
                ratio = difflib.SequenceMatcher(None, normalized_query, candidate_normalized).ratio()

                if ratio >= threshold:
                    results.append({
                        "entity_id": entity.id,
                        "slug": entity.slug,
                        "type": entity.type,
                        "sub_type": entity.sub_type.value if entity.sub_type else None,
                        "match_name": candidate,
                        "similarity": round(ratio, 3),
                    })
                    break  # Found a close enough name match

    return sorted(results, key=lambda x: x["similarity"], reverse=True)[:limit]


# -------------------------------
# 3. Unified API Search Wrapper
# -------------------------------

def api_search_entities(
    query: str,
    persons: Optional[List[Entity]] = None,
    organizations: Optional[List[Entity]] = None,
    locations: Optional[List[Location]] = None,
    threshold: float = 0.7,
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Unified search interface for API use, combining all entity types.

    Args:
        query: The search string.
        persons, organizations, locations: Entity lists for respective types.
        threshold: Similarity ratio threshold.

    Returns:
        Dict with keys: {"persons": [...], "organizations": [...], "locations": [...]}
    """
    result = {}

    if persons:
        result["persons"] = search_entities_by_name(query, persons, threshold)
    if organizations:
        result["organizations"] = search_entities_by_name(query, organizations, threshold)
    if locations:
        result["locations"] = search_entities_by_name(query, locations, threshold)

    return result


# -------------------------------
# 4. Command-line test usage
# -------------------------------

if __name__ == "__main__":
    from nes.core.store import load_all_entities  # hypothetical loader

    query = input("Enter a name to search: ").strip()
    all_entities = load_all_entities()
    matches = search_entities_by_name(query, all_entities)

    print(f"\nTop matches for '{query}':\n")
    for match in matches:
        print(f"[{match['similarity']}] {match['match_name']} -> {match['entity_id']}")