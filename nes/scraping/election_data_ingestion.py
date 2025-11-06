import asyncio
import json
from datetime import datetime, UTC
from pathlib import Path
from pydantic import BaseModel

from nes.core.models.base import Name, NameParts, LangText, LangTextValue
from nes.core.models.person import Person
from nes.core.models.organization import PoliticalParty
from nes.core.models.relationship import Relationship
from nes.core.models.version import Actor, VersionSummary
from nes.database.file_database import FileDatabase

# Directory with LLM-translated JSON files
INPUT_DIR = Path("entity-db/entity_bilingual/person")
ATTRIBUTION = "Election Commission Nepal, २०७९ BS election results"

# Normalize independent party names
INDEPENDENT_ALIASES = {"", "स्वतन्त्र", "Independent", "independent", "IND", "Independents"}


def mk_lang_text(en: str, ne: str) -> LangText:
    return LangText(
        en=LangTextValue(value=en),
        ne=LangTextValue(value=ne),
    )


async def ingest_translated():
    db = FileDatabase("nes-db/v2")
    actor = Actor(slug="election-importer", name="Election Results Importer")
    await db.put_actor(actor)

    now = datetime.now(UTC)
    created = 0

    for json_file in sorted(INPUT_DIR.glob("*.json")):
        with open(json_file, encoding="utf-8") as f:
            data = json.load(f)

        # Extract candidate info
        slug = data.get("slug")
        names = data.get("names", [])
        attributes = data.get("attributes", {})
        candidacy = data.get("candidacy", {})
        provenance_llm = data.get("provenance_llm", {})

        if not slug or not names:
            continue

        # Candidate name
        primary_name = next((n for n in names if n.get("kind") == "DEFAULT"), names[0])
        cand_name_ne = primary_name.get("ne", "")
        cand_name_en = primary_name.get("en", "")

        # Party info
        party_info = candidacy.get("political_party", {})
        party_name_ne = party_info.get("ne", "स्वतन्त्र")
        party_name_en = party_info.get("en", "")
        party_slug = candidacy.get("political_party_slug", "independent")
        if party_name_ne in INDEPENDENT_ALIASES:
            party_name_ne = "स्वतन्त्र"
            party_slug = "independent"

        # Upsert Political Party
        party_entity = PoliticalParty(
            slug=party_slug,
            names=[
                Name(kind="PRIMARY", ne=NameParts(full=party_name_ne)),
                Name(kind="PRIMARY", en=NameParts(full=party_name_en)) if party_name_en else None
            ],
            created_at=now,
            version_summary=VersionSummary(
                entity_or_relationship_id=f"entity:organization/political_party/{party_slug}",
                type="ENTITY",
                version_number=1,
                actor=actor,
                change_description="Imported from election results २०७९",
                created_at=now,
            ),
            attributes={"sys:election_year": 2079},
            attributions=[{
                "title": mk_lang_text("Election Import", "Election Import"),
                "details": mk_lang_text(ATTRIBUTION, ATTRIBUTION),
            }],
        )
        # Remove None names
        party_entity.names = [n for n in party_entity.names if n]
        await db.put_entity(party_entity)
        version_party = VersionSummary.model_validate(
            dict(
                **party_entity.version_summary.model_dump(),
                snapshot=party_entity.model_dump(),
                changes={},
            ),
            extra="ignore",
        )
        await db.put_version(version_party)

        # Include LLM provenance in person attributes
        if provenance_llm:
            attributes["_provenance_llm"] = provenance_llm

        # Create Person
        person_entity = Person(
            slug=slug,
            names=[
                Name(kind="PRIMARY", ne=NameParts(full=cand_name_ne)),
                Name(kind="PRIMARY", en=NameParts(full=cand_name_en)) if cand_name_en else None
            ],
            created_at=now,
            version_summary=VersionSummary(
                entity_or_relationship_id=f"entity:person/{slug}",
                type="ENTITY",
                version_number=1,
                actor=actor,
                change_description="Imported candidate result from election २०७९",
                created_at=now,
            ),
            attributes=attributes,
            attributions=[{
                "title": mk_lang_text("Election Import", "Election Import"),
                "details": mk_lang_text(ATTRIBUTION, ATTRIBUTION),
            }],
        )
        # Remove None names
        person_entity.names = [n for n in person_entity.names if n]

        await db.put_entity(person_entity)
        version_person = VersionSummary.model_validate(
            dict(
                **person_entity.version_summary.model_dump(),
                snapshot=person_entity.model_dump(),
                changes={},
            ),
            extra="ignore",
        )
        await db.put_version(version_person)

        # Person → Party Relationship
        rel_entity = Relationship(
            source_entity_id=person_entity.id,
            target_entity_id=party_entity.id,
            type="MEMBER_OF",
            created_at=now,
            version_summary=VersionSummary(
                entity_or_relationship_id=f"relationship/{slug}-to-{party_slug}-member_of",
                type="RELATIONSHIP",
                version_number=1,
                actor=actor,
                change_description="Candidate → Party membership",
                created_at=now,
            ),
            attributions=["Election Import"],
        )
        await db.put_relationship(rel_entity)
        version_rel = VersionSummary.model_validate(
            dict(
                **rel_entity.version_summary.model_dump(),
                snapshot=rel_entity.model_dump(),
                changes={},
            ),
            extra="ignore",
        )
        await db.put_version(version_rel)

        created += 1
        if created % 100 == 0:
            print(f"{created} candidates processed")

    print(f"Finished ingestion: {created} candidates")


if __name__ == "__main__":
    asyncio.run(ingest_translated())