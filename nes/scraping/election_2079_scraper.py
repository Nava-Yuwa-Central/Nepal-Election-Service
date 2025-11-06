import asyncio
import json
import re
import os
from datetime import UTC, datetime
from hashlib import md5
from pathlib import Path

import aiohttp
from unidecode import unidecode

# Bilingual mapping utils
from nes.core.utils.bilingual_attribute_lookup import map_bilingual_enum_value
from nes.core.utils.location_lookup import map_bilingual_location

ELECTION_URL = "https://result.election.gov.np/JSONFiles/ElectionResultCentral2079.txt"
ATTRIBUTION = "Election Commission Nepal, २०७९ BS election results"


def decode_nepali(text: str) -> str:
    if not text:
        return ""
    try:
        return text.encode("latin1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return text


def clean_str(value: str) -> str:
    if value is None:
        return ""
    v = value.strip()
    if v == "-" or v == "":
        return ""
    return v


def slugify(name: str) -> str:
    ascii_name = unidecode(name or "").lower()
    slug = re.sub(r"[^a-z0-9\s-]", "", ascii_name)
    slug = re.sub(r"[-\s]+", "-", slug).strip("-")
    return slug

def make_slug_from(value: str, fallback_seed: str) -> str:
    s = slugify(value)
    return s if s else md5(fallback_seed.encode("utf-8")).hexdigest()[:12]



async def crawl_and_pre_normalize():
    # Save to this directory
    out_dir = Path("data/pre_normalized/person")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Fetch JSON with basic hardening
    async with aiohttp.ClientSession(
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=aiohttp.ClientTimeout(total=60),
    ) as session:
        async with session.get(ELECTION_URL) as resp:
            if resp.status != 200:
                body = await resp.text()
                raise RuntimeError(
                    f"Failed to fetch data: {resp.status} {resp.reason}; body snippet: {body[:200]!r}"
                )
            raw = await resp.read()
            text = raw.decode("utf-8", errors="ignore").strip()
            if not text:
                raise RuntimeError("Fetched empty response body from election endpoint")
            data = json.loads(text)

    created = 0
    independent_aliases = {
        "",
        "स्वतन्त्र",
        "Independent",
        "independent",
        "IND",
        "Independents",
    }

    for rec in data:
        # Candidate
        raw_name = rec.get("CandidateName", "")
        cand_name = decode_nepali(clean_str(raw_name))
        if not cand_name:
            continue
        cand_slug = make_slug_from(cand_name, f"person:{raw_name}")

        # Party
        raw_party = rec.get("PoliticalPartyName", "")
        party_name_ne = decode_nepali(clean_str(raw_party))
        if party_name_ne in independent_aliases:
            party_name_ne = "स्वतन्त्र"
            party_slug = "independent"
        else:
            party_slug = make_slug_from(party_name_ne, f"party:{raw_party}")

        # Locations and misc
        district_ne = decode_nepali(clean_str(rec.get("DistrictName", "")))
        state_ne = decode_nepali(clean_str(rec.get("StateName", "")))
        citizenship_district_ne = decode_nepali(clean_str(rec.get("CTZDIST", "")))
        votes = rec.get("TotalVoteReceived")

        # Bilingual mappings
        gender_ne = decode_nepali(clean_str(rec.get("Gender", "")))
        gender_bi = map_bilingual_enum_value("gender", gender_ne)
        # fallback if mapping fails
        if not gender_bi:
            gender_bi = {"ne": gender_ne, "en": ""}

        # Locations (district, citizenship_district)
        district_bi = map_bilingual_location(district_ne)
        if not district_bi:
            district_bi = {"ne": district_ne, "en": ""}
        citizenship_district_bi = map_bilingual_location(citizenship_district_ne)
        if not citizenship_district_bi:
            citizenship_district_bi = {"ne": citizenship_district_ne, "en": ""}

        # Party bilingual
        party_bi = {"ne": party_name_ne, "en": ""}
        # Symbol bilingual
        symbol_name_ne = decode_nepali(clean_str(rec.get("SymbolName", "")))
        symbol_bi = {"ne": symbol_name_ne, "en": ""}

        # Extract lowest-level municipality or rural municipality from address
        full_address_ne = decode_nepali(clean_str(rec.get("ADDRESS", "")))
        # municipality_match = None
        # for keyword in ["गाउँपालिका", "नगरपालिका"]:
        #     idx = full_address_ne.find(keyword)
        #     if idx != -1:
        #         # Extract substring around keyword for mapping
        #         # We extract up to 20 characters before and after keyword to get full name
        #         start = max(0, idx - 20)
        #         end = min(len(full_address_ne), idx + len(keyword) + 20)
        #         candidate_substring = full_address_ne[start:end].strip()
        #         # Try to map this substring
        #         municipality_bi = map_bilingual_location(candidate_substring)
        #         if municipality_bi:
        #             municipality_match = municipality_bi
        #             break
        # if not municipality_match:
        #     municipality_match = {"ne": "", "en": ""}
        municipality_match = {"ne": full_address_ne, "en": ""}

        # Build output structure with full mapping
        # Updated state mapping to handle variants and store canonical Nepali name only
        state_bi_raw = map_bilingual_enum_value("state", state_ne)
        if state_bi_raw:
            # Extract canonical Nepali name and English name
            # If the mapping returns a list for 'ne', pick the first canonical name
            ne_name = state_bi_raw.get("ne")
            if isinstance(ne_name, list) and len(ne_name) > 0:
                ne_name = ne_name[0]
            state_bi = {"ne": ne_name, "en": state_bi_raw.get("en", "")}
        else:
            state_bi = {"ne": state_ne, "en": ""}

        out_json = {
            "slug": cand_slug,
            "names": [{"ne": cand_name, "en": ""}],
            "attributes": {
                "gender": gender_bi,
                "age": rec.get("Age"),
                "dob_bs": decode_nepali(clean_str(rec.get("DOB", ""))),
                "district": district_bi,
                "district_code": rec.get("DistrictCd"),
                "state": state_bi,
                "state_code": rec.get("State"),
                "citizenship_district": citizenship_district_bi,
                "father_name": {"ne": decode_nepali(clean_str(rec.get("FATHER_NAME", ""))), "en": ""},
                "spouse_name": {"ne": decode_nepali(clean_str(rec.get("SPOUCE_NAME", ""))), "en": ""},
                "qualification": {"ne": decode_nepali(clean_str(rec.get("QUALIFICATION", ""))), "en": ""},
                "experience": {"ne": decode_nepali(clean_str(rec.get("EXPERIENCE", ""))), "en": ""},
                "institute": {"ne": decode_nepali(clean_str(rec.get("NAMEOFINST", ""))), "en": ""},
                "address": municipality_match,
                "ethnicity": {"ne": decode_nepali(clean_str(rec.get("Samudaya", ""))), "en": ""},
            },
            "candidacy": {
                "candidate_id": rec.get("CandidateID"),
                "party_id": rec.get("PartyID"),
                "symbol_id": rec.get("SymbolID"),
                "serial_no": rec.get("SerialNo"),
                "election_year": 2079,
                "rank": decode_nepali(clean_str(rec.get("Rank", ""))),
                "remarks": {"ne": decode_nepali(clean_str(rec.get("Remarks", ""))), "en": ""},
                "constituency_id": rec.get("SCConstID"),
                "center_constituency_id": rec.get("CenterConstID"),
                "party": party_bi,
                "symbol_name": symbol_bi,
                "votes_received": votes,
            },
        }

        # Save to file
        out_path = out_dir / f"{cand_slug}.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(out_json, f, ensure_ascii=False, indent=2)

        created += 1
        if created % 100 == 0:
            print(f"{created} candidates processed")

    print(f"Finished pre-normalization: {created} candidates")


if __name__ == "__main__":
    asyncio.run(crawl_and_pre_normalize())
