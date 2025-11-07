# nes/scraping/llm/llm_entity_translator.py
"""
Minimal, instance-driven LLM translation pipeline.

Behavior summary:
- Build a minimal translation request (payload + function schema) that only includes
  LangText-like fields where 'ne' exists and 'en' is missing/empty.
- Exclude certain fields entirely from the LLM (DOB, gender, district/state codes, numeric IDs).
- After receiving LLM's function-call JSON, sanitize it to only contain requested fields,
  then merge into original data, wrapping 'en' values with provenance 'llm' and leaving 'ne'
  values as provenance 'source'.

Notes:
- This file assumes your environment is configured similarly to the original project
  (OPENAI_API_KEY, OPENAI_BASE_URL optional, OpenAI client available).
- It intentionally operates on plain dicts (not Pydantic models) so it can be run early
  in the pipeline before constructing entities.
"""
from asyncio import as_completed
from concurrent.futures import ThreadPoolExecutor
import json
import os
import traceback
from typing import Any, Dict, List, Optional
from pathlib import Path
from datetime import datetime
from dotenv import load_dotenv
from openai import OpenAI

# Fields we will never ask the LLM to populate 'en' for (programmatic/lookups/numeric)
EXCLUDED_FIELDS = {
    "birth_date",
    "gender",
    "district",
    "state",
    "citizenship_district",
    # other keys that are canonical/lookup-driven
    "district_code",
    "state_code",
    "constituency_id",
    "center_constituency_id",
    "serial_no",
    "votes_received",
    "candidate_id",
    "party_id",
    "symbol_id",
    "age",
    "dob_bs",
}

# Helpful alias when field names are nested under 'attributes' or 'candidacy'
ALLOWED_LANGTEXT_CONTAINERS = {"attributes", "candidacy", "personal_details", "names"}


def _has_ne_and_missing_en(value: Any) -> bool:
    """
    Return True if `value` is a dict with 'ne' present and 'en' missing or empty.
    """
    if not isinstance(value, dict):
        return False
    ne = value.get("ne", None)
    en = value.get("en", None)
    if ne is None:
        return False
    # consider strings with only whitespace as empty
    if isinstance(ne, str) and ne.strip() == "":
        return False
    if en is None:
        return True
    if isinstance(en, str) and en.strip() == "":
        return True
    return False


def collect_fields_for_translation(instance: Dict[str, Any]) -> Dict[str, Any]:
    """
    Walk the person instance and return a minimal dict with only the fields
    that should be sent to the LLM for translation:
      - LangText-like objects where 'ne' exists and 'en' is missing/empty
      - Exclude all fields listed in EXCLUDED_FIELDS (even if they look like LangText)
    The result is a structure mirroring the original shape but only containing
    requested translation inputs.
    """
    def recurse(node: Any, path: List[str]) -> Optional[Any]:
        if isinstance(node, dict):
            out = {}
            for k, v in node.items():
                # If field is explicitly excluded, skip
                if k in EXCLUDED_FIELDS:
                    continue
                # LangText field needing translation
                if _has_ne_and_missing_en(v):
                    out[k] = {"ne": v["ne"]}
                    continue
                # Recurse into lists/dicts
                sub = recurse(v, path + [k])
                if sub:
                    out[k] = sub
            return out or None
        elif isinstance(node, list):
            new_list = []
            for item in node:
                sub = recurse(item, path)
                if sub:
                    new_list.append(sub)
            return new_list or None
        else:
            return None

    top_keys = {}
    # Always include "names" even if "en" exists or is empty; we always need romanization for slug
    if "names" in instance:
        names = instance["names"]
        # collect all .ne values, even if en exists
        if isinstance(names, list):
            names_payload = []
            for nm in names:
                if isinstance(nm, dict) and "ne" in nm:
                    names_payload.append({"ne": nm["ne"]})
            if names_payload:
                top_keys["names"] = names_payload
    # Handle experience -> positions transformation
    if "experience" in instance and isinstance(instance["experience"], dict) and "ne" in instance["experience"]:
        exp_ne = instance["experience"]["ne"]
        if isinstance(exp_ne, str) and exp_ne.strip():
            lines = [line.strip() for line in exp_ne.splitlines() if line.strip()]
            if lines:
                # Each line becomes an object { "ne": ... }
                top_keys["positions"] = [{"ne": line} for line in lines]
    # Other top-level keys
    for key in ("attributes", "candidacy", "personal_details"):
        if key in instance:
            sub = recurse(instance[key], [key])
            if sub:
                top_keys[key] = sub
    return top_keys


def build_function_schema_from_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    """
    Build a function-tool schema describing the minimal payload keys.
    The schema doesn't need to be perfectly detailed; it's used to constrain
    LLM output shape. We describe types at a high level.
    """
    def node_schema(node: Any, parent_key: Optional[str] = None) -> Any:
        # Special handling for names (array of LangText)
        if parent_key == "names" and isinstance(node, list):
            # Each element: { "ne": ... }
            return {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "ne": {"type": "string"},
                        "en": {"type": "string"},
                    },
                    "required": ["en"],
                    "additionalProperties": False,
                },
            }
        # Special handling for positions: array of LangText objects (not nested under 'title')
        if parent_key == "positions" and isinstance(node, list):
            return {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "ne": {"type": "string"},
                        "en": {"type": "string"},
                    },
                    "required": ["en"],
                    "additionalProperties": False,
                },
            }
        # If this is a LangText node (dict with "ne"), require both "ne" and "en" and mark "en" as required
        if isinstance(node, dict) and "ne" in node and set(node.keys()) == {"ne"}:
            return {
                "type": "object",
                "properties": {
                    "ne": {"type": "string"},
                    "en": {"type": "string"},
                },
                "required": ["en"],
                "additionalProperties": False,
            }
        elif isinstance(node, dict):
            props = {}
            required = []
            for k, v in node.items():
                props[k] = node_schema(v, parent_key=k)
                required.append(k)
            return {"type": "object", "properties": props, "required": required, "additionalProperties": False}
        elif isinstance(node, list):
            # items are homogeneous; if list has elements, derive schema from first
            if len(node) > 0:
                return {"type": "array", "items": node_schema(node[0])}
            else:
                return {"type": "array", "items": {"type": "object"}}
        else:
            # fallback
            return {"type": "string"}

    schema = {
        "type": "function",
        "function": {
            "name": "produce_person_bilingual",
            "description": "Return a Person-like object containing only the bilingual fields requested; "
                           "Do NOT add translations for excluded fields or numeric IDs.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
        },
    }

    # top-level required props: names and/or personal_details/attributes/candidacy if present
    for top_key, sub in payload.items():
        schema["function"]["parameters"]["properties"][top_key] = node_schema(sub, parent_key=top_key)
        schema["function"]["parameters"]["required"].append(top_key)

    return schema


def sanitize_llm_return(llm_args: Dict[str, Any], requested: Dict[str, Any]) -> Dict[str, Any]:
    """
    Sanitize the LLM's function-call arguments:
     - Keep only fields that were requested (shape subset)
     - For requested LangText fields, ensure we only accept an 'en' value where we asked for it
     - Remove any extra properties the LLM added
    Returns a sanitized dict with the same keys as `requested` but populated with LLM 'en' values.
    """
    def recurse_sanitize(llm_node: Any, req_node: Any) -> Any:
        if isinstance(req_node, dict):
            out = {}
            for k, req_v in req_node.items():
                if k not in llm_node:
                    continue
                llm_v = llm_node[k]
                # If we requested a LangText (we put {"ne": ...}), expect dict back
                if isinstance(req_v, dict) and "ne" in req_v:
                    # accept either: { "ne": "...", "en": "..." } or { "en": "..." }
                    if isinstance(llm_v, dict):
                        en_val = llm_v.get("en", None)
                        ne_val = req_v.get("ne")
                        entry = {}
                        # Only include 'ne' from original request (source provenance preserved later)
                        if ne_val is not None:
                            entry["ne"] = ne_val
                        # Only include 'en' if LLM actually returned a non-empty string
                        if isinstance(en_val, str) and en_val.strip() != "":
                            entry["en"] = en_val
                        elif en_val is not None and (not isinstance(en_val, str)):
                            # If model returned non-string, coerce to string
                            entry["en"] = str(en_val)
                        # If entry empty (no en, no ne), skip
                        if entry:
                            out[k] = entry
                    # otherwise ignore unexpected shapes
                else:
                    # For nested objects we requested (e.g., lists/dicts), recurse
                    sanitized = recurse_sanitize(llm_v, req_v)
                    if sanitized:
                        out[k] = sanitized
            return out or None
        elif isinstance(req_node, list):
            # req_node is a list of patterns; llm_node should be a list
            if not isinstance(llm_node, list):
                return None
            new_list = []
            for idx, req_item_pattern in enumerate(req_node):
                if idx >= len(llm_node):
                    break
                sanitized = recurse_sanitize(llm_node[idx], req_item_pattern)
                if sanitized:
                    new_list.append(sanitized)
            return new_list or None
        else:
            return None

    return recurse_sanitize(llm_args, requested) or {}


def wrap_provenance_and_merge(original: Dict[str, Any], sanitized: Dict[str, Any]) -> Dict[str, Any]:
    """
    Merge sanitized LLM translations into the original record.
    Rules:
      - Only update 'en' for fields that appear in sanitized.
      - Wrap en as {"value": <text>, "provenance": "llm"}.
      - Wrap existing 'ne' as {"value": <text>, "provenance": "source"} if not already wrapped.
      - Do not overwrite excluded fields or numeric ids.
    """
    def wrap_langtext_field(orig_field: Any, new_field: Any, parent_key: str) -> Any:
        """
        orig_field: the original dict (maybe {'ne':'...','en':''} or primitive)
        new_field: sanitized dict possibly containing 'ne' and/or 'en'
        """
        # Build resulting dict starting from original 'ne' if present
        result = {}
        ne_val = None
        en_val = None

        if isinstance(orig_field, dict):
            ne_val = orig_field.get("ne", None)
            # preserve original en only if it's a string and non-empty; but sanitized en wins
            orig_en = orig_field.get("en", None)
            if isinstance(orig_en, str) and orig_en.strip() != "":
                en_val = orig_en

        if isinstance(new_field, dict):
            # sanitized contains 'ne' (from request) and/or 'en' (from LLM)
            if new_field.get("ne") is not None:
                ne_val = new_field.get("ne")
            if new_field.get("en") is not None:
                en_val = new_field.get("en")

        # Wrap ne provenance as human (was: source)
        if ne_val is not None:
            if isinstance(ne_val, dict) and "value" in ne_val:
                result["ne"] = ne_val
            else:
                result["ne"] = {"value": str(ne_val), "provenance": "human"}

        # Only include 'en' for fields we explicitly requested (sanitized included 'en' OR we asked but LLM returned missing)
        if isinstance(new_field, dict) and ("en" in new_field):
            # If en_val is empty string or missing, we choose not to invent an "UNKNOWN" except optionally
            if en_val is not None and (isinstance(en_val, str) and en_val.strip() != ""):
                result["en"] = {"value": str(en_val), "provenance": "llm"}
            else:
                # optionally include UNKNOWN placeholder — choose to include fallback when original 'ne' exists
                if ne_val:
                    result["en"] = {"value": "UNKNOWN", "provenance": "llm"}
        # If the original had an 'en' but sanitized didn't include 'en', keep original 'en' (important)
        elif isinstance(orig_field, dict) and orig_field.get("en"):
            oe = orig_field.get("en")
            if isinstance(oe, dict) and "value" in oe:
                # already wrapped; keep it
                result["en"] = oe
            elif isinstance(oe, str) and oe.strip() != "":
                result["en"] = {"value": oe, "provenance": "human"}

        return result or None

    def recurse_merge(orig_node: Any, san_node: Any, path: List[str]) -> Any:
        if isinstance(orig_node, dict) or isinstance(san_node, dict):
            merged = dict(orig_node) if isinstance(orig_node, dict) else {}
            # If san_node is None or empty, return orig_node unchanged
            if not san_node:
                # but ensure existing 'ne' and 'en' are wrapped in the expected structure
                # we only touch langtext-like fields encountered
                return merged
            for k, san_v in (san_node.items() if isinstance(san_node, dict) else []):
                # skip excluded fields
                if k in EXCLUDED_FIELDS:
                    continue
                orig_v = merged.get(k)
                # If san_v looks like a LangText (contains ne/en), treat specially
                if isinstance(san_v, dict) and ("ne" in san_v or "en" in san_v):
                    merged[k] = wrap_langtext_field(orig_v if orig_v else {}, san_v, parent_key=k)
                else:
                    # nested merging
                    merged[k] = recurse_merge(
                        orig_v if isinstance(orig_v, (dict, list)) else {},
                        san_v,
                        path + [k]
                    )
            return merged
        elif isinstance(orig_node, list) or isinstance(san_node, list):
            # we will merge list-wise by index where possible
            orig_list = orig_node if isinstance(orig_node, list) else []
            san_list = san_node if isinstance(san_node, list) else []
            new_list = []
            for idx, san_item in enumerate(san_list):
                orig_item = orig_list[idx] if idx < len(orig_list) else {}
                merged_item = recurse_merge(orig_item, san_item, path + [str(idx)])
                new_list.append(merged_item)
            # if original had more items and san didn't touch them, keep them
            if len(orig_list) > len(new_list):
                new_list.extend(orig_list[len(new_list):])
            return new_list
        else:
            return orig_node

    return recurse_merge(original, sanitized, [])


class OpenAIBilingualPerson:
    def __init__(self):
        load_dotenv()
        api_key = os.environ.get("OPENAI_API_KEY")
        base_url = os.environ.get("OPENAI_BASE_URL")
        model = os.environ.get("OPENAI_MODEL", "gpt-5-mini")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY not set")
        self.model = model
        if base_url:
            os.environ["OPENAI_BASE_URL"] = base_url
        self.client = OpenAI(api_key=api_key)

    def translate(self, person_source: Dict[str, Any]) -> Dict[str, Any]:
        """
        Translate the person_source dict by:
         1. Building a minimal payload (only fields needing translation).
         2. Building a function-tool schema for that payload.
         3. Calling the model with tool_choice to invoke produce_person_bilingual.
         4. Sanitizing and merging the response.
        """
        try:
            print(f"DEBUG: building translation payload for slug {person_source.get('slug')}")
            payload = collect_fields_for_translation(person_source)
            if not payload:
                # nothing to translate; return original unchanged
                print("DEBUG: no fields require translation; returning original")
                return person_source

            func_schema = build_function_schema_from_payload(payload)

            system_msg = (
                "You are a Nepali->English bilingual JSON translator. "
                "Always romanize Nepali names (names[].ne) into English in the 'en' field for each name. "
                "If there is an 'experience' field, extract it as a 'positions' list, splitting each line as a separate object. "
                "Translate each position's 'ne' value to 'en'. "
                "ONLY translate the Nepali text present in fields I provide. "
                "Do NOT add translations for fields I did not include. "
                "Do NOT invent numeric IDs, dates, genders, or slugs. "
                "Return the same JSON shape with 'en' fields populated for the fields I asked."
            )
            user_msg = "Translate the following fields to English. Only fill 'en' for the provided Nepali 'ne' values."

            messages = [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg + "\n\nPAYLOAD:\n" + json.dumps(payload, ensure_ascii=False)},
            ]

            print("DEBUG: Sending model request for source slug maybe", person_source.get("slug", "<no-slug>"))
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=[func_schema],
                tool_choice={"type": "function", "function": {"name": "produce_person_bilingual"}},
            )

            choice = resp.choices[0]
            msg = choice.message
            print("DEBUG: Received message from model:", msg)

            # locate tool call arguments
            tool_calls = getattr(msg, "tool_calls", None)
            llm_args = None
            if tool_calls:
                for call in tool_calls:
                    func = call.function
                    if func.name == "produce_person_bilingual":
                        try:
                            args = json.loads(func.arguments)
                            llm_args = args
                        except Exception as e:
                            print("ERROR: invalid JSON in tool call:", e)
                            raise

            # Ensure names are preserved directly for slug and output
            raw_llm_names = llm_args.get("names")

            if not llm_args:
                raise RuntimeError("Model did not return produce_person_bilingual function call with JSON arguments")

            # Sanitize LLM return to only requested fields
            sanitized = sanitize_llm_return(llm_args, payload)
            # Merge into original, wrapping provenance appropriately
            merged = dict(person_source)  # copy shallow
            merged = wrap_provenance_and_merge(merged, sanitized)

            # --- NAMES ---
            # Always ensure the translated names from sanitized/merged are injected into output
            names_out = []
            llm_names = raw_llm_names or sanitized.get("names") or merged.get("names") or []
            for idx, nm in enumerate(llm_names):
                # nm: { "ne": ..., "en": ... }
                entry = {}
                ne_val = nm.get("ne")
                en_val = nm.get("en")
                # Always wrap both ne and en in provenance
                if isinstance(ne_val, dict) and "value" in ne_val:
                    entry["ne"] = ne_val
                elif isinstance(ne_val, str):
                    entry["ne"] = {"value": ne_val, "provenance": "human"}
                elif ne_val is not None:
                    entry["ne"] = {"value": str(ne_val), "provenance": "human"}
                # For en: skip if empty/whitespace; fallback to UNKNOWN if missing
                if isinstance(en_val, dict) and "value" in en_val:
                    entry["en"] = en_val
                elif isinstance(en_val, str) and en_val.strip() != "":
                    entry["en"] = {"value": en_val, "provenance": "llm"}
                elif en_val is not None and (isinstance(en_val, str) or isinstance(en_val, dict)):
                    # If en is present but empty/whitespace
                    if isinstance(en_val, str) and en_val.strip() == "":
                        entry["en"] = {"value": "UNKNOWN", "provenance": "llm"}
                    else:
                        entry["en"] = {"value": str(en_val), "provenance": "llm"}
                else:
                    # If en missing, fallback to UNKNOWN if ne exists
                    if ne_val:
                        entry["en"] = {"value": "UNKNOWN", "provenance": "llm"}
                names_out.append(entry)
            merged["names"] = names_out

            # --- SLUG ---
            # After names are set, derive slug from first available English name, regardless of original slug
            import re
            slug = None
            for nm in merged.get("names", []):
                en_field = nm.get("en")
                val = None
                if isinstance(en_field, dict):
                    val = en_field.get("value")
                elif isinstance(en_field, str):
                    val = en_field
                if val and isinstance(val, str) and val.strip() and val != "UNKNOWN":
                    # slugify: lowercase and replace non-alphanumerics with dash
                    slug_candidate = val.strip().lower()
                    slug_candidate = re.sub(r"[^a-z0-9]+", "-", slug_candidate)
                    slug_candidate = slug_candidate.strip("-")
                    slug = slug_candidate
                    break
            if slug:
                merged["slug"] = slug
                print(f"DEBUG: Updated slug from name: {slug}")

            # --- POSITIONS ---
            # Check for positions in sanitized or merged, always write to personal_details.positions
            positions_out = []
            # Prefer sanitized positions if present, else merged
            llm_positions = sanitized.get("positions") or merged.get("positions")
            if llm_positions:
                for pos in llm_positions:
                    # pos: { "ne":..., "en":... }
                    title_entry = {}
                    ne_val = pos.get("ne")
                    en_val = pos.get("en")
                    if isinstance(ne_val, dict) and "value" in ne_val:
                        title_entry["ne"] = ne_val
                    elif isinstance(ne_val, str):
                        title_entry["ne"] = {"value": ne_val, "provenance": "human"}
                    elif ne_val is not None:
                        title_entry["ne"] = {"value": str(ne_val), "provenance": "human"}
                    if isinstance(en_val, dict) and "value" in en_val:
                        title_entry["en"] = en_val
                    elif isinstance(en_val, str) and en_val.strip() != "":
                        title_entry["en"] = {"value": en_val, "provenance": "llm"}
                    elif en_val is not None and (isinstance(en_val, str) or isinstance(en_val, dict)):
                        if isinstance(en_val, str) and en_val.strip() == "":
                            title_entry["en"] = {"value": "UNKNOWN", "provenance": "llm"}
                        else:
                            title_entry["en"] = {"value": str(en_val), "provenance": "llm"}
                    else:
                        if ne_val:
                            title_entry["en"] = {"value": "UNKNOWN", "provenance": "llm"}
                    positions_out.append({"title": title_entry})
            # Place positions under "personal_details" as per entity schema
            if positions_out:
                if "personal_details" not in merged or not isinstance(merged["personal_details"], dict):
                    merged["personal_details"] = {}
                merged["personal_details"]["positions"] = positions_out
                # Optionally, remove top-level "positions" if present
                if "positions" in merged:
                    del merged["positions"]
                print(f"DEBUG: Injected {len(positions_out)} positions from LLM")

            print("DEBUG: LLM result slug:", merged.get("slug", "<no-slug>"))
            return merged

        except Exception:
            print("ERROR during translation:", traceback.format_exc())
            raise


# Small utility to run a directory sample (mimics earlier run_sample_parallel behavior)
def run_sample(limit: int = 5, src_dir: str = "data/pre_normalized/person", out_dir: str = "entity-db/entity_bilingual/person"):
    src_path = Path(src_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    translator = OpenAIBilingualPerson()
    files = sorted(src_path.glob("*.json"))[:limit]
    for fp in files:
        data = json.loads(fp.read_text(encoding="utf-8"))
        try:
            result = translator.translate(data)
            out_fp = out_path / f"{result.get('slug','unknown')}.json"
            out_fp.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
            print("OK", fp.name, "→", out_fp.name)
        except Exception as e:
            print("ERR", fp.name, str(e))


def run_sample_parallel(limit: int = 5, max_workers: int = 8):
    src_dir = Path("data/pre_normalized/person")
    out_dir = Path("entity-db/entity_bilingual/person")
    out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(src_dir.glob("*.json"))[:limit]
    translator = OpenAIBilingualPerson()

    def process_file(fp):
        try:
            data = json.loads(fp.read_text(encoding="utf-8"))
            result = translator.translate(data)
            out_path = out_dir / f"{result.get('slug', 'unknown')}.json"
            out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
            return fp.name, out_path.name, None
        except Exception as e:
            return fp.name, None, str(e)

    results = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_file = {executor.submit(process_file, fp): fp for fp in files}
        for future in as_completed(future_to_file):
            results.append(future.result())

    for fname, outname, err in results:
        if err:
            print(f"ERR {fname}: {err}")
        else:
            print(f"OK  {fname} → {outname}")

if __name__ == "__main__":
    run_sample(limit=1)