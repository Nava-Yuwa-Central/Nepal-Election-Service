# file: nes/scraping/llm/llm_entity_translator.py

import json
import os
import traceback
from typing import List, Optional, Literal
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field, constr, conint
from concurrent.futures import ThreadPoolExecutor, as_completed

Slug = constr(pattern=r"^[a-z0-9\\-]+$", strip_whitespace=True, to_lower=True)
NepaliText = constr(min_length=0)
EnglishText = constr(min_length=0)

class BText(BaseModel):
    en: EnglishText = Field("", description="English or romanized Nepali")
    ne: NepaliText  = Field("", description="Nepali (Devanagari)")

class NameBi(BaseModel):
    kind: Literal["DEFAULT", "ALIAS", "FORMAL", "SHORT"] = Field("DEFAULT", description="Name category")
    en: EnglishText = Field(..., description="English/romanized name")
    ne: NepaliText  = Field(..., description="Nepali name (Devanagari)")

class Candidacy(BaseModel):
    candidate_id: Optional[conint(ge=0)] = Field(None, description="EC candidate ID")
    sc_constituency_id: Optional[str] = Field(None, description="State constituency ID")
    center_constituency_id: Optional[str] = Field(None, description="Center constituency ID")
    votes_received: Optional[conint(ge=0)] = Field(None, description="Total votes")
    symbol_name: Optional[BText] = Field(None, description="Symbol name (bi)")
    symbol_id: Optional[conint(ge=0)] = Field(None, description="Symbol ID")
    serial_no: Optional[conint(ge=0)] = Field(None, description="Record serial number")
    election_year: Optional[conint(ge=1900)] = Field(None, description="Election year (B.S.)")
    rank: Optional[str] = Field(None, description="Rank text from source")
    political_party: Optional[BText] = Field(None, description="Party (bi)")
    political_party_slug: Optional[Slug] = Field(None, description="Party ASCII slug")
    remarks: Optional[BText] = Field(None, description="Remarks/status (bi)")

class PersonAttributesBi(BaseModel):
    age: Optional[conint(ge=0, le=130)] = Field(None, description="Age (years)")
    dob_bs: Optional[str] = Field(None, description="DOB in B.S. (YYYY.MM.DD)")
    gender: Optional[BText] = Field(None, description="Gender (bi)")
    district: Optional[BText] = Field(None, description="District (bi)")
    district_code: Optional[conint(ge=0)] = Field(None, description="District code")
    state: Optional[BText] = Field(None, description="Province/State (bi)")
    state_code: Optional[conint(ge=0)] = Field(None, description="Province/State code")
    citizenship_district: Optional[BText] = Field(None, description="Citizenship district (bi)")
    father_name: Optional[BText] = Field(None, description="Father’s name (bi)")
    spouse_name: Optional[BText] = Field(None, description="Spouse’s name (bi)")
    qualification: Optional[BText] = Field(None, description="Highest qualification (bi)")
    experience: Optional[BText] = Field(None, description="Experience summary (bi)")
    institute: Optional[BText] = Field(None, description="Institute/University (bi)")
    address: Optional[BText] = Field(None, description="Address (bi)")

class PersonBilingual(BaseModel):
    slug: Slug = Field(..., description="Model-generated ASCII slug (romanized Nepali)")
    names: List[NameBi] = Field(..., min_items=1, description="Bilingual names; first is default")
    attributes: PersonAttributesBi = Field(..., description="Person attributes (non-EC)")
    candidacy: Optional[Candidacy] = Field(None, description="Election candidacy info")

def _tool_schema():
    return {
        "type": "function",
        "function": {
            "name": "produce_person_bilingual",
            "description": "Return a PersonBilingual object with bilingual (ne/en) fields and a romanized ASCII slug.",
            "parameters": PersonBilingual.model_json_schema(),
        },
    }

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

    def translate(self, person_source: dict) -> PersonBilingual:
        system_msg = (
            "You are a bilingual (Nepali/English) JSON object normalizer. "
            "Return ONLY via the provided tool with a complete PersonBilingual object."
        )
        user_msg = (
            "Convert this person JSON into bilingual fields for Nepali and English. "
            "For the slug generate a safe ASCII romanized Nepali equivalent. "
            f"INPUT_PERSON_JSON:\n{json.dumps(person_source, ensure_ascii=False)}"
        )

        messages = [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg}
        ]

        print(f"DEBUG: Sending model request for source slug maybe {person_source.get('slug', '<no-slug>')}")

        resp = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            tools=[_tool_schema()],
            tool_choice={"type":"function","function":{"name":"produce_person_bilingual"}}
        )

        choice = resp.choices[0]
        msg = choice.message
        print(f"DEBUG: Received message from model: {msg}")

        # Robust tool_call parsing
        tool_calls = getattr(msg, "tool_calls", None)
        if tool_calls:
            for call in tool_calls:
                func = call.function
                if func.name == "produce_person_bilingual":
                    try:
                        args = json.loads(func.arguments)
                        result = PersonBilingual.model_validate(args)
                        print(f"DEBUG: Result slug: {result.slug}")
                        return result
                    except Exception as e:
                        print("ERROR: Validation failed:", e, "\nTraceback:", traceback.format_exc())
                        raise

        # Fallback to content
        content = getattr(msg, "content", None)
        if content:
            print(f"DEBUG: No tool_calls field; fallback to content: {content[:200]}")
            try:
                args = json.loads(content)
                result = PersonBilingual.model_validate(args)
                print(f"DEBUG: Result slug (fallback path): {result.slug}")
                return result
            except Exception as e:
                print("ERROR: Fallback content parse failed:", e, "\nTraceback:", traceback.format_exc())
                raise RuntimeError(f"No tool_calls and content not JSON: {e}")

        raise RuntimeError("Model did not return produce_person_bilingual tool call or valid JSON content")

def run_sample(limit: int = 5):
    src_dir = Path("entity-db/entity/person")
    out_dir = Path("entity-db/entity_bilingual/person")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"DEBUG: Working dir: {Path.cwd()}")
    print(f"DEBUG: Source dir: {src_dir.resolve()}")
    files = sorted(src_dir.glob("*.json"))
    print(f"DEBUG: Found source files: {[f.name for f in files][:limit]}")

    translator = OpenAIBilingualPerson()

    if not files:
        print("No person files found. Aborting.")
        return

    for fp in files[:limit]:
        print(f"DEBUG: Processing file {fp.name}")
        try:
            text = fp.read_text(encoding="utf-8")
            data = json.loads(text)
            print(f"DEBUG: Loaded JSON keys for {fp.name}: {list(data.keys())}")
            result = translator.translate(data)
            out_path = out_dir / f"{result.slug}.json"
            print(f"DEBUG: Will write to {out_path}")
            out_path.write_text(json.dumps(result.model_dump(), ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"OK  {fp.name} → {out_path.name}")
        except Exception as e:
            print(f"ERR {fp.name}: {e}")


def run_sample_parallel(limit: int = 5, max_workers: int = 8):
    """Process multiple JSON files in parallel using ThreadPoolExecutor."""
    src_dir = Path("entity-db/entity/person")
    out_dir = Path("entity-db/entity_bilingual/person")
    out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(src_dir.glob("*.json"))[:limit]
    translator = OpenAIBilingualPerson()

    def process_file(fp):
        try:
            data = json.loads(fp.read_text(encoding="utf-8"))
            result = translator.translate(data)
            out_path = out_dir / f"{result.slug}.json"
            out_path.write_text(json.dumps(result.model_dump(), ensure_ascii=False, indent=2), encoding="utf-8")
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

def test_model_call():
    print("=== Test model call ===")
    translator = OpenAIBilingualPerson()
    sample_person = {
        "names": [{"en": "Test Person", "ne": "टेस्ट पर्सन"}],
        "attributes": {},
        "slug": "test-person"
    }

    try:
        resp = translator.client.chat.completions.create(
            model=translator.model,
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "Return just a JSON object with slug and names from this input."}
            ]
            )
        choice = resp.choices[0]
        print("DEBUG: Model returned:", getattr(choice, "message", None) or choice.get("message"))
    except Exception as e:
        print("ERROR: Model call failed:", e)

if __name__ == "__main__":
    #test_model_call()
    #run_sample(limit=1)
    run_sample_parallel(limit=128, max_workers=8)

    