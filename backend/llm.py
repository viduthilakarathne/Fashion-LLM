"""
LLM Layer — Gemini-powered intent parsing and rationale generation.
Falls back gracefully if no API key is provided.
"""
import os
import json
import re
from typing import Dict, List, Optional

# ─── Gemini client ─────────────────────────────────────────────────────────────
try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
_model = None


def _get_model():
    global _model, GEMINI_AVAILABLE
    if _model:
        return _model
    if not GEMINI_AVAILABLE or not GEMINI_API_KEY:
        return None
    try:
        genai.configure(api_key=GEMINI_API_KEY)
        _model = genai.GenerativeModel("gemini-1.5-flash")
        return _model
    except Exception as e:
        print(f"[LLM] Gemini init failed: {e}")
        return None


# ─── Intent Parsing ─────────────────────────────────────────────────────────────
PARSE_PROMPT = """You are a fashion assistant AI. Parse the user message and extract structured intent as JSON.

User message: "{message}"

Return ONLY valid JSON (no markdown, no explanation) with these fields:
{{
  "gender": "men" or "women",
  "age": integer (default 25 if not mentioned),
  "occasion": one of [office, party, casual, wedding, festive, vacation, sports, winter],
  "wear_type": "western" or "ethnic" or "" (leave blank if unsure),
  "style_keywords": [list of style descriptors mentioned],
  "query_summary": "a short cleaned reformulation of the user intent"
}}

Be smart:
- "business meeting" → office
- "beach vacation" → vacation  
- "shaadi" → wedding (ethnic)
- "date night" → party
- "gym" → sports
- "smart casual" → casual
- If gender is ambiguous, default to "men".
"""

_FALLBACK_KEYWORDS = {
    "office": ["office", "work", "business", "meeting", "formal", "interview", "professional"],
    "party":  ["party", "club", "night out", "date", "dinner date", "evening"],
    "casual": ["casual", "day out", "mall", "weekend", "chill", "relaxed"],
    "wedding": ["wedding", "shaadi", "baraat", "reception", "nikah", "marriage"],
    "festive": ["diwali", "eid", "festival", "puja", "festive", "celebrate"],
    "vacation": ["vacation", "beach", "holiday", "travel", "trip", "resort"],
    "sports":  ["gym", "workout", "sport", "running", "exercise", "athleisure"],
    "winter":  ["winter", "cold", "snow", "layer", "jacket"],
}


def parse_intent(message: str) -> Dict:
    """Parse user intent using Gemini if available, else rule-based fallback."""
    model = _get_model()
    if model:
        try:
            prompt = PARSE_PROMPT.format(message=message)
            response = model.generate_content(prompt)
            text = response.text.strip()
            # Remove markdown fences if present
            text = re.sub(r"^```(?:json)?\s*", "", text)
            text = re.sub(r"\s*```$", "", text)
            parsed = json.loads(text)
            # Sanitize
            parsed.setdefault("gender", "men")
            parsed.setdefault("age", 25)
            parsed.setdefault("occasion", "casual")
            parsed.setdefault("wear_type", "")
            parsed.setdefault("style_keywords", [])
            parsed.setdefault("query_summary", message)
            return parsed
        except Exception as e:
            print(f"[LLM] Gemini parse error: {e}")

    # ── Rule-based fallback ──────────────────────────────────────────────────
    msg = message.lower()
    occasion = "casual"
    for occ, kws in _FALLBACK_KEYWORDS.items():
        if any(kw in msg for kw in kws):
            occasion = occ
            break

    gender = "women" if any(w in msg for w in ["women", "woman", "female", "girl", "her", "she"]) else "men"

    wear_type = ""
    if occasion in ("wedding", "festive") or any(w in msg for w in ["ethnic", "kurta", "saree", "sherwani", "salwar"]):
        wear_type = "ethnic"
    elif any(w in msg for w in ["western", "jeans", "shirt", "dress", "blazer"]):
        wear_type = "western"

    age = 25
    age_match = re.search(r"(\d{1,2})\s*(?:year|yr)", msg)
    if age_match:
        age = int(age_match.group(1))

    return {
        "gender": gender,
        "age": age,
        "occasion": occasion,
        "wear_type": wear_type,
        "style_keywords": [],
        "query_summary": message,
    }


# ─── Rationale Generation ───────────────────────────────────────────────────────
RATIONALE_PROMPT = """You are a personal stylist AI. Generate a warm, concise outfit rationale (3-4 sentences).

Outfit context:
- Gender: {gender}
- Occasion: {occasion}
- Theme: {theme}
- Items: {items}

Explain WHY this combination works — mention color harmony, style codes, occasion-fit, and any notable design detail.
Write in 2nd person ("This combination..." or "The navy blazer..."). Be specific to the actual items, not generic.
"""


def generate_rationale(outfit: Dict) -> str:
    """Generate LLM-powered rationale or return existing one."""
    # If curated outfit already has a good rationale, return it
    existing = outfit.get("rationale", "")
    if existing and len(existing) > 60:
        return existing

    model = _get_model()
    if not model:
        return existing or _template_rationale(outfit)

    items_text = ", ".join(
        f"{i.get('name','')} ({i.get('category_label','')})"
        for i in outfit.get("items", [])
    )
    try:
        prompt = RATIONALE_PROMPT.format(
            gender=outfit.get("gender", ""),
            occasion=outfit.get("occasion", ""),
            theme=outfit.get("theme", ""),
            items=items_text,
        )
        resp = model.generate_content(prompt)
        return resp.text.strip()
    except Exception as e:
        print(f"[LLM] Rationale error: {e}")
        return existing or _template_rationale(outfit)


def _template_rationale(outfit: Dict) -> str:
    items = outfit.get("items", [])
    names = [i.get("name", "piece") for i in items[:3]]
    occ = outfit.get("occasion", "occasion")
    gender = outfit.get("gender", "")
    if len(names) == 0:
        return "A curated outfit recommendation for you."
    joined = f"{names[0]}" + (f" paired with {names[1]}" if len(names) > 1 else "")
    return (
        f"{joined} creates a cohesive {occ} look. "
        f"The colour palette and silhouette choices are balanced for a {gender}'s {occ} outfit, "
        f"ensuring both style and comfort."
    )


# ─── Conversational Chat ────────────────────────────────────────────────────────
CHAT_HISTORY: List[Dict] = []

SYSTEM_PROMPT = """You are StyleAI, a warm and knowledgeable AI fashion stylist. 
You help users build complete outfit recommendations. 
Keep responses concise, friendly, and actionable.
When you have outfit data to show, say "Here is your outfit recommendation!" and the UI will display the cards.
If the user asks something non-fashion related, politely redirect them."""


def chat_response(user_message: str, outfit_context: Optional[Dict] = None) -> str:
    """Generate a conversational response, optionally informed by a recommended outfit."""
    model = _get_model()
    if not model:
        return _chat_fallback(user_message, outfit_context)

    context_text = ""
    if outfit_context:
        items_text = ", ".join(
            i.get("name", "") for i in outfit_context.get("items", [])
        )
        context_text = (
            f"\n\n[OUTFIT RECOMMENDED]: {outfit_context.get('theme', '')} — {items_text}"
            f"\nRationale: {outfit_context.get('rationale', '')}"
        )

    full_prompt = f"{SYSTEM_PROMPT}{context_text}\n\nUser: {user_message}\nStyleAI:"
    try:
        resp = model.generate_content(full_prompt)
        return resp.text.strip()
    except Exception as e:
        print(f"[LLM] Chat error: {e}")
        return _chat_fallback(user_message, outfit_context)


def _chat_fallback(message: str, outfit: Optional[Dict]) -> str:
    if outfit:
        items = [i.get("name", "") for i in outfit.get("items", [])]
        names_str = " and ".join(items[:3]) + (f" and {len(items)-3} more" if len(items) > 3 else "")
        return (
            f"Here is your outfit recommendation! "
            f"I've put together a **{outfit.get('theme','')}** look featuring {names_str}. "
            f"{outfit.get('rationale', '')}"
        )
    return (
        "I'm here to help you find the perfect outfit! "
        "Tell me about the occasion, your style preference, or upload a piece you already have."
    )
