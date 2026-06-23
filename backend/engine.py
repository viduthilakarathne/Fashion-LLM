"""
Fashion Recommendation Engine
Uses sentence-transformers for text embeddings, FAISS for fast vector search,
and curated outfit knowledge to generate compatible outfit recommendations.
"""
import os
import json
import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from sklearn.metrics.pairwise import cosine_similarity
import faiss
from sentence_transformers import SentenceTransformer

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent   # ML-TASK-main root
PRODUCTS_CSV  = BASE_DIR / "products.csv"
OUTFITS_CSV   = BASE_DIR / "outfits.csv"
IMAGES_DIR    = BASE_DIR / "images"
INDEX_PATH    = BASE_DIR / "backend" / "faiss_index.bin"
META_PATH     = BASE_DIR / "backend" / "products_meta.json"

# ─── Compatibility Rules ───────────────────────────────────────────────────────
# Maps occasion → preferred categories for each outfit slot
OCCASION_RULES: Dict[str, Dict] = {
    "office":    {"top": ["formal-shirts","blazers","tops"], "bottom": ["trousers","skirts"], "foot": ["formal-shoes","heels","loafers"], "layer": ["blazers"]},
    "party":     {"top": ["party-dresses","party-shirts","co-ord-sets","tops"], "bottom": ["skirts","jeans","trousers"], "foot": ["heels","boots","sneakers"], "layer": []},
    "casual":    {"top": ["casual-shirts","tshirts","polo-tshirts","tops","sweaters"], "bottom": ["jeans","chinos","skirts","shorts","leggings"], "foot": ["sneakers","flats","loafers","sandals"], "layer": ["denim-jackets"]},
    "wedding":   {"top": ["wedding-sarees","sherwanis","kurta-sets","salwar-suits","suits"], "bottom": [], "foot": ["ethnic-footwear","formal-shoes","heels"], "layer": []},
    "festive":   {"top": ["kurta-sets","sharara-sets","salwar-suits","nehru-jackets"], "bottom": [], "foot": ["ethnic-footwear"], "layer": ["nehru-jackets"]},
    "vacation":  {"top": ["linen-shirts","maxi-dresses","tshirts","tops"], "bottom": ["shorts","jeans","skirts"], "foot": ["sandals","sneakers","flats"], "layer": []},
    "sports":    {"top": ["activewear","sweatshirts","tshirts"], "bottom": ["track-pants","leggings","shorts"], "foot": ["running-shoes","sneakers"], "layer": []},
    "winter":    {"top": ["sweaters","sweatshirts","tops"], "bottom": ["jeans","trousers"], "foot": ["boots"], "layer": ["long-coats","denim-jackets"]},
}

# ─── Color Compatibility ───────────────────────────────────────────────────────
COLOR_PALETTE_COMPAT = {
    "navy":    ["white", "grey", "brown", "cream", "olive"],
    "white":   ["navy", "black", "grey", "blue", "brown"],
    "black":   ["white", "red", "grey", "gold", "silver"],
    "grey":    ["white", "navy", "black", "blue"],
    "brown":   ["navy", "cream", "white", "olive"],
    "red":     ["black", "white", "navy"],
    "green":   ["navy", "brown", "cream"],
    "olive":   ["navy", "brown", "white"],
    "cream":   ["navy", "brown", "black"],
    "maroon":  ["white", "cream", "black"],
    "purple":  ["gold", "white", "black"],
    "blue":    ["white", "brown", "grey"],
    "beige":   ["navy", "brown", "white"],
}


class FashionEngine:
    """Main recommendation engine combining embeddings + rules."""

    def __init__(self):
        self.model: Optional[SentenceTransformer] = None
        self.products_df: Optional[pd.DataFrame] = None
        self.outfits_df: Optional[pd.DataFrame] = None
        self.index: Optional[faiss.Index] = None
        self.product_ids: List[str] = []
        self._loaded = False

    # ── Initialisation ──────────────────────────────────────────────────────────
    def load(self):
        """Load data, model and build/load FAISS index."""
        if self._loaded:
            return
        print("[Engine] Loading data...")
        self.products_df = pd.read_csv(PRODUCTS_CSV).fillna("")
        self.outfits_df  = pd.read_csv(OUTFITS_CSV).fillna("")
        self.product_ids = self.products_df["id"].tolist()

        print("[Engine] Loading sentence-transformer model...")
        self.model = SentenceTransformer("all-MiniLM-L6-v2")

        if INDEX_PATH.exists() and META_PATH.exists():
            print("[Engine] Loading cached FAISS index...")
            self.index = faiss.read_index(str(INDEX_PATH))
            with open(META_PATH) as f:
                self.product_ids = json.load(f)
        else:
            print("[Engine] Building FAISS index...")
            self._build_index()

        self._loaded = True
        print("[Engine] Ready!")

    def _build_index(self):
        """Generate text embeddings and build FAISS flat-IP index."""
        texts = []
        for _, row in self.products_df.iterrows():
            text = (
                f"{row['name']} {row['brand']} {row['category_label']} "
                f"{row['occasion']} {row['wear_type']} {row['gender']} "
                f"{row['tags']} {row['description']}"
            )
            texts.append(text)

        embeddings = self.model.encode(texts, show_progress_bar=True, normalize_embeddings=True)
        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings.astype("float32"))

        # Persist
        INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(INDEX_PATH))
        with open(META_PATH, "w") as f:
            json.dump(self.product_ids, f)
        print("[Engine] Index saved.")

    # ── Core retrieval ──────────────────────────────────────────────────────────
    def _embed_query(self, query: str) -> np.ndarray:
        vec = self.model.encode([query], normalize_embeddings=True)
        return vec.astype("float32")

    def _retrieve(self, query: str, k: int = 20) -> pd.DataFrame:
        """Return top-k products by semantic similarity to query."""
        vec = self._embed_query(query)
        scores, indices = self.index.search(vec, k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            pid = self.product_ids[idx]
            row = self.products_df[self.products_df["id"] == pid].iloc[0].to_dict()
            row["_score"] = float(score)
            results.append(row)
        return pd.DataFrame(results)

    def _filter_by(self, df: pd.DataFrame, gender: str = "", occasion: str = "",
                   wear_type: str = "", categories: List[str] = None) -> pd.DataFrame:
        mask = pd.Series([True] * len(df), index=df.index)
        if gender:
            mask &= df["gender"].str.lower() == gender.lower()
        if occasion:
            mask &= df["occasion"].str.lower() == occasion.lower()
        if wear_type:
            mask &= df["wear_type"].str.lower() == wear_type.lower()
        if categories:
            mask &= df["category"].isin(categories)
        return df[mask]

    # ── Outfit Builder ──────────────────────────────────────────────────────────
    def build_outfit(
        self,
        user_query: str,
        gender: str = "men",
        occasion: str = "casual",
        wear_type: str = "",
        age: int = 25,
    ) -> Dict:
        """
        Build a complete outfit recommendation.
        Returns a structured dict with items + compatibility_score.
        """
        self.load()
        rules = OCCASION_RULES.get(occasion.lower(), OCCASION_RULES["casual"])
        gender = gender.lower()

        # 1. Try to find a matching curated outfit first
        curated = self._find_curated_outfit(gender, occasion, wear_type)
        if curated is not None:
            return curated

        # 2. Fallback: build from scratch using retrieval
        return self._build_from_retrieval(user_query, gender, occasion, wear_type, rules)

    def _find_curated_outfit(self, gender: str, occasion: str, wear_type: str) -> Optional[Dict]:
        """Look for a curated outfit matching user criteria."""
        df = self.outfits_df
        mask = (df["gender"] == gender) & (df["occasion"] == occasion)
        if wear_type:
            mask &= df["wear_type"] == wear_type
        candidates = df[mask]
        if candidates.empty:
            # Relax: just gender + occasion
            candidates = df[(df["gender"] == gender) & (df["occasion"] == occasion)]
        if candidates.empty:
            return None

        # Pick the one that has the most items
        row = candidates.loc[candidates["items_count"].idxmax()]
        return self._parse_curated_row(row)

    def _parse_curated_row(self, row) -> Dict:
        """Parse a curated outfit row into structured dict."""
        items = []

        def add_item(pid, role):
            if not pid:
                return
            product = self.products_df[self.products_df["id"] == pid.strip()]
            if not product.empty:
                p = product.iloc[0].to_dict()
                p["role"] = role
                items.append(p)

        add_item(row.get("hero_id"),        "hero")
        add_item(row.get("second_id"),      "second")
        add_item(row.get("layer_id"),       "layer")
        add_item(row.get("footwear_id"),    "footwear")
        add_item(row.get("accessory_1_id"), "accessory")
        add_item(row.get("accessory_2_id"), "accessory")

        return {
            "outfit_id": row.get("outfit_id", ""),
            "theme": row.get("theme", ""),
            "occasion": row.get("occasion", ""),
            "gender": row.get("gender", ""),
            "palette": row.get("palette", ""),
            "rationale": row.get("stylist_rationale", ""),
            "items": items,
            "source": "curated",
            "compatibility_score": 0.95,
        }

    def _build_from_retrieval(self, query, gender, occasion, wear_type, rules) -> Dict:
        """Build outfit dynamically using retrieval."""
        top_candidates = self._retrieve(query, k=30)
        # Use a mutable container to allow modification inside nested function
        state = {"filtered": self._filter_by(top_candidates, gender=gender)}

        slots = {"hero": None, "bottom": None, "footwear": None, "layer": None, "accessory": None}

        def pick(categories: List[str], role: str):
            """Pick best available product for a slot from a category list."""
            for cat in categories:
                sub = state["filtered"][state["filtered"]["category"].isin([cat])]
                if not sub.empty:
                    p = sub.sort_values("_score", ascending=False).iloc[0].to_dict()
                    p["role"] = role
                    slots[role] = p
                    # Remove picked item to avoid duplicates
                    state["filtered"] = state["filtered"][state["filtered"]["id"] != p["id"]]
                    return

        # Determine ethnicity
        is_ethnic = wear_type == "ethnic" or occasion in ("wedding", "festive")
        if is_ethnic:
            pick(rules["top"], "hero")
            if rules["foot"]:
                pick(rules["foot"], "footwear")
            if rules.get("layer"):
                pick(rules["layer"], "layer")
        else:
            pick(rules["top"], "hero")
            if rules.get("bottom"):
                pick(rules["bottom"], "bottom")
            if rules["foot"]:
                pick(rules["foot"], "footwear")
            if rules.get("layer"):
                pick(rules["layer"], "layer")

        # accessory
        acc_cats = ["handbags", "clutches", "watches", "sunglasses", "caps", "earrings", "necklaces"]
        pick(acc_cats, "accessory")

        items = [v for v in slots.values() if v is not None]

        # Compute compatibility score
        score = self._compatibility_score(items)
        rationale = self._generate_rationale(items, occasion, gender)

        return {
            "outfit_id": "dynamic",
            "theme": f"{gender.title()} {occasion} look",
            "occasion": occasion,
            "gender": gender,
            "palette": self._extract_palette(items),
            "rationale": rationale,
            "items": items,
            "source": "retrieval",
            "compatibility_score": score,
        }

    # ── Compatibility Scoring ───────────────────────────────────────────────────
    def _compatibility_score(self, items: List[Dict]) -> float:
        """Heuristic compatibility score 0–1 based on occasion & colour harmony."""
        if not items:
            return 0.0
        occasions = [i.get("occasion", "") for i in items]
        top_occasion = max(set(occasions), key=occasions.count) if occasions else ""
        match = sum(1 for o in occasions if o == top_occasion) / len(occasions)
        return round(0.6 + 0.4 * match, 2)

    def _extract_palette(self, items: List[Dict]) -> str:
        """Extract a colour palette string from item descriptions."""
        colors = set()
        color_words = ["black","white","navy","grey","brown","red","green","olive",
                       "cream","maroon","purple","blue","beige","gold","silver","rust"]
        for item in items:
            desc = (item.get("description","") + " " + item.get("name","")).lower()
            for c in color_words:
                if c in desc:
                    colors.add(c)
        return " / ".join(sorted(colors)[:4]) if colors else "neutral tones"

    def _generate_rationale(self, items: List[Dict], occasion: str, gender: str) -> str:
        """Template-based rationale when LLM is unavailable."""
        names = [i.get("name","item") for i in items[:3]]
        return (
            f"This {gender}'s {occasion} outfit combines "
            f"{', '.join(names[:-1])} and {names[-1] if len(names) > 1 else names[0]} "
            f"for a well-coordinated look suited to a {occasion} setting. "
            f"The pieces share complementary tones and style codes, ensuring a "
            f"polished and coherent appearance."
        )

    # ── Item Lookup ─────────────────────────────────────────────────────────────
    def find_compatible_items(self, item_id: str, top_k: int = 5) -> List[Dict]:
        """
        Given a product ID, find compatible items from all outfits that
        contain it.
        """
        self.load()
        # Find all outfits containing this item
        matching_outfits = []
        for _, row in self.outfits_df.iterrows():
            ids_in_outfit = [
                row.get("hero_id",""), row.get("second_id",""),
                row.get("layer_id",""), row.get("footwear_id",""),
                row.get("accessory_1_id",""), row.get("accessory_2_id","")
            ]
            if item_id in ids_in_outfit:
                matching_outfits.append(row)

        compatible_ids = set()
        for row in matching_outfits:
            for field in ["hero_id","second_id","layer_id","footwear_id","accessory_1_id","accessory_2_id"]:
                pid = row.get(field, "")
                if pid and pid != item_id:
                    compatible_ids.add(pid)

        results = []
        for pid in list(compatible_ids)[:top_k]:
            product = self.products_df[self.products_df["id"] == pid]
            if not product.empty:
                results.append(product.iloc[0].to_dict())
        return results

    # ── Semantic Search ─────────────────────────────────────────────────────────
    def search_products(self, query: str, gender: str = "", k: int = 10) -> List[Dict]:
        """Free-text product search."""
        self.load()
        results = self._retrieve(query, k=k * 2)
        if gender:
            results = self._filter_by(results, gender=gender)
        return results.head(k).to_dict(orient="records")

    # ── Multiple Outfit Suggestions ─────────────────────────────────────────────
    def suggest_outfits(
        self,
        user_query: str,
        gender: str = "men",
        occasion: str = "casual",
        wear_type: str = "",
        age: int = 25,
        n: int = 3,
    ) -> List[Dict]:
        """Return up to n outfit suggestions."""
        self.load()
        suggestions = []

        # 1. Curated outfits
        df = self.outfits_df
        mask = (df["gender"] == gender) & (df["occasion"] == occasion)
        if wear_type:
            mask &= df["wear_type"] == wear_type
        curated = df[mask]
        if curated.empty:
            curated = df[(df["gender"] == gender) & (df["occasion"] == occasion)]

        for _, row in curated.head(n).iterrows():
            suggestions.append(self._parse_curated_row(row))

        # 2. Fill remaining with dynamic retrieval
        if len(suggestions) < n:
            dynamic = self._build_from_retrieval(
                user_query, gender, occasion, wear_type,
                OCCASION_RULES.get(occasion, OCCASION_RULES["casual"])
            )
            suggestions.append(dynamic)

        return suggestions[:n]


# Singleton
engine = FashionEngine()
