"""
FastAPI Backend — AI Fashion Outfit Recommendation System
"""
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
from typing import Optional, List
import os
from pathlib import Path

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent   # ML-TASK-main root
FRONTEND_DIR = BASE_DIR / "frontend"
IMAGES_DIR    = BASE_DIR / "images"

from engine import engine
from llm import parse_intent, generate_rationale, chat_response

# ─── App Setup ─────────────────────────────────────────────────────────────────
app = FastAPI(
    title="StyleAI – Fashion Recommendation API",
    description="AI-powered outfit recommendations using FAISS embeddings + Gemini LLM",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve product images
if IMAGES_DIR.exists():
    app.mount("/images", StaticFiles(directory=str(IMAGES_DIR)), name="images")


# ─── Pydantic Models ────────────────────────────────────────────────────────────
class ChatRequest(BaseModel):
    message: str
    gender: Optional[str] = ""
    age: Optional[int] = 25

class OutfitRequest(BaseModel):
    gender: str = "men"
    occasion: str = "casual"
    wear_type: str = ""
    age: int = 25
    style_preference: str = ""

class CompatibilityRequest(BaseModel):
    item_id: str


# ─── Startup ────────────────────────────────────────────────────────────────────
@app.on_event("startup")
async def startup_event():
    """Pre-load the engine on startup."""
    try:
        engine.load()
        print("[Startup] Fashion Engine loaded successfully")
    except Exception as e:
        print(f"[Startup] Engine load warning: {e}")


# ─── Routes ─────────────────────────────────────────────────────────────────────
@app.get("/")
async def root():
    index = FRONTEND_DIR / "index.html"
    if index.exists():
        return FileResponse(str(index))
    return {"message": "StyleAI Fashion API", "docs": "/docs"}


@app.get("/style.css")
async def style_css():
    css = FRONTEND_DIR / "style.css"
    if css.exists():
        return FileResponse(str(css), media_type="text/css")
    raise HTTPException(status_code=404, detail="style.css not found")


@app.get("/app.js")
async def app_js():
    js = FRONTEND_DIR / "app.js"
    if js.exists():
        return FileResponse(str(js), media_type="application/javascript")
    raise HTTPException(status_code=404, detail="app.js not found")


@app.get("/health")
async def health():
    return {"status": "ok", "engine_loaded": engine._loaded}


@app.post("/api/chat")
async def chat(req: ChatRequest):
    """
    Main conversational endpoint.
    1. Parse intent from natural language
    2. Build outfit recommendation
    3. Generate LLM rationale
    4. Return structured response
    """
    try:
        # Step 1: Parse intent
        intent = parse_intent(req.message)

        # Override gender/age if provided in request
        if req.gender:
            intent["gender"] = req.gender
        if req.age:
            intent["age"] = req.age

        # Step 2: Get outfit suggestions
        outfits = engine.suggest_outfits(
            user_query=req.message,
            gender=intent["gender"],
            occasion=intent["occasion"],
            wear_type=intent["wear_type"],
            age=intent.get("age", 25),
            n=2,
        )

        # Step 3: Enrich with LLM rationale
        for outfit in outfits:
            outfit["rationale"] = generate_rationale(outfit)

        # Step 4: Chat response
        primary_outfit = outfits[0] if outfits else None
        reply = chat_response(req.message, primary_outfit)

        return {
            "reply": reply,
            "intent": intent,
            "outfits": outfits,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/outfit")
async def get_outfit(req: OutfitRequest):
    """Direct outfit recommendation by profile."""
    try:
        outfits = engine.suggest_outfits(
            user_query=f"{req.gender} {req.occasion} {req.style_preference}",
            gender=req.gender,
            occasion=req.occasion,
            wear_type=req.wear_type,
            age=req.age,
            n=3,
        )
        for outfit in outfits:
            outfit["rationale"] = generate_rationale(outfit)
        return {"outfits": outfits}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/compatible")
async def get_compatible(req: CompatibilityRequest):
    """Find items compatible with a given product."""
    try:
        items = engine.find_compatible_items(req.item_id, top_k=5)
        return {"compatible_items": items}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/search")
async def search(
    q: str = Query(..., description="Search query"),
    gender: str = Query("", description="Filter by gender"),
    k: int = Query(10, description="Number of results"),
):
    """Semantic product search."""
    try:
        results = engine.search_products(q, gender=gender, k=k)
        return {"results": results, "count": len(results)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/products")
async def list_products(
    gender: str = "",
    occasion: str = "",
    category: str = "",
):
    """List all products with optional filters."""
    engine.load()
    df = engine.products_df.copy()
    if gender:
        df = df[df["gender"] == gender]
    if occasion:
        df = df[df["occasion"] == occasion]
    if category:
        df = df[df["category"] == category]
    return {"products": df.to_dict(orient="records"), "count": len(df)}


@app.get("/api/outfits")
async def list_outfits(gender: str = "", occasion: str = ""):
    """List all curated outfits."""
    engine.load()
    df = engine.outfits_df.copy()
    if gender:
        df = df[df["gender"] == gender]
    if occasion:
        df = df[df["occasion"] == occasion]
    # Parse to enriched format
    result = []
    for _, row in df.iterrows():
        outfit = engine._parse_curated_row(row)
        result.append(outfit)
    return {"outfits": result, "count": len(result)}


@app.get("/api/dataset-stats")
async def dataset_stats():
    """Dataset analysis endpoint."""
    engine.load()
    df = engine.products_df
    outfits_df = engine.outfits_df

    return {
        "total_products": len(df),
        "total_outfits": len(outfits_df),
        "by_gender": df["gender"].value_counts().to_dict(),
        "by_occasion": df["occasion"].value_counts().to_dict(),
        "by_wear_type": df["wear_type"].value_counts().to_dict(),
        "by_category": df["category"].value_counts().to_dict(),
        "brands": df["brand"].nunique(),
        "price_range": {
            "min": float(df["price_inr"].replace("", 0).astype(float).min()),
            "max": float(df["price_inr"].replace("", 0).astype(float).max()),
            "avg": float(df["price_inr"].replace("", 0).astype(float).mean()),
        },
        "sources": ["ajio", "myntra", "nykaa"],
        "outfit_occasions": outfits_df["occasion"].value_counts().to_dict(),
    }
