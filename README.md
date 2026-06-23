# StyleAI – AI Fashion Outfit Recommendation System
## Dare XAI ML & AI Engineer Intern Assignment

<div align="center">

![StyleAI Banner](https://img.shields.io/badge/StyleAI-Fashion%20AI%20Assistant-c084fc?style=for-the-badge&logo=sparkles)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?style=for-the-badge&logo=fastapi)
![FAISS](https://img.shields.io/badge/FAISS-Vector%20Search-blue?style=for-the-badge)
![Gemini](https://img.shields.io/badge/Gemini-LLM-4285F4?style=for-the-badge&logo=google)

</div>

---

## 🏗️ System Architecture

```
User Natural Language Query
         │
         ▼
┌─────────────────────┐
│   Gemini 1.5 Flash  │  ← Intent Parsing (gender, occasion, style)
│   LLM Layer         │    Falls back gracefully to rule-based NLP
└─────────┬───────────┘
          │
    ┌─────┴──────┐
    ▼            ▼
┌────────────┐  ┌──────────────────────┐
│ Sentence   │  │  Occasion-Aware      │
│ Transformers│  │  Compatibility Rules │
│ Embeddings │  │  (top/bottom/foot)   │
└────┬───────┘  └──────────┬───────────┘
     │                     │
     ▼                     ▼
┌─────────────────────────────────┐
│     FAISS IndexFlatIP           │
│  (Cosine Similarity Search)     │
└──────────────┬──────────────────┘
               │
               ▼
┌─────────────────────────────────┐
│    Outfit Assembler             │
│  Top + Bottom + Footwear +      │
│  Layer + Accessories            │
└──────────────┬──────────────────┘
               │
               ▼
┌─────────────────────────────────┐
│  Gemini Rationale Generation    │
│  (explainable recommendations)  │
└─────────────────────────────────┘
               │
               ▼
         Complete Outfit
      with Explanation Card
```

---

## 📁 Project Structure

```
ML-TASK-main/
├── backend/
│   ├── main.py          # FastAPI routes
│   ├── engine.py        # ML recommendation engine (FAISS + embeddings)
│   └── llm.py           # Gemini LLM integration
├── frontend/
│   ├── index.html       # Main UI
│   ├── style.css        # Premium dark-mode design
│   └── app.js           # Frontend logic
├── images/              # Product images (ajio/myntra/nykaa)
├── products.csv         # 69 product metadata records
├── outfits.csv          # 25 curated expert outfit combinations
├── curated25.xlsx       # Original styled outfits spreadsheet
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. (Optional) Set Gemini API Key
```bash
# Windows PowerShell
$env:GEMINI_API_KEY = "your_api_key_here"

# Or create a .env file
GEMINI_API_KEY=your_api_key_here
```
> Get a free key at https://aistudio.google.com

### 3. Run the backend
```bash
cd backend
uvicorn main:app --reload --port 8000
```

### 4. Open the frontend
Open `frontend/index.html` directly in your browser, OR visit:
```
http://localhost:8000
```

---

## 🧠 ML & AI Approach

### 1. Text Embeddings (Sentence Transformers)
- Model: **`all-MiniLM-L6-v2`** (384-dim, fast & accurate)
- Each product is embedded from: `name + brand + category + occasion + tags + description`
- Normalized embeddings for cosine similarity via dot product

### 2. Vector Search (FAISS)
- Index type: **`IndexFlatIP`** (exact inner-product / cosine similarity)
- Built once and cached to disk (`faiss_index.bin`)
- Supports nearest-neighbour retrieval for any query

### 3. Outfit Compatibility Engine
- **Curated Match**: First checks 25 expert outfits for exact gender+occasion match
- **Dynamic Retrieval**: Falls back to FAISS-based retrieval guided by:
  - Occasion-aware category rules (e.g., office → formal shirts + trousers + loafers)
  - Colour harmony matrix
  - Compatibility scoring (0–1 scale)

### 4. LLM Integration (Gemini 1.5 Flash)
- **Intent Parsing**: Converts natural language → `{gender, age, occasion, wear_type}`
- **Rationale Generation**: Explains *why* this outfit works
- **Graceful Fallback**: Works 100% without API key using rule-based NLP

### 5. Explainability
Every recommendation includes:
- Compatibility score (%)
- Colour palette
- Stylist rationale (curated or LLM-generated)
- Per-item role (hero/layer/footwear/accessory)

---

## 📊 Dataset Analysis

| Metric | Value |
|--------|-------|
| Total Products | 69 |
| Curated Outfits | 25 |
| Unique Brands | 40+ |
| Data Sources | Ajio, Myntra, Nykaa |
| Gender Split | ~50% Men / 50% Women |
| Occasions | office, party, casual, wedding, festive, vacation, sports, winter |
| Wear Types | western, ethnic |
| Price Range | ₹270 – ₹16,896 |

### Categories Available
- **Men**: Formal shirts, casual shirts, polo tees, chinos, trousers, jeans, suits, sherwanis, kurta sets, sweatshirts, track pants, shorts, denim jackets, loafers, formal shoes, boots, sandals, watches, caps
- **Women**: Party dresses, maxi dresses, co-ord sets, formal shirts, blazers, tops, jeans, skirts, trousers, leggings, sweaters, long coats, sarees, salwar suits, sharara sets, kurta sets, heels, sneakers, flats, boots, ethnic footwear, handbags, clutches, sunglasses, earrings, necklaces

### Known Challenges
- Small dataset (69 products, 25 outfits) limits diversity of dynamic recommendations
- Some products lack ratings/descriptions (metadata completeness varies)
- No size/fit information — recommendations are style-only

---

## 🔌 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/chat` | Conversational outfit recommendation |
| POST | `/api/outfit` | Direct profile-based recommendation |
| POST | `/api/compatible` | Find items compatible with a product |
| GET  | `/api/search?q=` | Semantic product search |
| GET  | `/api/products` | List all products (filterable) |
| GET  | `/api/outfits` | List curated outfits (filterable) |
| GET  | `/api/dataset-stats` | Dataset analytics |
| GET  | `/health` | API health check |
| GET  | `/docs` | Interactive Swagger UI |

---

## 💬 Example Interactions

```
User: "I need an outfit for a business meeting"
→ Intent: {gender: men, occasion: office, wear_type: western}
→ Outfit: White Formal Shirt + Grey Slim Trousers + Brown Loafers + Steel Watch
→ Rationale: "The white shirt anchors a clean office look; grey trousers provide neutral authority..."

User: "I'm a 22-year-old female looking for a casual summer outfit"
→ Intent: {gender: women, age: 22, occasion: casual}
→ Outfit: Floral Peplum Top + Light Jeans + White Sneakers + Black Sling + Sunglasses
→ Rationale: "Cream floral peplum with light wide-leg jeans is effortlessly breezy..."

User: "Suggest an ethnic wedding look for women"
→ Intent: {gender: women, occasion: wedding, wear_type: ethnic}
→ Outfit: Red Banarasi Silk Saree + Gold Juttis + Gold Jewellery Set + Gold Potli Clutch
```

---

## 🔮 Future Improvements

1. **Larger Dataset**: Integrate full catalogue from Ajio/Myntra/Nykaa APIs
2. **CLIP / FashionCLIP**: Add image embeddings for multi-modal retrieval
3. **User History**: Personalization via collaborative filtering on past outfits
4. **Pairwise Compatibility Model**: Trained neural network for item-pair scoring
5. **Fashion Graph**: Graph-based recommendations (items as nodes, co-occurrence as edges)
6. **Try-On Feature**: Virtual try-on with AI-generated images
7. **Size & Fit**: Body measurements for size-appropriate recommendations

---

## 👨‍💻 Tech Stack

| Layer | Technology |
|-------|------------|
| Backend API | FastAPI + Uvicorn |
| ML Embeddings | Sentence Transformers (all-MiniLM-L6-v2) |
| Vector Search | FAISS (IndexFlatIP) |
| LLM | Google Gemini 1.5 Flash |
| Frontend | Vanilla HTML/CSS/JS (premium dark UI) |
| Data | Pandas, NumPy |
| Images | Pillow |

---

*Built for Dare XAI ML & AI Engineer Intern Assignment — June 2026*
