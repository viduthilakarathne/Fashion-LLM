import sys
from pathlib import Path
from PIL import Image
from sentence_transformers import SentenceTransformer

print("Loading clip model...")
try:
    model = SentenceTransformer("clip-ViT-B-32")
    print("Model loaded successfully!")
    
    # Test image encode
    img_path = Path("../images/myntra/28569210.jpg")
    if img_path.exists():
        img = Image.open(img_path)
        img_emb = model.encode(img)
        print(f"Encoded image successfully! Shape: {img_emb.shape}")
        
        # Test text encode
        text_emb = model.encode("a formal white shirt")
        print(f"Encoded text successfully! Shape: {text_emb.shape}")
    else:
        print(f"Test image {img_path} not found.")
except Exception as e:
    print(f"Error loading/running CLIP: {e}")
