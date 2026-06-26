import json
import logging
from pathlib import Path
from PIL import Image

import torch
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from torchvision import transforms

from train_model import build_model

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("fish_doorbell_server")

# Paths
ARTIFACT_DIR = Path("model_artifacts")
MODEL_PATH = ARTIFACT_DIR / "fish_doorbell_model.pt"
METADATA_PATH = ARTIFACT_DIR / "metadata.json"
SAMPLES_DIR = Path("static/samples")

app = FastAPI(
    title="Fish Doorbell Portal API",
    description="Backend API for classifying fish species and controlling the 3D door portal.",
    version="1.0.0"
)

# CORS middleware for development flexibility
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global model variables
model = None
metadata = {}
labels_map = {}
image_size = 224

# Fish details: fun facts, scientific names, and habitat information
FISH_SPECIES_DETAILS = {
    "Catla": {
        "scientific_name": "Gibelion catla",
        "category": "Freshwater Major Carp",
        "description": "The Catla is an economically important South Asian freshwater fish in the carp family. It is characterized by a broad body and a prominent protruding lower jaw.",
        "fun_fact": "It is an active surface feeder and eats zooplankton using its large upward-gaping mouth.",
        "color": "#7ee3d2"
    },
    "CommonCarp": {
        "scientific_name": "Cyprinus carpio",
        "category": "Benthic Carp",
        "description": "Common Carp is a widespread freshwater fish of eutrophic waters in Europe and Asia. They are highly resilient and adaptable bottom-feeders.",
        "fun_fact": "They have sensitive whisker-like barbels near their mouths that help them locate food in murky riverbeds.",
        "color": "#f4c542"
    },
    "Ilish": {
        "scientific_name": "Tenualosa ilisha",
        "category": "Anadromous Shad",
        "description": "Also known as Hilsa, this is a highly celebrated fish in Bengal and is the national fish of Bangladesh. It lives in the sea but migrates to rivers to spawn.",
        "fun_fact": "Hilsa is famous for its rich oil content and unique culinary value, often called the 'Queen of Fish' in South Asia.",
        "color": "#4a90e2"
    },
    "Mori": {
        "scientific_name": "Cirrhinus cirrhosus",
        "category": "Bottom Carp (Mrigal)",
        "description": "Mori, or Mrigal, is a popular aquaculture carp native to the rivers of India. It has a streamlined body and lives primarily in benthic zones.",
        "fun_fact": "They are detritivores, meaning they keep ponds clean by feeding on decaying organic matter at the bottom.",
        "color": "#f05d4f"
    },
    "Rohu": {
        "scientific_name": "Labeo rohita",
        "category": " Freshwater Major Carp",
        "description": "Rohu is a major species of carp cultured extensively in South Asia. It is a column-feeder, meaning it searches for food in the middle depths of water.",
        "fun_fact": "In local folklore, Rohu is considered a symbol of good luck and prosperity, and it is a staple of traditional feasts.",
        "color": "#36c47f"
    },
    "SilverCarp": {
        "scientific_name": "Hypophthalmichthys molitrix",
        "category": "Filter-Feeding Carp",
        "description": "Silver Carp is a species of freshwater cyprinid fish native to East Asia. It is a specialized filter feeder eating phytoplankton.",
        "fun_fact": "They are famous for their ability to jump high out of the water (up to 3 meters!) when startled by boat engines.",
        "color": "#a55eea"
    }
}

@app.on_event("startup")
def load_model_and_metadata():
    global model, metadata, labels_map, image_size
    
    # Check metadata
    if not METADATA_PATH.exists():
        logger.error(f"Metadata file not found at {METADATA_PATH}. Run training first.")
        raise RuntimeError("Metadata not found.")
        
    try:
        metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
        # Map labels to keys (converting string indices to integers)
        labels_map = {int(k): v for k, v in metadata["labels"].items()}
        image_size = int(metadata.get("image_size", 224))
        logger.info(f"Loaded metadata. Labels: {labels_map}, Image Size: {image_size}")
    except Exception as e:
        logger.error(f"Error loading metadata: {e}")
        raise e

    # Check model
    if not MODEL_PATH.exists():
        logger.error(f"Model file not found at {MODEL_PATH}. Run training first.")
        raise RuntimeError("Model file not found.")

    try:
        # Build network architecture and load weights
        num_classes = len(labels_map)
        model = build_model(num_classes, pretrained=False)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        model.to(device)
        model.eval()
        logger.info(f"Successfully loaded PyTorch model onto {device}")
    except Exception as e:
        logger.error(f"Error loading model weights: {e}")
        raise e


def get_inference_transform(img_size: int):
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])


def run_prediction(image: Image.Image) -> dict:
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not initialized.")
        
    # Preprocess
    transform = get_inference_transform(image_size)
    tensor = transform(image.convert("RGB")).unsqueeze(0)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tensor = tensor.to(device)
    
    # Predict
    with torch.no_grad():
        outputs = model(tensor)
        probabilities = torch.softmax(outputs, dim=1).squeeze(0).cpu().tolist()
        
    # Format predictions
    predictions = []
    for idx, prob in enumerate(probabilities):
        name = labels_map.get(idx, f"Class_{idx}")
        details = FISH_SPECIES_DETAILS.get(name, {})
        predictions.append({
            "species": name,
            "confidence": float(prob),
            "scientific_name": details.get("scientific_name", "Unknown"),
            "category": details.get("category", "Unknown"),
            "description": details.get("description", "No description available."),
            "fun_fact": details.get("fun_fact", "No fun facts available."),
            "color": details.get("color", "#7ee3d2")
        })
        
    # Sort by confidence descending
    predictions.sort(key=lambda x: x["confidence"], reverse=True)
    return {
        "top_prediction": predictions[0],
        "all_predictions": predictions
    }


@app.post("/api/predict")
async def predict_upload(file: UploadFile = File(...)):
    try:
        # Load image
        contents = await file.read()
        import io
        image = Image.open(io.BytesIO(contents))
        return run_prediction(image)
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise HTTPException(status_code=400, detail=f"Failed to process image: {str(e)}")


@app.get("/api/predict-preset")
def predict_preset(name: str):
    preset_path = SAMPLES_DIR / name
    if not preset_path.exists():
        raise HTTPException(status_code=404, detail=f"Preset {name} not found.")
        
    try:
        image = Image.open(preset_path)
        return run_prediction(image)
    except Exception as e:
        logger.error(f"Preset prediction failed for {name}: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to predict preset: {str(e)}")


# Mount frontend static files
# Make sure static directory exists
Path("static").mkdir(exist_ok=True)
Path("static/css").mkdir(parents=True, exist_ok=True)
Path("static/js").mkdir(parents=True, exist_ok=True)

# Endpoint to serve index.html directly on root
@app.get("/")
def read_index():
    index_path = Path("static/index.html")
    if not index_path.exists():
        return {"message": "Server is running, but static/index.html is not created yet."}
    return FileResponse(index_path)

# Serve static files
app.mount("/static", StaticFiles(directory="static"), name="static")

if __name__ == "__main__":
    import uvicorn
    logger.info("Starting Fish Doorbell Portal...")
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=True)
