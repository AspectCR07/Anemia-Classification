import uvicorn
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from image_processing import process_image
from model import get_model
import io

app = FastAPI(title="Anemia Detection API", version="1.0.0")

# Configure CORS to allow the React Native app to connect from the local network
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load the model directly on startup
_ = get_model()

@app.get("/")
def read_root():
    return {"status": "ok", "message": "Anemia Detection API is running."}

@app.post("/predict")
async def predict_anemia(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File provided is not an image.")
    
    try:
        # Read the file
        contents = await file.read()
        
        # 1. Process the image using OpenCV (Brightness/Color generalisation)
        processed_pil_image = process_image(contents)
        
        # 2. Run inference using the Vision Transformer Model
        model = get_model()
        result = model.predict(processed_pil_image)
        
        return result
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
