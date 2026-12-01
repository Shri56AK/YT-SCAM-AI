from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from src.predict import SpamPredictor

app = FastAPI(title="YT-SCAM AI API",
              description="NLP spam classification with scam-risk and creator-promotion manual-review triage.",
              version="2.1.0")
predictor = None

class CommentRequest(BaseModel):
    content: str = Field(..., min_length=1, max_length=10000)
    author: str = Field(default="", max_length=500)
    video_name: str = Field(default="", max_length=1000)

@app.on_event("startup")
def load_model():
    global predictor
    try:
        predictor = SpamPredictor()
    except FileNotFoundError:
        predictor = None

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": predictor is not None}

@app.post("/predict")
def predict(request: CommentRequest):
    if predictor is None:
        raise HTTPException(status_code=503, detail="Train the model first: python -m src.train")
    try:
        result = predictor.predict(request.content, request.author, request.video_name)
        result["explanation"] = predictor.explain(request.content, request.author, request.video_name)
        return result
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
