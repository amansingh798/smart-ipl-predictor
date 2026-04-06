"""
api.py
------
FastAPI REST API wrapper for the IPL Win Predictor.

Endpoints
---------
GET  /                     → health check + model info
GET  /teams                → list all valid team names
GET  /venues               → list all valid venues
POST /predict              → single match prediction
POST /predict/batch        → batch predictions (list of match contexts)

Run locally
-----------
uvicorn api:app --host 0.0.0.0 --port 8000 --reload

Or with gunicorn for production:
gunicorn api:app -w 4 -k uvicorn.workers.UvicornWorker --bind 0.0.0.0:8000

Example curl
------------
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "team1": "Mumbai Indians",
    "team2": "Chennai Super Kings",
    "venue": "Wankhede Stadium",
    "toss_winner": "Mumbai Indians",
    "toss_decision": "bat",
    "pitch_type": "batting",
    "spin_support": 3,
    "pace_support": 7,
    "pitch_avg_score": 180
  }'
"""

import sys
import json
import logging
from pathlib import Path
from typing import List, Optional
from functools import lru_cache

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

try:
    from fastapi import FastAPI, HTTPException, Request
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import JSONResponse
    from pydantic import BaseModel, Field, field_validator
except ImportError:
    raise ImportError("Install fastapi and uvicorn: pip install fastapi uvicorn")

from prediction import IPLPredictor

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="IPL Win Predictor API",
    description="Context-aware IPL match win probability prediction.",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

MODELS_DIR = ROOT / "models"


# ── Model loading (singleton) ─────────────────────────────────────────────────
@lru_cache(maxsize=1)
def get_predictor() -> IPLPredictor:
    return IPLPredictor.load(
        model_path   = str(MODELS_DIR / "best_model.pkl"),
        store_path   = str(MODELS_DIR / "feature_store.pkl"),
        columns_path = str(MODELS_DIR / "feature_columns.json"),
        xgb_path     = str(MODELS_DIR / "xgboost.pkl"),
    )


# ── Schemas ───────────────────────────────────────────────────────────────────
class MatchContext(BaseModel):
    team1:           str   = Field(..., example="Mumbai Indians")
    team2:           str   = Field(..., example="Chennai Super Kings")
    venue:           str   = Field(..., example="Wankhede Stadium")
    toss_winner:     str   = Field(..., example="Mumbai Indians")
    toss_decision:   str   = Field(..., example="bat")
    pitch_type:      str   = Field("balanced", example="batting")
    spin_support:    float = Field(5.0, ge=0, le=10, example=3)
    pace_support:    float = Field(5.0, ge=0, le=10, example=7)
    pitch_avg_score: float = Field(165.0, ge=100, le=250, example=180)
    top_n_factors:   int   = Field(5, ge=1, le=10)

    @field_validator("toss_decision")
    @classmethod
    def validate_toss_decision(cls, v):
        if v not in ("bat", "field"):
            raise ValueError("toss_decision must be 'bat' or 'field'")
        return v

    @field_validator("pitch_type")
    @classmethod
    def validate_pitch_type(cls, v):
        if v not in ("batting", "bowling", "balanced"):
            raise ValueError("pitch_type must be 'batting', 'bowling', or 'balanced'")
        return v


class PredictionResponse(BaseModel):
    team1:            str
    team2:            str
    team1_win_prob:   float
    team2_win_prob:   float
    predicted_winner: str
    confidence:       str
    top_factors:      List[dict]


class BatchRequest(BaseModel):
    matches: List[MatchContext]


class BatchResponse(BaseModel):
    predictions: List[PredictionResponse]
    total:       int


# ── Routes ────────────────────────────────────────────────────────────────────
@app.get("/", tags=["Health"])
def root():
    predictor = get_predictor()
    summary_path = MODELS_DIR / "training_summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    return {
        "status": "ok",
        "service": "IPL Win Predictor API",
        "version": "1.0.0",
        "best_model": summary.get("best_model", "unknown"),
        "roc_auc": summary.get("models", [{}])[0].get("roc_auc", None),
        "teams_count": len(predictor.list_teams()),
        "venues_count": len(predictor.list_venues()),
    }


@app.get("/teams", tags=["Reference"], response_model=List[str])
def list_teams():
    """Return all valid team names."""
    return get_predictor().list_teams()


@app.get("/venues", tags=["Reference"], response_model=List[str])
def list_venues():
    """Return all valid venue names."""
    return get_predictor().list_venues()


@app.post("/predict", tags=["Prediction"], response_model=PredictionResponse)
def predict(ctx: MatchContext):
    """
    Predict win probability for a single IPL match.

    - **team1 / team2**: Competing teams
    - **venue**: Match ground
    - **toss_winner**: Which team won the toss
    - **toss_decision**: Whether they chose to bat or field
    - **pitch_type**: Nature of the pitch (batting/bowling/balanced)
    - **spin_support / pace_support**: 0–10 sliders
    - **pitch_avg_score**: Expected first-innings total
    """
    predictor = get_predictor()

    valid_teams  = predictor.list_teams()
    valid_venues = predictor.list_venues()

    if ctx.team1 not in valid_teams:
        raise HTTPException(400, f"Unknown team1: '{ctx.team1}'. Valid: {valid_teams}")
    if ctx.team2 not in valid_teams:
        raise HTTPException(400, f"Unknown team2: '{ctx.team2}'. Valid: {valid_teams}")
    if ctx.team1 == ctx.team2:
        raise HTTPException(400, "team1 and team2 must be different")
    if ctx.toss_winner not in (ctx.team1, ctx.team2):
        raise HTTPException(400, "toss_winner must be team1 or team2")
    if ctx.venue not in valid_venues:
        logger.warning(f"Unknown venue '{ctx.venue}' — using fallback stats")

    result = predictor.predict(
        team1=ctx.team1, team2=ctx.team2, venue=ctx.venue,
        toss_winner=ctx.toss_winner, toss_decision=ctx.toss_decision,
        pitch_type=ctx.pitch_type, spin_support=ctx.spin_support,
        pace_support=ctx.pace_support, pitch_avg_score=ctx.pitch_avg_score,
        top_n_factors=ctx.top_n_factors,
    )
    return PredictionResponse(**result)


@app.post("/predict/batch", tags=["Prediction"], response_model=BatchResponse)
def predict_batch(batch: BatchRequest):
    """Predict win probabilities for multiple matches in one call."""
    predictor = get_predictor()
    results = []
    for ctx in batch.matches:
        try:
            r = predictor.predict(
                team1=ctx.team1, team2=ctx.team2, venue=ctx.venue,
                toss_winner=ctx.toss_winner, toss_decision=ctx.toss_decision,
                pitch_type=ctx.pitch_type, spin_support=ctx.spin_support,
                pace_support=ctx.pace_support, pitch_avg_score=ctx.pitch_avg_score,
                top_n_factors=ctx.top_n_factors,
            )
            results.append(PredictionResponse(**r))
        except Exception as e:
            raise HTTPException(400, f"Error processing match {ctx.team1} vs {ctx.team2}: {e}")
    return BatchResponse(predictions=results, total=len(results))


# ── Error handlers ────────────────────────────────────────────────────────────
@app.exception_handler(Exception)
async def global_error_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled error: {exc}")
    return JSONResponse(status_code=500, content={"detail": str(exc)})


# ── Dev server ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
