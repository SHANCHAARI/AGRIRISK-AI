from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.routers import predict_router
from app.ml.engines import PredictionService
from app.ml.predict import SimplePredictRequest, run_prediction


app = FastAPI(
    title="AgriRisk AI - ML Prediction Service",
    description="Stateless ML prediction service for agricultural risk analysis",
    version="1.0.0",
)

# CORS: allow all origins so the Next.js frontend and any demo tools can call this service.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

prediction_service = PredictionService()


@app.on_event("startup")
async def startup():
    """
    Load heavier models once on startup.
    The small model for /predict is loaded lazily in app.ml.predict.
    """
    prediction_service.load_models()


# Existing rich API used by the main application.
app.include_router(predict_router.router, prefix="/api/predict", tags=["predictions"])


@app.get("/")
async def root():
    """
    Lightweight health check for Railway and uptime monitors.
    """
    return {"status": "ok"}


@app.get("/health")
async def health_check():
    """
    Detailed health including whether advanced models were loaded.
    """
    return {"status": "ok", "models_loaded": prediction_service.models_loaded}


@app.post("/predict")
async def simple_predict(payload: SimplePredictRequest):
    """
    Minimal prediction endpoint for demos and testing.

    It loads a tiny RandomForestRegressor from app/ml/model.pkl and returns a
    single numeric prediction based on the provided feature vector.
    """
    try:
        value = run_prediction(payload.features)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=500,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {exc}",
        ) from exc

    return {"prediction": value}

