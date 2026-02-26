"""
Prediction API Router - Stateless endpoints.
Receives inputs, returns predictions. No data storage.
"""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from typing import List, Optional

router = APIRouter()


# ----- Request/Response Schemas -----

class YieldRequest(BaseModel):
    past_yields: List[float] = Field(default=[], description="Past yield per acre in quintals (last 1-5 years)")
    crop_type: str = Field(default="rice", description="Type of crop")
    irrigation_type: str = Field(default="rainfed", description="Irrigation method")
    rainfall_deviation: float = Field(default=0, description="Rainfall deviation from normal (%)")
    temperature_anomaly: float = Field(default=0, description="Temperature anomaly in °C")


class IncomeRequest(BaseModel):
    predicted_yield: float = Field(..., description="Predicted yield per acre (quintals)")
    land_size: float = Field(..., description="Land size in acres")
    market_price: float = Field(default=0, description="Current market price per quintal (₹). 0 = use default")
    crop_type: str = Field(default="rice")
    irrigation_type: str = Field(default="rainfed")


class WeatherRiskRequest(BaseModel):
    rainfall_deviation: float = Field(default=0, description="% deviation from normal rainfall")
    temperature_anomaly: float = Field(default=0, description="°C anomaly from normal")
    irrigation_type: str = Field(default="rainfed")


class InsuranceRequest(BaseModel):
    predicted_yield: float = Field(..., description="Predicted yield per acre")
    threshold_yield: float = Field(..., description="Threshold yield for insurance claim")
    sum_insured: float = Field(..., description="Sum insured amount (₹)")


class HealthScoreRequest(BaseModel):
    income_net: float = Field(...)
    income_gross: float = Field(...)
    weather_risk_score: float = Field(default=50)
    repayment_status: str = Field(default="none")
    insurance_enrolled: bool = Field(default=False)
    previous_loan: float = Field(default=0)


class LoanRequest(BaseModel):
    net_income: float = Field(...)
    health_score: float = Field(default=50)
    weather_risk: float = Field(default=50)
    previous_loan: float = Field(default=0)
    repayment_status: str = Field(default="none")


class FullAnalysisRequest(BaseModel):
    # Farmer profile
    crop_type: str = Field(default="rice")
    irrigation_type: str = Field(default="rainfed")
    land_size: float = Field(default=1)
    past_yields: List[float] = Field(default=[])
    repayment_status: str = Field(default="none")
    insurance_enrolled: bool = Field(default=False)
    previous_loan: float = Field(default=0)
    # Analysis inputs
    rainfall_deviation: float = Field(default=0)
    temperature_anomaly: float = Field(default=0)
    market_price: float = Field(default=0)
    threshold_yield: Optional[float] = Field(default=None)
    sum_insured: Optional[float] = Field(default=None)


# ----- Helper to get prediction service -----

def get_service():
    from app.main import prediction_service
    return prediction_service


# ----- Endpoints -----

@router.post("/yield")
async def predict_yield(req: YieldRequest):
    try:
        service = get_service()
        result = service.yield_predictor.predict(
            past_yields=req.past_yields,
            crop_type=req.crop_type,
            irrigation_type=req.irrigation_type,
            rainfall_deviation=req.rainfall_deviation,
            temperature_anomaly=req.temperature_anomaly,
        )
        return {"success": True, "data": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@router.post("/income")
async def predict_income(req: IncomeRequest):
    try:
        service = get_service()
        result = service.income_predictor.predict(
            predicted_yield=req.predicted_yield,
            land_size=req.land_size,
            market_price=req.market_price,
            crop_type=req.crop_type,
            irrigation_type=req.irrigation_type,
        )
        return {"success": True, "data": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@router.post("/weather-risk")
async def calculate_weather_risk(req: WeatherRiskRequest):
    try:
        service = get_service()
        result = service.weather_calculator.calculate(
            rainfall_deviation=req.rainfall_deviation,
            temperature_anomaly=req.temperature_anomaly,
            irrigation_type=req.irrigation_type,
        )
        return {"success": True, "data": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Calculation failed: {str(e)}")


@router.post("/insurance")
async def estimate_insurance(req: InsuranceRequest):
    try:
        service = get_service()
        result = service.insurance_estimator.estimate(
            predicted_yield=req.predicted_yield,
            threshold_yield=req.threshold_yield,
            sum_insured=req.sum_insured,
        )
        return {"success": True, "data": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Estimation failed: {str(e)}")


@router.post("/health-score")
async def calculate_health_score(req: HealthScoreRequest):
    try:
        service = get_service()
        result = service.health_scorer.calculate(
            income_net=req.income_net,
            income_gross=req.income_gross,
            weather_risk_score=req.weather_risk_score,
            repayment_status=req.repayment_status,
            insurance_enrolled=req.insurance_enrolled,
            previous_loan=req.previous_loan,
        )
        return {"success": True, "data": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Calculation failed: {str(e)}")


@router.post("/loan-safety")
async def recommend_loan(req: LoanRequest):
    try:
        service = get_service()
        result = service.loan_engine.recommend(
            net_income=req.net_income,
            health_score=req.health_score,
            weather_risk=req.weather_risk,
            previous_loan=req.previous_loan,
            repayment_status=req.repayment_status,
        )
        return {"success": True, "data": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Recommendation failed: {str(e)}")


@router.post("/full-analysis")
async def full_analysis(req: FullAnalysisRequest):
    """Run all prediction engines at once. Returns complete farmer analysis."""
    try:
        service = get_service()
        data = req.model_dump()
        result = service.full_analysis(data)
        return {"success": True, "data": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")


@router.get("/crops")
async def get_supported_crops():
    """Return list of supported crops with their base data."""
    from app.ml.engines import CROP_RISK_COEFFICIENTS, IRRIGATION_MULTIPLIERS
    return {
        "success": True,
        "data": {
            "crops": {k: {"risk_coefficient": v["risk"], "base_price": v["base_price"], "avg_yield": v["avg_yield"]}
                      for k, v in CROP_RISK_COEFFICIENTS.items()},
            "irrigation_types": list(IRRIGATION_MULTIPLIERS.keys()),
        }
    }
