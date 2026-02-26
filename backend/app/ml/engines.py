"""
AgriRisk AI - ML Prediction Engines
All engines are stateless: receive inputs, return predictions.
No data storage. Uses scikit-learn models + formula-based calculations.
"""

import os
import numpy as np
import joblib
from pathlib import Path

MODELS_DIR = Path(__file__).parent / "models"

# ----- Crop coefficients (structured domain knowledge) -----
CROP_RISK_COEFFICIENTS = {
    "rice": {"risk": 0.15, "base_price": 2040, "avg_yield": 25},
    "wheat": {"risk": 0.12, "base_price": 2275, "avg_yield": 22},
    "cotton": {"risk": 0.30, "base_price": 6620, "avg_yield": 5},
    "sugarcane": {"risk": 0.10, "base_price": 315, "avg_yield": 350},
    "maize": {"risk": 0.18, "base_price": 2090, "avg_yield": 30},
    "soybean": {"risk": 0.22, "base_price": 4600, "avg_yield": 10},
    "groundnut": {"risk": 0.25, "base_price": 5850, "avg_yield": 12},
    "mustard": {"risk": 0.20, "base_price": 5650, "avg_yield": 8},
    "jowar": {"risk": 0.16, "base_price": 3180, "avg_yield": 10},
    "bajra": {"risk": 0.19, "base_price": 2500, "avg_yield": 12},
    "pulses": {"risk": 0.22, "base_price": 6600, "avg_yield": 8},
    "potato": {"risk": 0.14, "base_price": 1500, "avg_yield": 200},
    "onion": {"risk": 0.28, "base_price": 1200, "avg_yield": 170},
    "tomato": {"risk": 0.32, "base_price": 1800, "avg_yield": 220},
}

IRRIGATION_MULTIPLIERS = {
    "canal": 1.15,
    "borewell": 1.10,
    "drip": 1.20,
    "sprinkler": 1.12,
    "rainfed": 0.85,
}


class YieldPredictor:
    """
    Predicts crop yield per acre.
    Uses: past yield average, rainfall factor, irrigation multiplier, crop risk.
    ML enhancement: Random Forest model when available.
    """

    def __init__(self):
        self.model = None

    def load_model(self):
        model_path = MODELS_DIR / "yield_rf.joblib"
        if model_path.exists():
            self.model = joblib.load(model_path)
            return True
        return False

    def predict(
        self,
        past_yields: list,
        crop_type: str,
        irrigation_type: str,
        rainfall_deviation: float,
        temperature_anomaly: float = 0.0,
    ) -> dict:
        crop = crop_type.lower()
        irrigation = irrigation_type.lower()

        crop_data = CROP_RISK_COEFFICIENTS.get(crop, {"risk": 0.20, "avg_yield": 15})
        irr_mult = IRRIGATION_MULTIPLIERS.get(irrigation, 1.0)

        # Calculate average past yield, or use crop default
        if past_yields and len(past_yields) > 0:
            valid_yields = [y for y in past_yields if y and y > 0]
            avg_past_yield = np.mean(valid_yields) if valid_yields else crop_data["avg_yield"]
        else:
            avg_past_yield = crop_data["avg_yield"]

        # Rainfall factor: deviation from normal (negative = drought)
        # rainfall_deviation is percentage: -20 means 20% below normal
        rainfall_factor = 1.0 + (rainfall_deviation / 100.0) * 0.5
        rainfall_factor = max(0.4, min(1.5, rainfall_factor))

        # Temperature anomaly factor
        temp_factor = 1.0 - abs(temperature_anomaly) * 0.02
        temp_factor = max(0.7, min(1.1, temp_factor))

        # Risk adjustment (lower yield when crop is riskier)
        risk_adjustment = 1.0 - crop_data["risk"] * 0.3

        # Formula-based prediction
        formula_yield = avg_past_yield * rainfall_factor * irr_mult * risk_adjustment * temp_factor

        # ML model enhancement if available
        if self.model is not None:
            try:
                features = np.array([[
                    avg_past_yield,
                    rainfall_deviation,
                    temperature_anomaly,
                    irr_mult,
                    crop_data["risk"],
                    len(past_yields) if past_yields else 0,
                ]])
                ml_yield = float(self.model.predict(features)[0])
                # Blend: 60% ML, 40% formula for stability
                predicted_yield = 0.6 * ml_yield + 0.4 * formula_yield
            except Exception:
                predicted_yield = formula_yield
        else:
            predicted_yield = formula_yield

        predicted_yield = max(0, round(predicted_yield, 2))

        confidence = "high" if abs(rainfall_deviation) < 15 else ("medium" if abs(rainfall_deviation) < 30 else "low")

        return {
            "predicted_yield_per_acre": predicted_yield,
            "avg_past_yield": round(avg_past_yield, 2),
            "rainfall_factor": round(rainfall_factor, 3),
            "irrigation_multiplier": irr_mult,
            "risk_adjustment": round(risk_adjustment, 3),
            "confidence": confidence,
            "unit": "quintals/acre",
            "explanation": f"Based on your past average yield of {round(avg_past_yield, 1)} quintals/acre, "
                          f"adjusted for {'above' if rainfall_deviation > 0 else 'below'} normal rainfall "
                          f"({abs(rainfall_deviation)}% deviation) and {irrigation} irrigation.",
        }


class IncomePredictor:
    """
    Predicts seasonal income.
    Income = Predicted Yield × Land Size × Market Price
    ML enhancement: XGBoost model when available.
    """

    def __init__(self):
        self.model = None

    def load_model(self):
        model_path = MODELS_DIR / "income_xgb.joblib"
        if model_path.exists():
            self.model = joblib.load(model_path)
            return True
        return False

    def predict(
        self,
        predicted_yield: float,
        land_size: float,
        market_price: float,
        crop_type: str,
        irrigation_type: str,
    ) -> dict:
        crop = crop_type.lower()
        crop_data = CROP_RISK_COEFFICIENTS.get(crop, {"base_price": 2000})

        # Use user-provided market price, or fall back to base price
        price = market_price if market_price and market_price > 0 else crop_data["base_price"]

        # Base income calculation
        total_yield = predicted_yield * land_size
        base_income = total_yield * price

        # Cost estimation (30-40% of revenue for Indian farming)
        cost_ratio = 0.35
        irr = irrigation_type.lower()
        if irr in ("drip", "sprinkler"):
            cost_ratio = 0.30
        elif irr == "rainfed":
            cost_ratio = 0.40

        estimated_cost = base_income * cost_ratio
        net_income = base_income - estimated_cost

        # ML model enhancement if available
        if self.model is not None:
            try:
                irr_mult = IRRIGATION_MULTIPLIERS.get(irr, 1.0)
                crop_risk = CROP_RISK_COEFFICIENTS.get(crop, {"risk": 0.20})["risk"]
                features = np.array([[predicted_yield, land_size, price, irr_mult, crop_risk]])
                ml_income = float(self.model.predict(features)[0])
                net_income = 0.6 * ml_income + 0.4 * net_income
            except Exception:
                pass

        net_income = max(0, round(net_income, 2))

        # Risk level
        if net_income > 200000:
            risk_level = "low"
        elif net_income > 80000:
            risk_level = "medium"
        else:
            risk_level = "high"

        return {
            "gross_income": round(base_income, 2),
            "estimated_cost": round(estimated_cost, 2),
            "net_income": round(net_income, 2),
            "total_yield": round(total_yield, 2),
            "market_price_used": price,
            "risk_level": risk_level,
            "explanation": f"With {land_size} acres producing {round(total_yield, 1)} quintals at ₹{price}/quintal, "
                          f"your expected net income is ₹{round(net_income):,} after estimated costs.",
        }


class WeatherRiskCalculator:
    """
    Calculates weather risk score (0-100).
    Based on rainfall deviation, temperature anomaly, and irrigation type.
    Pure formula - no ML needed.
    """

    def calculate(
        self,
        rainfall_deviation: float,
        temperature_anomaly: float,
        irrigation_type: str,
    ) -> dict:
        irr = irrigation_type.lower()

        # Rainfall risk (0-50 points)
        rainfall_risk = min(50, abs(rainfall_deviation) * 1.2)

        # Temperature risk (0-30 points)
        temp_risk = min(30, abs(temperature_anomaly) * 4)

        # Irrigation vulnerability (0-20 points)
        irrigation_risk_map = {
            "rainfed": 20,
            "canal": 8,
            "borewell": 6,
            "sprinkler": 5,
            "drip": 4,
        }
        irrigation_risk = irrigation_risk_map.get(irr, 12)

        total_risk = min(100, round(rainfall_risk + temp_risk + irrigation_risk))

        if total_risk <= 30:
            level = "low"
            color = "green"
            explanation = "Weather conditions are favorable for your crop. Low risk of weather-related losses."
        elif total_risk <= 60:
            level = "moderate"
            color = "yellow"
            explanation = "Some weather variability detected. Consider monitoring conditions closely and having backup plans."
        else:
            level = "high"
            color = "red"
            explanation = "Significant weather risk detected. Consider crop insurance and drought/flood-resistant practices."

        return {
            "risk_score": total_risk,
            "risk_level": level,
            "risk_color": color,
            "rainfall_risk_component": round(rainfall_risk, 1),
            "temperature_risk_component": round(temp_risk, 1),
            "irrigation_risk_component": irrigation_risk,
            "explanation": explanation,
        }


class InsuranceEstimator:
    """
    PMFBY Claim Estimator.
    Compensation = max(0, (Threshold Yield - Predicted Yield) / Threshold Yield × Sum Insured)
    Pure formula - no ML needed.
    """

    def estimate(
        self,
        predicted_yield: float,
        threshold_yield: float,
        sum_insured: float,
    ) -> dict:
        if threshold_yield <= 0:
            return {
                "eligible": False,
                "claim_amount": 0,
                "shortfall_percentage": 0,
                "claim_probability": "none",
                "explanation": "Invalid threshold yield provided.",
            }

        shortfall = threshold_yield - predicted_yield
        shortfall_pct = (shortfall / threshold_yield) * 100

        if shortfall > 0:
            # PMFBY formula
            claim_amount = (shortfall / threshold_yield) * sum_insured
            eligible = True
        else:
            claim_amount = 0
            eligible = False

        claim_amount = max(0, round(claim_amount, 2))

        # Claim probability indicator
        if shortfall_pct > 30:
            prob = "high"
        elif shortfall_pct > 10:
            prob = "moderate"
        elif shortfall_pct > 0:
            prob = "low"
        else:
            prob = "none"

        if eligible:
            explanation = (
                f"Your predicted yield ({predicted_yield} q/acre) is {round(shortfall_pct, 1)}% below "
                f"the threshold ({threshold_yield} q/acre). Estimated PMFBY claim: ₹{round(claim_amount):,}."
            )
        else:
            explanation = (
                f"Your predicted yield ({predicted_yield} q/acre) meets or exceeds the threshold "
                f"({threshold_yield} q/acre). No claim is expected."
            )

        return {
            "eligible": eligible,
            "claim_amount": claim_amount,
            "shortfall_percentage": round(max(0, shortfall_pct), 2),
            "sum_insured": sum_insured,
            "claim_probability": prob,
            "explanation": explanation,
        }


class FinancialHealthScorer:
    """
    Farmer Financial Health Score (0-100).
    Weighted: Income Stability 30%, Weather Risk 20%, Loan Repayment 30%, Insurance 20%.
    """

    def calculate(
        self,
        income_net: float,
        income_gross: float,
        weather_risk_score: float,
        repayment_status: str,
        insurance_enrolled: bool,
        previous_loan: float = 0,
    ) -> dict:
        # Income stability (0-30)
        if income_gross > 0:
            profit_margin = income_net / income_gross
        else:
            profit_margin = 0
        income_score = min(30, profit_margin * 45)

        # Weather resilience (0-20): inverse of risk
        weather_score = max(0, 20 - (weather_risk_score / 100) * 20)

        # Loan repayment history (0-30)
        repayment_map = {
            "fully_paid": 30,
            "on_time": 30,
            "good": 28,
            "partial": 15,
            "partially_paid": 15,
            "defaulted": 0,
            "default": 0,
            "no_loan": 25,
            "none": 25,
        }
        repayment_score = repayment_map.get(repayment_status.lower().replace(" ", "_"), 15)

        # Insurance coverage (0-20)
        insurance_score = 20 if insurance_enrolled else 5

        total = round(income_score + weather_score + repayment_score + insurance_score)
        total = max(0, min(100, total))

        if total >= 75:
            grade = "Excellent"
            color = "green"
        elif total >= 50:
            grade = "Good"
            color = "yellow"
        elif total >= 30:
            grade = "Fair"
            color = "orange"
        else:
            grade = "Poor"
            color = "red"

        return {
            "health_score": total,
            "grade": grade,
            "color": color,
            "breakdown": {
                "income_stability": round(income_score, 1),
                "weather_resilience": round(weather_score, 1),
                "repayment_history": round(repayment_score, 1),
                "insurance_coverage": round(insurance_score, 1),
            },
            "explanation": f"Your financial health score is {total}/100 ({grade}). "
                          f"Income stability contributes {round(income_score, 1)}/30, "
                          f"weather resilience {round(weather_score, 1)}/20, "
                          f"repayment history {round(repayment_score, 1)}/30, "
                          f"and insurance coverage {round(insurance_score, 1)}/20.",
        }


class LoanSafetyEngine:
    """
    Loan Safety Recommendation.
    Safe Loan = 30-40% of Predicted Income (Debt Service Ratio).
    Default probability via Logistic Regression when available.
    """

    def __init__(self):
        self.model = None

    def load_model(self):
        model_path = MODELS_DIR / "default_logreg.joblib"
        if model_path.exists():
            self.model = joblib.load(model_path)
            return True
        return False

    def recommend(
        self,
        net_income: float,
        health_score: float,
        weather_risk: float,
        previous_loan: float = 0,
        repayment_status: str = "none",
    ) -> dict:
        # Safe loan calculation based on Debt Service Ratio
        if health_score >= 75:
            safe_ratio = 0.40
        elif health_score >= 50:
            safe_ratio = 0.35
        else:
            safe_ratio = 0.30

        safe_loan = max(0, net_income * safe_ratio)

        # Default probability
        if self.model is not None:
            try:
                repayment_map = {
                    "fully_paid": 1.0, "on_time": 1.0, "good": 0.9,
                    "partial": 0.5, "partially_paid": 0.5,
                    "defaulted": 0.0, "default": 0.0,
                    "no_loan": 0.7, "none": 0.7,
                }
                rep_score = repayment_map.get(repayment_status.lower().replace(" ", "_"), 0.5)
                features = np.array([[net_income, health_score, weather_risk, previous_loan, rep_score]])
                default_prob = float(self.model.predict_proba(features)[0][1])
            except Exception:
                default_prob = self._fallback_default_prob(health_score, weather_risk, repayment_status)
        else:
            default_prob = self._fallback_default_prob(health_score, weather_risk, repayment_status)

        default_prob = round(default_prob, 4)

        if default_prob < 0.15:
            risk_level = "low"
        elif default_prob < 0.35:
            risk_level = "moderate"
        else:
            risk_level = "high"

        return {
            "safe_loan_amount": round(safe_loan, 2),
            "safe_ratio_used": safe_ratio,
            "default_probability": default_prob,
            "default_risk_level": risk_level,
            "max_recommended": round(safe_loan * 1.2, 2),
            "explanation": f"Based on your net income of ₹{round(net_income):,}, a safe loan amount is "
                          f"₹{round(safe_loan):,} ({int(safe_ratio*100)}% of income). "
                          f"Default probability: {round(default_prob*100, 1)}% ({risk_level} risk).",
        }

    def _fallback_default_prob(self, health_score, weather_risk, repayment_status):
        base = 0.5
        base -= (health_score / 100) * 0.3
        base += (weather_risk / 100) * 0.2
        rep = repayment_status.lower().replace(" ", "_")
        if rep in ("fully_paid", "on_time", "good"):
            base -= 0.15
        elif rep in ("defaulted", "default"):
            base += 0.25
        return max(0.01, min(0.95, base))


class PredictionService:
    """
    Orchestrates all prediction engines.
    Loads ML models at startup. Falls back to formula-based if models unavailable.
    """

    def __init__(self):
        self.yield_predictor = YieldPredictor()
        self.income_predictor = IncomePredictor()
        self.weather_calculator = WeatherRiskCalculator()
        self.insurance_estimator = InsuranceEstimator()
        self.health_scorer = FinancialHealthScorer()
        self.loan_engine = LoanSafetyEngine()
        self.models_loaded = False

    def load_models(self):
        """Load ML models. If any fail, engines fall back to formula-based."""
        try:
            y = self.yield_predictor.load_model()
            i = self.income_predictor.load_model()
            l = self.loan_engine.load_model()
            self.models_loaded = y or i or l
            print(f"[ML] Models loaded - Yield: {y}, Income: {i}, Loan: {l}")
        except Exception as e:
            print(f"[ML] Model loading failed, using formula-based fallback: {e}")
            self.models_loaded = False

    def full_analysis(self, data: dict) -> dict:
        """Run all engines and return complete analysis."""
        # 1. Yield prediction
        yield_result = self.yield_predictor.predict(
            past_yields=data.get("past_yields", []),
            crop_type=data.get("crop_type", "rice"),
            irrigation_type=data.get("irrigation_type", "rainfed"),
            rainfall_deviation=data.get("rainfall_deviation", 0),
            temperature_anomaly=data.get("temperature_anomaly", 0),
        )

        # 2. Income prediction
        income_result = self.income_predictor.predict(
            predicted_yield=yield_result["predicted_yield_per_acre"],
            land_size=data.get("land_size", 1),
            market_price=data.get("market_price", 0),
            crop_type=data.get("crop_type", "rice"),
            irrigation_type=data.get("irrigation_type", "rainfed"),
        )

        # 3. Weather risk
        weather_result = self.weather_calculator.calculate(
            rainfall_deviation=data.get("rainfall_deviation", 0),
            temperature_anomaly=data.get("temperature_anomaly", 0),
            irrigation_type=data.get("irrigation_type", "rainfed"),
        )

        # 4. Insurance estimate (if threshold provided)
        insurance_result = self.insurance_estimator.estimate(
            predicted_yield=yield_result["predicted_yield_per_acre"],
            threshold_yield=data.get("threshold_yield", yield_result["predicted_yield_per_acre"] * 0.8),
            sum_insured=data.get("sum_insured", income_result["gross_income"] * 0.8),
        )

        # 5. Financial health score
        health_result = self.health_scorer.calculate(
            income_net=income_result["net_income"],
            income_gross=income_result["gross_income"],
            weather_risk_score=weather_result["risk_score"],
            repayment_status=data.get("repayment_status", "none"),
            insurance_enrolled=data.get("insurance_enrolled", False),
            previous_loan=data.get("previous_loan", 0),
        )

        # 6. Loan safety
        loan_result = self.loan_engine.recommend(
            net_income=income_result["net_income"],
            health_score=health_result["health_score"],
            weather_risk=weather_result["risk_score"],
            previous_loan=data.get("previous_loan", 0),
            repayment_status=data.get("repayment_status", "none"),
        )

        return {
            "yield_prediction": yield_result,
            "income_prediction": income_result,
            "weather_risk": weather_result,
            "insurance_estimate": insurance_result,
            "financial_health": health_result,
            "loan_recommendation": loan_result,
            "models_used": self.models_loaded,
        }
