"""
FastAPI Microservice for Crowd Prediction
Serves predictions for temple booking crowd levels
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
import xgboost as xgb
import logging
from typing import Optional

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Crowd Prediction Microservice",
    description="ML microservice for predicting temple booking crowd levels",
    version="1.0.0"
)

# Models and encoders - loaded at startup
MODEL_XGBOOST = None
MODEL_LSTM = None
FEATURE_SCALER = None
TEMPLE_ENCODER = None
CROWD_ENCODER = None

# Festival dates for 2024-2026
FESTIVAL_DATES = {
    # 2025
    '2025-03-14': 'Holi',
    '2025-03-17': 'Gudi Padwa',
    '2025-04-10': 'Ram Navami',
    '2025-05-12': 'Buddha Purnima',
    '2025-08-16': 'Janmashtami',
    '2025-09-07': 'Ganesh Chaturthi',
    '2025-09-27': 'Dussehra',
    '2025-10-20': 'Diwali',
    '2025-11-05': 'Guru Nanak Jayanti',
    
    # 2026
    '2026-03-06': 'Holi',
    '2026-03-09': 'Gudi Padwa',
    '2026-03-30': 'Ram Navami',
    '2026-05-02': 'Buddha Purnima',
    '2026-08-08': 'Janmashtami',
    '2026-08-28': 'Ganesh Chaturthi',
    '2026-10-02': 'Dussehra',
    '2026-10-25': 'Diwali',
    '2026-11-24': 'Guru Nanak Jayanti',
}

# Ekadashi dates (simplified lunar calendar)
EKADASHI_DATES = {
    '2025-01-02', '2025-01-17',
    '2025-02-02', '2025-02-16',
    '2025-03-03', '2025-03-17',
    '2025-04-01', '2025-04-16',
    '2025-05-01', '2025-05-16',
    '2025-06-01', '2025-06-14',
    '2025-07-01', '2025-07-14',
    '2025-08-02', '2025-08-16',
    '2025-09-01', '2025-09-14',
    '2025-10-02', '2025-10-16',
    '2025-11-01', '2025-11-15',
    '2025-12-01', '2025-12-15',
    
    # 2026
    '2026-01-02', '2026-01-17',
    '2026-02-01', '2026-02-16',
    '2026-03-03', '2026-03-18',
}

# Purnima (Full Moon) dates
PURNIMA_DATES = {
    '2025-01-13', '2025-02-12', '2025-03-14', '2025-04-13',
    '2025-05-12', '2025-06-11', '2025-07-10', '2025-08-09',
    '2025-09-07', '2025-10-07', '2025-11-05', '2025-12-05',
    '2026-01-04', '2026-02-03', '2026-03-05', '2026-04-04',
    '2026-05-03', '2026-06-02', '2026-07-02', '2026-08-01',
    '2026-08-31', '2026-09-29', '2026-10-29', '2026-11-27',
}

# Request/Response Models
class PredictionRequest(BaseModel):
    """Input schema for crowd prediction endpoint"""
    temple_id: str
    date: str  # Format: YYYY-MM-DD
    slot_hour: int  # Hour from 0-23

class CrowdPrediction(BaseModel):
    """Response schema for crowd prediction"""
    xgboost_prediction: str  # low/medium/high
    lstm_prediction: str  # low/medium/high
    consensus: str  # Final prediction (majority or custom logic)
    confidence_score: float  # 0-1 confidence
    festival_info: Optional[str] = None
    is_festival: bool
    is_weekend: bool

class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    models_loaded: bool
    message: str

def load_models():
    """Load all trained models and encoders at startup"""
    global MODEL_XGBOOST, MODEL_LSTM, FEATURE_SCALER, TEMPLE_ENCODER, CROWD_ENCODER
    
    try:
        logger.info("Loading models and encoders...")
        
        MODEL_XGBOOST = joblib.load('models/xgboost_model.pkl')
        logger.info("✓ XGBoost model loaded")
        
        MODEL_LSTM = tf.keras.models.load_model('models/lstm_model.h5')
        logger.info("✓ LSTM model loaded")
        
        FEATURE_SCALER = joblib.load('models/feature_scaler.pkl')
        logger.info("✓ Feature scaler loaded")
        
        TEMPLE_ENCODER = joblib.load('models/temple_encoder.pkl')
        logger.info("✓ Temple encoder loaded")
        
        CROWD_ENCODER = joblib.load('models/crowd_level_encoder.pkl')
        logger.info("✓ Crowd level encoder loaded")
        
        logger.info("✓ All models loaded successfully")
        return True
        
    except Exception as e:
        logger.error(f"✗ Error loading models: {str(e)}")
        return False

def is_festival_day(date_str):
    """Check if date is a festival, Ekadashi, or Purnima"""
    return (date_str in FESTIVAL_DATES or 
            date_str in EKADASHI_DATES or 
            date_str in PURNIMA_DATES)

def get_festival_name(date_str):
    """Get festival name if applicable"""
    if date_str in FESTIVAL_DATES:
        return FESTIVAL_DATES[date_str]
    if date_str in EKADASHI_DATES:
        return "Ekadashi"
    if date_str in PURNIMA_DATES:
        return "Purnima"
    return None

def engineer_features(temple_id: str, date: str, slot_hour: int):
    """
    Engineer features from raw input
    Derives day_of_week, month, is_weekend, is_festival
    """
    
    # Parse date
    date_obj = datetime.strptime(date, '%Y-%m-%d')
    day_of_week = date_obj.weekday()  # Monday=0, Sunday=6
    month = date_obj.month
    is_weekend = 1 if day_of_week >= 5 else 0
    is_festival = 1 if is_festival_day(date) else 0
    
    # Encode temple
    try:
        temple_id_encoded = TEMPLE_ENCODER.transform([temple_id])[0]
    except:
        logger.warning(f"Temple {temple_id} not in training data, using default encoding")
        temple_id_encoded = 0
    
    # Feature array
    features = np.array([[
        day_of_week, month, is_festival, is_weekend,
        temple_id_encoded, slot_hour
    ]])
    
    # Scale features
    features_scaled = FEATURE_SCALER.transform(features)
    
    return features, features_scaled, is_festival, is_weekend

@app.on_event("startup")
async def startup_event():
    """Load models when server starts"""
    logger.info("Starting Crowd Prediction Microservice...")
    success = load_models()
    if success:
        logger.info("✓ Microservice ready")
    else:
        logger.warning("⚠ Models not loaded - predictions may fail")

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    models_loaded = all([
        MODEL_XGBOOST is not None,
        MODEL_LSTM is not None,
        FEATURE_SCALER is not None
    ])
    
    return HealthResponse(
        status="ok" if models_loaded else "degraded",
        models_loaded=models_loaded,
        message="All systems operational" if models_loaded else "Some models failed to load"
    )

@app.post("/predict", response_model=CrowdPrediction)
async def predict_crowd(request: PredictionRequest):
    """
    Predict crowd level for a temple slot
    
    Input:
        - temple_id: Temple identifier
        - date: Date in YYYY-MM-DD format
        - slot_hour: Hour (0-23)
    
    Output:
        - XGBoost prediction
        - LSTM prediction
        - Consensus prediction
        - Confidence score
    """
    
    try:
        # Validate models are loaded
        if MODEL_XGBOOST is None or MODEL_LSTM is None:
            raise HTTPException(status_code=503, detail="Models not loaded")
        
        # Validate input
        if request.slot_hour < 0 or request.slot_hour > 23:
            raise HTTPException(status_code=400, detail="slot_hour must be 0-23")
        
        # Engineer features
        features, features_scaled, is_festival, is_weekend = engineer_features(
            request.temple_id, request.date, request.slot_hour
        )
        
        # XGBoost prediction
        xgb_pred_encoded = MODEL_XGBOOST.predict(features_scaled)[0]
        xgb_prob = MODEL_XGBOOST.predict_proba(features_scaled)[0]
        xgb_prediction = CROWD_ENCODER.inverse_transform([int(xgb_pred_encoded)])[0]
        xgb_confidence = float(np.max(xgb_prob))
        
        # LSTM prediction (needs sequence, use current + padding)
        # For LSTM, we need sequences but for first prediction we'll use padding
        lstm_sequence = np.tile(features_scaled, (5, 1))  # Repeat for sequence
        lstm_pred_probs = MODEL_LSTM.predict(lstm_sequence.reshape(1, 5, -1), verbose=0)
        lstm_pred_encoded = int(np.argmax(lstm_pred_probs[0]))
        lstm_prediction = CROWD_ENCODER.inverse_transform([lstm_pred_encoded])[0]
        lstm_confidence = float(np.max(lstm_pred_probs[0]))
        
        # Consensus prediction (majority vote or average)
        predictions = [xgb_pred_encoded, lstm_pred_encoded]
        consensus_encoded = int(np.round(np.mean(predictions)))
        consensus = CROWD_ENCODER.inverse_transform([consensus_encoded])[0]
        
        # Overall confidence (average of both)
        overall_confidence = (xgb_confidence + lstm_confidence) / 2
        
        # Get festival info
        festival_name = get_festival_name(request.date)
        
        return CrowdPrediction(
            xgboost_prediction=xgb_prediction,
            lstm_prediction=lstm_prediction,
            consensus=consensus,
            confidence_score=round(overall_confidence, 4),
            festival_info=festival_name,
            is_festival=bool(is_festival),
            is_weekend=bool(is_weekend)
        )
        
    except ValueError as e:
        logger.error(f"Input validation error: {str(e)}")
        raise HTTPException(status_code=400, detail=f"Invalid input: {str(e)}")
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

@app.get("/")
async def root():
    """Root endpoint with API info"""
    return {
        "name": "Crowd Prediction Microservice",
        "version": "1.0.0",
        "endpoints": {
            "health": "/health",
            "predict": "/predict (POST)",
            "docs": "/docs"
        }
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
