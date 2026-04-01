# Crowd Prediction Microservice

ML microservice for predicting temple booking crowd levels in the DarshanEase application.

## Overview

This service predicts crowd levels (low/medium/high) for temple darshan slots using ensemble machine learning:
- **XGBoost**: Fast, accurate classification for tabular features
- **LSTM**: Captures temporal patterns and sequences in booking behavior

## Project Structure

```
crowd-prediction/
├── main.py              ← FastAPI microservice
├── simulate_data.py     ← Synthetic data generation
├── model_training.py    ← Model training pipeline
├── requirements.txt     ← Python dependencies
├── Dockerfile           ← Container configuration
├── models/              ← Trained model files
│   └── .gitkeep
├── data/                ← Training datasets
│   └── .gitkeep
└── README.md
```

## Quick Start

### 1. Setup Environment

```bash
cd crowd-prediction
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### 2. Generate Training Data

```bash
python simulate_data.py
```

Generates 10,000 synthetic booking records with realistic patterns:
- Higher crowd on weekends and festivals
- Peak hours: 6-9 AM and 5-8 PM
- Low crowd on weekday afternoons
- Festival dates: Diwali, Holi, Ganesh Chaturthi, Ekadashi, Purnima, etc.

**Output**: `data/training_data.csv`

### 3. Train Models

```bash
python model_training.py
```

Trains XGBoost and LSTM models with:
- 80/20 train-test split
- Classification accuracy metrics
- Confusion matrix and detailed report

**Output**:
- `models/xgboost_model.pkl` (XGBoost classifier)
- `models/lstm_model.h5` (LSTM neural network)
- `models/feature_scaler.pkl` (StandardScaler for features)
- `models/temple_encoder.pkl` (LabelEncoder for temple IDs)
- `models/crowd_level_encoder.pkl` (LabelEncoder for crowd levels)

### 4. Start Microservice

```bash
python main.py
```

API runs on `http://localhost:8000`

Access interactive docs at: `http://localhost:8000/docs`

## API Endpoints

### Health Check
```
GET /health
```

Response:
```json
{
  "status": "ok",
  "models_loaded": true,
  "message": "All systems operational"
}
```

### Crowd Prediction
```
POST /predict
```

Request:
```json
{
  "temple_id": "temple_001",
  "date": "2025-03-15",
  "slot_hour": 7
}
```

Response:
```json
{
  "xgboost_prediction": "high",
  "lstm_prediction": "high",
  "consensus": "high",
  "confidence_score": 0.8543,
  "festival_info": "Holi",
  "is_festival": true,
  "is_weekend": true
}
```

**Crowd Levels**:
- `low` - Good time to visit (< 20 people)
- `medium` - Moderately busy (20-80 people)
- `high` - Very crowded (80-250 people)

## Features Used

The models predict crowd based on:
- `day_of_week` (0=Monday, 6=Sunday)
- `month` (1-12)
- `is_festival` (0/1) - Major Hindu festivals, Ekadashi, Purnima
- `is_weekend` (0/1)
- `temple_id` (5 temples in system)
- `slot_hour` (6-22, representing 6 AM to 10 PM)

## Festival Dates

The service includes festival dates for 2024-2026:
- **Major Festivals**: Holi, Diwali, Ganesh Chaturthi, Ram Navami, etc.
- **Lunar Observances**: Ekadashi, Purnima (Full Moon)
- **Weekends**: Automatically detected from date

Festival dates automatically spike predicted crowd levels.

## Model Performance

### XGBoost
- Fast inference (~1ms)
- High accuracy on tabular data
- Good baseline model

### LSTM
- Better temporal pattern recognition
- Slower than XGBoost but more accurate for sequences
- Learns booking behavior over time

### Ensemble Approach
- Both models run in parallel
- **Consensus** = majority vote
- **Confidence** = average of model confidences

## Docker Deployment

### Build Image
```bash
docker build -t crowd-prediction:latest .
```

### Run Container
```bash
docker run -p 8000:8000 -e PYTHONUNBUFFERED=1 crowd-prediction:latest
```

### Environment Variables
- `PORT` (default: 8000)
- Add more as needed for MongoDB integration

## Integration with Node Backend

Add to Node backend `src/routes/prediction.routes.ts`:

```typescript
import { Router, Request, Response } from 'express';

const router = Router();
const PYTHON_SERVICE_URL = process.env.PYTHON_SERVICE_URL || 'http://localhost:8000';

router.post('/predict', async (req: Request, res: Response) => {
  try {
    const { templeId, date, slotHour } = req.body;
    
    const response = await fetch(`${PYTHON_SERVICE_URL}/predict`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        temple_id: templeId,
        date: date,
        slot_hour: slotHour
      })
    });
    
    const prediction = await response.json();
    res.json({
      success: true,
      data: prediction
    });
  } catch (error: any) {
    res.status(500).json({
      success: false,
      message: error.message
    });
  }
});

export default router;
```

## Future Enhancements

### Phase 2: Real Data Integration
- [ ] Connect to MongoDB for real booking data
- [ ] `/retrain` endpoint for weekly model updates
- [ ] Cron job scheduling for automatic retraining
- [ ] A/B testing for model versions

### Advanced Features
- [ ] Real-time prediction caching
- [ ] Model versioning and rollback
- [ ] Feature importance explanations
- [ ] Anomaly detection for unusual patterns

## Troubleshooting

### Models not loading
- Check `models/` directory exists
- Verify all required files are present
- Check file permissions

### Slow predictions
- LSTM is slower than XGBoost
- Consider using only XGBoost for faster responses
- Add caching layer for popular slots

### Poor accuracy
- Regenerate synthetic data with `simulate_data.py`
- Retrain models with `model_training.py`
- Add more festival dates
- Adjust feature engineering logic

## Dependencies

See `requirements.txt`:
- FastAPI: Web framework
- Uvicorn: ASGI server
- Pandas/NumPy: Data processing
- Scikit-learn: ML utilities
- XGBoost: Gradient boosting
- TensorFlow/Keras: LSTM training
- Joblib: Model serialization

## License

MIT - Part of DarshanEase project
