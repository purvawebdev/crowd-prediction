"""
Model Training Script for Crowd Prediction ML Model
Trains XGBoost and LSTM models on temple booking data
"""

import pandas as pd
import numpy as np
import os
import sys
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import xgboost as xgb
import joblib
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
import warnings

warnings.filterwarnings('ignore')

# Create models directory if it doesn't exist
os.makedirs('models', exist_ok=True)

def load_training_data(csv_path='data/training_data.csv'):
    """Load training data from CSV"""
    print(f"Loading training data from {csv_path}...")
    df = pd.read_csv(csv_path)
    print(f"✓ Loaded {len(df)} records")
    return df

def preprocess_data(df):
    """
    Preprocess data for model training
    Handles feature engineering and encoding
    """
    print("\nPreprocessing data...")
    
    # Create a copy to avoid modifying original
    df_processed = df.copy()
    
    # Encode categorical features
    le_temple = LabelEncoder()
    le_crowd = LabelEncoder()
    
    df_processed['temple_id_encoded'] = le_temple.fit_transform(df_processed['temple_id'])
    df_processed['crowd_level_encoded'] = le_crowd.fit_transform(df_processed['crowd_level'])
    
    # Save encoders for later use in predictions
    joblib.dump(le_temple, 'models/temple_encoder.pkl')
    joblib.dump(le_crowd, 'models/crowd_level_encoder.pkl')
    
    # Features for the model
    feature_columns = [
        'day_of_week', 'month', 'is_festival', 'is_weekend',
        'temple_id_encoded', 'slot_hour'
    ]
    
    X = df_processed[feature_columns]
    y = df_processed['crowd_level_encoded']
    
    # Scale features (important for LSTM and some models)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Save scaler
    joblib.dump(scaler, 'models/feature_scaler.pkl')
    
    print(f"✓ Features shape: {X.shape}")
    print(f"✓ Target shape: {y.shape}")
    print(f"✓ Feature columns: {feature_columns}")
    print(f"✓ Classes: {le_crowd.classes_}")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Reset indices so they're 0-based (important for LSTM sequence indexing)
    y_train = y_train.reset_index(drop=True)
    y_test = y_test.reset_index(drop=True)
    
    print(f"✓ Train set size: {len(X_train)}")
    print(f"✓ Test set size: {len(X_test)}")
    
    return {
        'X_train': X_train, 'X_test': X_test,
        'y_train': y_train, 'y_test': y_test,
        'feature_columns': feature_columns,
        'label_encoder': le_crowd,
        'scaler': scaler
    }

def train_xgboost(data):
    """
    Train XGBoost classification model
    Faster training, good baseline for tabular data
    """
    print("\n" + "="*60)
    print("TRAINING XGBOOST MODEL")
    print("="*60)
    
    X_train = data['X_train']
    X_test = data['X_test']
    y_train = data['y_train']
    y_test = data['y_test']
    
    # Create XGBoost classifier
    # Tuned for multi-class crowd prediction
    xgb_model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=7,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        objective='multi:softmax',
        num_class=3,  # low, medium, high
        random_state=42,
        verbosity=1
    )
    
    print("\nTraining XGBoost...")
    xgb_model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=False
    )
    
    # Evaluate
    y_pred = xgb_model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"\n✓ XGBoost Training Complete")
    print(f"✓ Test Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"\nConfusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(cm)
    print(f"\nClassification Report:")
    print(classification_report(
        y_test, y_pred,
        target_names=data['label_encoder'].classes_
    ))
    
    # Save model
    xgb_model.save_model('models/xgboost_model.json')
    joblib.dump(xgb_model, 'models/xgboost_model.pkl')
    print(f"\n✓ Model saved to models/xgboost_model.pkl")
    
    return xgb_model

def prepare_lstm_sequences(X, y, seq_length=5):
    """
    Prepare data for LSTM by creating sequences
    LSTM learns patterns over time, so we group consecutive records
    """
    X_seq = []
    y_seq = []
    
    for i in range(len(X) - seq_length + 1):
        X_seq.append(X[i:i + seq_length])
        y_seq.append(y[i + seq_length - 1])
    
    return np.array(X_seq), np.array(y_seq)

def train_lstm(data):
    """
    Train LSTM model for time-series sequence prediction
    Better at capturing temporal patterns in booking behavior
    """
    print("\n" + "="*60)
    print("TRAINING LSTM MODEL")
    print("="*60)
    
    X_train = data['X_train']
    X_test = data['X_test']
    y_train = data['y_train']
    y_test = data['y_test']
    
    # Sequence length for LSTM (look at last 5 time steps)
    seq_length = 5
    
    print(f"\nPreparing sequences (length={seq_length})...")
    X_train_seq, y_train_seq = prepare_lstm_sequences(X_train, y_train, seq_length)
    X_test_seq, y_test_seq = prepare_lstm_sequences(X_test, y_test, seq_length)
    
    print(f"✓ Train sequences: {X_train_seq.shape}")
    print(f"✓ Test sequences: {X_test_seq.shape}")
    
    # Build LSTM model
    print("\nBuilding LSTM architecture...")
    lstm_model = Sequential([
        LSTM(64, activation='relu', input_shape=(seq_length, X_train.shape[1]), return_sequences=True),
        Dropout(0.2),
        LSTM(32, activation='relu', return_sequences=False),
        Dropout(0.2),
        Dense(16, activation='relu'),
        Dropout(0.1),
        Dense(3, activation='softmax')  # 3 classes: low, medium, high
    ])
    
    # Compile
    lstm_model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print(lstm_model.summary())
    
    # Train
    print("\nTraining LSTM...")
    history = lstm_model.fit(
        X_train_seq, y_train_seq,
        epochs=20,
        batch_size=32,
        validation_data=(X_test_seq, y_test_seq),
        verbose=1
    )
    
    # Evaluate
    y_pred = np.argmax(lstm_model.predict(X_test_seq), axis=1)
    accuracy = accuracy_score(y_test_seq, y_pred)
    
    print(f"\n✓ LSTM Training Complete")
    print(f"✓ Test Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"\nConfusion Matrix:")
    cm = confusion_matrix(y_test_seq, y_pred)
    print(cm)
    print(f"\nClassification Report:")
    print(classification_report(
        y_test_seq, y_pred,
        target_names=data['label_encoder'].classes_
    ))
    
    # Save model
    lstm_model.save('models/lstm_model.h5')
    print(f"\n✓ Model saved to models/lstm_model.h5")
    
    return lstm_model

def main():
    """Main entry point for model training"""
    
    print("\n" + "="*60)
    print("CROWD PREDICTION MODEL TRAINING")
    print("="*60)
    
    try:
        # Load data
        df = load_training_data('data/training_data.csv')
        
        # Preprocess
        data = preprocess_data(df)
        
        # Train models
        xgb_model = train_xgboost(data)
        lstm_model = train_lstm(data)
        
        print("\n" + "="*60)
        print("✓ TRAINING COMPLETE")
        print("="*60)
        print(f"\nModels saved in /models directory:")
        print(f"  - xgboost_model.pkl")
        print(f"  - lstm_model.h5")
        print(f"  - feature_scaler.pkl")
        print(f"  - temple_encoder.pkl")
        print(f"  - crowd_level_encoder.pkl")
        
    except Exception as e:
        print(f"\n✗ Error during training: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == '__main__':
    main()
