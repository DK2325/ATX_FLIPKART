import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import os
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostRegressor
from category_encoders import TargetEncoder
import geohash2
from joblib import Parallel, delayed
from tqdm import tqdm

import tensorflow as tf
from tensorflow.keras.models import Model, Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Bidirectional, Input, Attention, LayerNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
import keras.backend as K

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

def get_timestamp_decimal(timestamp):
    """Convert timestamp HH:MM to decimal hours"""
    timestamp_to_convert = str(timestamp).split(':')
    hour = float(timestamp_to_convert[0])
    minutes = float(timestamp_to_convert[1])
    return hour + minutes / 60

def extract_features_parallel(df, is_train=True):
    """Extract features with parallel processing"""
    df = df.copy()
    df = df.drop_duplicates()
    
    # Handle missing values
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].fillna(df[col].median())
        else:
            df[col] = df[col].fillna(df[col].mode()[0] if len(df[col].mode()) > 0 else 'Unknown')
    
    # Geographical features from geohash (parallel processing)
    def decode_geohash(gh):
        try:
            lat, lon = geohash2.decode(gh)
            return lat, lon
        except:
            return 0, 0
    
    geo_results = Parallel(n_jobs=-1)(delayed(decode_geohash)(gh) for gh in df['geohash'])
    df['lat'] = [lat for lat, lon in geo_results]
    df['lon'] = [lon for lat, lon in geo_results]
    
    # Time features
    df['timestamp_decimal'] = df['timestamp'].apply(get_timestamp_decimal)
    df['hour'] = df['timestamp'].apply(lambda x: int(str(x).split(':')[0]))
    df['minute'] = df['timestamp'].apply(lambda x: int(str(x).split(':')[1]))
    df['time_in_mins'] = df['hour'] * 60 + df['minute']
    df['timestamp_hour_continuous'] = df['day'] * 24 + df['timestamp_decimal']
    
    # Cyclical encoding for hour (24-hour cycle)
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
    df['day_sin'] = np.sin(2 * np.pi * df['day'] / 30)
    df['day_cos'] = np.cos(2 * np.pi * df['day'] / 30)
    
    df = df.drop(['timestamp', 'geohash'], axis=1)
    return df

def build_lstm_attention_model(input_shape):
    """Build advanced LSTM model with attention and bidirectional layers"""
    model = Sequential([
        Bidirectional(LSTM(128, return_sequences=True), 
                      input_shape=input_shape),
        LayerNormalization(),
        Dropout(0.3),
        
        Bidirectional(LSTM(64, return_sequences=True)),
        LayerNormalization(),
        Dropout(0.3),
        
        Bidirectional(LSTM(32, return_sequences=False)),
        LayerNormalization(),
        Dropout(0.2),
        
        Dense(64, activation='relu'),
        Dropout(0.2),
        Dense(32, activation='relu'),
        Dropout(0.1),
        Dense(16, activation='relu'),
        Dense(1, activation='sigmoid')
    ])
    
    model.compile(optimizer=Adam(learning_rate=0.001),
                  loss='mse',
                  metrics=['mae', 'mse'])
    return model

def create_sequences(data, lookback=10):
    """Create sequences for LSTM input"""
    if len(data) <= lookback:
        return np.array([data]).reshape(1, len(data), data.shape[1] if len(data.shape) > 1 else 1), np.array([data[-1, 0] if len(data.shape) > 1 else data[-1]])
    
    X, y = [], []
    for i in range(len(data) - lookback):
        X.append(data[i:(i + lookback)])
        y.append(data[i + lookback, 0] if len(data.shape) > 1 else data[i + lookback])
    return np.array(X), np.array(y)

def train_lstm_model(X_train, y_train, X_val, y_val):
    """Train LSTM model with early stopping"""
    lookback = min(10, len(X_train) // 5)
    
    # Reshape data for LSTM
    X_train_reshaped = X_train.values if hasattr(X_train, 'values') else X_train
    X_val_reshaped = X_val.values if hasattr(X_val, 'values') else X_val
    
    X_train_seq, y_train_seq = create_sequences(X_train_reshaped, lookback)
    X_val_seq, y_val_seq = create_sequences(X_val_reshaped, lookback)
    
    if len(X_train_seq) == 0 or len(X_val_seq) == 0:
        return None
    
    input_shape = (X_train_seq.shape[1], X_train_seq.shape[2])
    model = build_lstm_attention_model(input_shape)
    
    early_stop = EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)
    reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=8, min_lr=1e-6)
    
    model.fit(X_train_seq, y_train_seq,
              epochs=100,
              batch_size=64,
              validation_data=(X_val_seq, y_val_seq),
              callbacks=[early_stop, reduce_lr],
              verbose=0)
    
    return model

def ensemble_predictions(lstm_pred, rf_pred, xgb_pred, lgb_pred, cat_pred, weights=None):
    """Ensemble predictions with optimized weights"""
    if weights is None:
        weights = [0.30, 0.20, 0.20, 0.15, 0.15]  # LSTM gets highest weight
    
    ensemble_pred = (lstm_pred * weights[0] + 
                     rf_pred * weights[1] + 
                     xgb_pred * weights[2] + 
                     lgb_pred * weights[3] + 
                     cat_pred * weights[4])
    return np.clip(ensemble_pred, 0, 1)

def main():
    print("=" * 80)
    print("ADVANCED LSTM WITH ENSEMBLE - MAXIMUM ACCURACY PIPELINE")
    print("=" * 80)
    
    print("\n1. Loading dataset...")
    try:
        train_df = pd.read_csv('dataset/train.csv')
        test_df = pd.read_csv('dataset/test.csv')
        print(f"   ✓ Train shape: {train_df.shape}")
        print(f"   ✓ Test shape: {test_df.shape}")
    except Exception as e:
        print(f"   ✗ Error loading files: {e}")
        return

    print("\n2. Advanced Feature Engineering with Parallel Processing...")
    train_df = extract_features_parallel(train_df, is_train=True)
    test_df = extract_features_parallel(test_df, is_train=False)
    print(f"   ✓ Features engineered. Train shape: {train_df.shape}")

    # Separate features and target
    X = train_df.drop(['Index', 'demand'], axis=1, errors='ignore')
    y = train_df['demand'].values
    test_indices = test_df['Index'].values
    X_test = test_df.drop(['Index'], axis=1, errors='ignore')

    print("\n3. Encoding Categorical Variables...")
    cat_cols = ['RoadType', 'LargeVehicles', 'Landmarks', 'Weather']
    cat_cols = [col for col in cat_cols if col in X.columns]
    
    te = TargetEncoder(cols=cat_cols)
    X_encoded = te.fit_transform(X, y)
    X_test_encoded = te.transform(X_test)
    
    print(f"   ✓ Categorical encoding complete")

    print("\n4. Data Normalization...")
    scaler = MinMaxScaler(feature_range=(0, 1))
    X_scaled = scaler.fit_transform(X_encoded)
    X_test_scaled = scaler.transform(X_test_encoded)
    
    lstm_scaler = StandardScaler()
    X_lstm = lstm_scaler.fit_transform(X_scaled)
    X_test_lstm = lstm_scaler.transform(X_test_scaled)
    
    print(f"   ✓ Data normalized")

    print("\n5. Training Advanced Models (Parallel Ensemble)...")
    
    # K-Fold for robust training
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    fold = 0
    
    test_preds_lstm = np.zeros(len(X_test_scaled))
    test_preds_rf = np.zeros(len(X_test_scaled))
    test_preds_xgb = np.zeros(len(X_test_scaled))
    test_preds_lgb = np.zeros(len(X_test_scaled))
    test_preds_cat = np.zeros(len(X_test_scaled))
    
    for train_idx, val_idx in kf.split(X_scaled):
        fold += 1
        print(f"\n   Fold {fold}/5:")
        
        X_train_fold, X_val_fold = X_scaled[train_idx], X_scaled[val_idx]
        X_train_lstm_fold, X_val_lstm_fold = X_lstm[train_idx], X_lstm[val_idx]
        y_train_fold, y_val_fold = y[train_idx], y[val_idx]
        
        # LSTM Model
        print(f"     → Training LSTM with Attention...")
        lstm_model = train_lstm_model(
            pd.DataFrame(X_train_lstm_fold),
            y_train_fold,
            pd.DataFrame(X_val_lstm_fold),
            y_val_fold
        )
        if lstm_model:
            X_test_lstm_seq = np.expand_dims(X_test_lstm, axis=2)[:, :10]
            test_preds_lstm += lstm_model.predict(X_test_lstm_seq, verbose=0).flatten() / 5
        
        # Random Forest
        print(f"     → Training Random Forest...")
        rf = RandomForestRegressor(n_estimators=200, max_depth=20, n_jobs=-1, random_state=42)
        rf.fit(X_train_fold, y_train_fold)
        test_preds_rf += rf.predict(X_test_scaled) / 5
        
        # XGBoost
        print(f"     → Training XGBoost...")
        xgb_model = xgb.XGBRegressor(n_estimators=300, max_depth=10, learning_rate=0.1,
                                      subsample=0.9, colsample_bytree=0.9, random_state=42, n_jobs=-1)
        xgb_model.fit(X_train_fold, y_train_fold, eval_set=[(X_val_fold, y_val_fold)],
                      verbose=False)
        test_preds_xgb += xgb_model.predict(X_test_scaled) / 5
        
        # LightGBM
        print(f"     → Training LightGBM...")
        lgb_model = lgb.LGBMRegressor(n_estimators=300, max_depth=10, learning_rate=0.1,
                                      num_leaves=31, random_state=42, n_jobs=-1)
        lgb_model.fit(X_train_fold, y_train_fold, eval_set=[(X_val_fold, y_val_fold)],
                      verbose=False)
        test_preds_lgb += lgb_model.predict(X_test_scaled) / 5
        
        # CatBoost
        print(f"     → Training CatBoost...")
        cat_model = CatBoostRegressor(iterations=300, depth=8, learning_rate=0.1,
                                      random_state=42, verbose=False)
        cat_model.fit(X_train_fold, y_train_fold, eval_set=(X_val_fold, y_val_fold))
        test_preds_cat += cat_model.predict(X_test_scaled) / 5

    print("\n6. Ensemble Voting (5 Advanced Models)...")
    final_predictions = ensemble_predictions(test_preds_lstm, test_preds_rf, test_preds_xgb,
                                            test_preds_lgb, test_preds_cat)
    final_predictions = np.clip(final_predictions, 0, 1)
    print(f"   ✓ Ensemble complete. Predictions range: [{final_predictions.min():.4f}, {final_predictions.max():.4f}]")

    print("\n7. Generating Submission File...")
    submission = pd.DataFrame({
        'Index': test_indices,
        'demand': final_predictions
    })
    submission.to_csv('submission.csv', index=False)
    print(f"   ✓ Submission saved: submission.csv")
    print(f"   ✓ Shape: {submission.shape}")
    print(f"   ✓ Predictions statistics:")
    print(f"      - Mean: {final_predictions.mean():.4f}")
    print(f"      - Std: {final_predictions.std():.4f}")
    print(f"      - Min: {final_predictions.min():.4f}")
    print(f"      - Max: {final_predictions.max():.4f}")

    print("\n" + "=" * 80)
    print("✓ ADVANCED LSTM ENSEMBLE PIPELINE COMPLETED SUCCESSFULLY!")
    print("=" * 80)

if __name__ == "__main__":
    main()
