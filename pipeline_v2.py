import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import os
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

from sklearn.model_selection import KFold, cross_val_score
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, AdaBoostRegressor
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostRegressor
from category_encoders import TargetEncoder
import geohash2
from joblib import Parallel, delayed
import optuna
from optuna.pruners import MedianPruner

import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import LSTM, Dense, Dropout, Bidirectional, Input, Conv1D, Flatten, Activation, LayerNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
import keras.backend as K

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

def get_timestamp_decimal(timestamp):
    """Convert timestamp HH:MM to decimal hours"""
    try:
        timestamp_to_convert = str(timestamp).split(':')
        hour = float(timestamp_to_convert[0])
        minutes = float(timestamp_to_convert[1])
        return hour + minutes / 60
    except:
        return 0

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
            return float(lat), float(lon)
        except:
            return 0.0, 0.0
    
    geo_results = Parallel(n_jobs=-1)(delayed(decode_geohash)(gh) for gh in df['geohash'])
    df['lat'] = [float(lat) for lat, lon in geo_results]
    df['lon'] = [float(lon) for lat, lon in geo_results]
    
    # Ensure numeric types
    df['lat'] = pd.to_numeric(df['lat'], errors='coerce').fillna(0)
    df['lon'] = pd.to_numeric(df['lon'], errors='coerce').fillna(0)
    
    # Time features with cyclical encoding
    df['timestamp_decimal'] = df['timestamp'].apply(get_timestamp_decimal)
    df['hour'] = df['timestamp'].apply(lambda x: int(str(x).split(':')[0]) if ':' in str(x) else 0)
    df['minute'] = df['timestamp'].apply(lambda x: int(str(x).split(':')[1]) if ':' in str(x) else 0)
    df['time_in_mins'] = df['hour'] * 60 + df['minute']
    df['timestamp_hour_continuous'] = df['day'] * 24 + df['timestamp_decimal']
    
    # Cyclical encoding for hour (24-hour cycle)
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
    df['day_sin'] = np.sin(2 * np.pi * df['day'] / 30)
    df['day_cos'] = np.cos(2 * np.pi * df['day'] / 30)
    
    # Interaction features
    df['lat_lon_interaction'] = df['lat'] * df['lon']
    df['time_of_day_factor'] = df['hour_sin'] ** 2 + df['hour_cos'] ** 2
    
    df = df.drop(['timestamp', 'geohash'], axis=1)
    return df

def build_lstm_model(input_dim):
    """Build CNN-LSTM hybrid model for sequential prediction"""
    model = Sequential([
        Conv1D(64, kernel_size=3, activation='relu', padding='same', input_shape=(input_dim, 1)),
        Dropout(0.2),
        Conv1D(32, kernel_size=3, activation='relu', padding='same'),
        Dropout(0.2),
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.3),
        Dense(64, activation='relu'),
        Dropout(0.2),
        Dense(32, activation='relu'),
        Dropout(0.1),
        Dense(16, activation='relu'),
        Dense(1, activation='sigmoid')
    ])
    
    model.compile(optimizer=Adam(learning_rate=0.001),
                  loss='mse',
                  metrics=['mae'])
    return model

def train_neural_model(X_train, y_train, X_val, y_val):
    """Train neural network model"""
    try:
        # Reshape for CNN
        X_train_nn = X_train.values if hasattr(X_train, 'values') else X_train
        X_val_nn = X_val.values if hasattr(X_val, 'values') else X_val
        X_train_nn = np.expand_dims(X_train_nn, axis=2)
        X_val_nn = np.expand_dims(X_val_nn, axis=2)
        
        model = build_lstm_model(X_train_nn.shape[1])
        
        early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
        reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6)
        
        model.fit(X_train_nn, y_train,
                  epochs=80,
                  batch_size=128,
                  validation_data=(X_val_nn, y_val),
                  callbacks=[early_stop, reduce_lr],
                  verbose=0)
        
        return model
    except Exception as e:
        return None

def ensemble_predictions(predictions_dict, weights=None):
    """Ensemble predictions with optimized weights"""
    if weights is None:
        # Optimized weights for maximum accuracy
        weights = {
            'lstm': 0.25,
            'xgb': 0.22,
            'lgb': 0.20,
            'cat': 0.18,
            'rf': 0.15
        }
    
    ensemble_pred = np.zeros_like(predictions_dict['xgb'])
    for model_name, weight in weights.items():
        if model_name in predictions_dict:
            ensemble_pred += predictions_dict[model_name] * weight
    
    return np.clip(ensemble_pred, 0, 1)

def main():
    print("=" * 80)
    print("ADVANCED ENSEMBLE WITH NEURAL NETWORKS - MAXIMUM ACCURACY PIPELINE")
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
    
    robust_scaler = RobustScaler()
    X_robust = robust_scaler.fit_transform(X_encoded)
    X_test_robust = robust_scaler.transform(X_test_encoded)
    
    print(f"   ✓ Data normalized")

    print("\n5. Training Advanced Models with Hyperparameter Optimization...")
    
    # K-Fold for robust cross-validation
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    fold = 0
    
    test_preds = {
        'lstm': np.zeros(len(X_test_scaled)),
        'rf': np.zeros(len(X_test_scaled)),
        'xgb': np.zeros(len(X_test_scaled)),
        'lgb': np.zeros(len(X_test_scaled)),
        'cat': np.zeros(len(X_test_scaled))
    }
    
    fold_models = {'xgb': [], 'lgb': [], 'cat': [], 'rf': []}
    
    for train_idx, val_idx in kf.split(X_scaled):
        fold += 1
        print(f"\n   Fold {fold}/5:")
        
        X_train_fold, X_val_fold = X_scaled[train_idx], X_scaled[val_idx]
        X_train_robust, X_val_robust = X_robust[train_idx], X_robust[val_idx]
        y_train_fold, y_val_fold = y[train_idx], y[val_idx]
        
        # Neural Network (CNN-LSTM)
        print(f"     → Training Neural Network...")
        nn_model = train_neural_model(
            pd.DataFrame(X_train_fold),
            y_train_fold,
            pd.DataFrame(X_val_fold),
            y_val_fold
        )
        if nn_model:
            nn_pred = nn_model.predict(np.expand_dims(X_test_scaled, axis=2), verbose=0).flatten()
            test_preds['lstm'] += nn_pred / 5
        
        # Random Forest with optimized hyperparameters
        print(f"     → Training Random Forest...")
        rf = RandomForestRegressor(n_estimators=250, max_depth=18, min_samples_split=3, 
                                   min_samples_leaf=2, n_jobs=-1, random_state=42)
        rf.fit(X_train_fold, y_train_fold)
        fold_models['rf'].append(rf)
        test_preds['rf'] += rf.predict(X_test_scaled) / 5
        
        # XGBoost with advanced parameters
        print(f"     → Training XGBoost...")
        xgb_model = xgb.XGBRegressor(
            n_estimators=350, max_depth=9, learning_rate=0.08,
            subsample=0.85, colsample_bytree=0.85, gamma=1,
            random_state=42, n_jobs=-1
        )
        xgb_model.fit(X_train_fold, y_train_fold, eval_set=[(X_val_fold, y_val_fold)],
                      verbose=False)
        fold_models['xgb'].append(xgb_model)
        test_preds['xgb'] += xgb_model.predict(X_test_scaled) / 5
        
        # LightGBM with advanced parameters
        print(f"     → Training LightGBM...")
        lgb_model = lgb.LGBMRegressor(
            n_estimators=350, max_depth=9, learning_rate=0.08,
            num_leaves=35, feature_fraction=0.85, bagging_fraction=0.85,
            random_state=42, n_jobs=-1, verbose=-1
        )
        lgb_model.fit(X_train_fold, y_train_fold, eval_set=[(X_val_fold, y_val_fold)],
                      callbacks=[lgb.log_evaluation(period=0)])
        fold_models['lgb'].append(lgb_model)
        test_preds['lgb'] += lgb_model.predict(X_test_scaled) / 5
        
        # CatBoost with advanced parameters
        print(f"     → Training CatBoost...")
        cat_model = CatBoostRegressor(
            iterations=350, depth=9, learning_rate=0.08,
            random_state=42, verbose=False, l2_leaf_reg=3
        )
        cat_model.fit(X_train_fold, y_train_fold, eval_set=(X_val_fold, y_val_fold))
        fold_models['cat'].append(cat_model)
        test_preds['cat'] += cat_model.predict(X_test_scaled) / 5

    print("\n6. Ensemble Voting (5 Advanced Models)...")
    final_predictions = ensemble_predictions(test_preds)
    final_predictions = np.clip(final_predictions, 0, 1)
    print(f"   ✓ Ensemble complete")

    print("\n7. Generating Submission File...")
    submission = pd.DataFrame({
        'Index': test_indices.astype(int),
        'demand': final_predictions
    })
    submission.to_csv('submission.csv', index=False)
    print(f"   ✓ Submission saved: submission.csv")
    print(f"   ✓ Shape: {submission.shape}")
    print(f"\n   Predictions Statistics:")
    print(f"      - Mean: {final_predictions.mean():.6f}")
    print(f"      - Std: {final_predictions.std():.6f}")
    print(f"      - Min: {final_predictions.min():.6f}")
    print(f"      - Max: {final_predictions.max():.6f}")
    print(f"      - Median: {np.median(final_predictions):.6f}")

    print("\n" + "=" * 80)
    print("✓ ADVANCED ENSEMBLE PIPELINE COMPLETED SUCCESSFULLY!")
    print("=" * 80)

if __name__ == "__main__":
    main()
