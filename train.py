import pandas as pd
import numpy as np
from sklearn.metrics import r2_score
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from category_encoders import TargetEncoder
import geohash2
from sklearn.model_selection import KFold
import lightgbm as lgb
from catboost import CatBoostRegressor

print('1. Loading dataset...')
train_df = pd.read_csv('dataset/train.csv')
test_df = pd.read_csv('dataset/test.csv')

train_df = train_df.drop_duplicates()

for col in train_df.columns:
    if pd.api.types.is_numeric_dtype(train_df[col]):
        train_df[col] = train_df[col].fillna(train_df[col].median())
    else:
        train_df[col] = train_df[col].fillna(train_df[col].mode()[0])
for col in test_df.columns:
    if pd.api.types.is_numeric_dtype(test_df[col]):
        test_df[col] = test_df[col].fillna(train_df[col].median())
    else:
        test_df[col] = test_df[col].fillna(train_df[col].mode()[0])

def get_timestamp_decimal(timestamp):
    timestamp_to_convert = str(timestamp).split(':')
    return float(timestamp_to_convert[0]) + float(timestamp_to_convert[1]) / 60

for df in [train_df, test_df]:
    df['lat_lon'] = df['geohash'].apply(lambda x: geohash2.decode(x))
    df['lat'] = df['lat_lon'].apply(lambda x: float(x[0]))
    df['lon'] = df['lat_lon'].apply(lambda x: float(x[1]))
    df.drop(columns='lat_lon', inplace=True)
    df['timestamp_decimal'] = df['timestamp'].apply(get_timestamp_decimal)
    df['hour'] = df['timestamp'].apply(lambda x: int(str(x).split(':')[0]))
    df['minute'] = df['timestamp'].apply(lambda x: int(str(x).split(':')[1]))
    df['time_in_mins'] = df['hour'] * 60 + df['minute']
    df['timestamp_hour_continuous'] = df['day'] * 24 + df['timestamp_decimal']
    df.drop(['timestamp'], axis=1, inplace=True)

X = train_df.drop(['Index', 'demand'], axis=1)
y = train_df['demand']
X_test_final = test_df.drop(['Index'], axis=1)

cat_cols = ['geohash', 'RoadType', 'LargeVehicles', 'Landmarks', 'Weather']
for col in cat_cols:
    X[col] = X[col].astype(str)
    X_test_final[col] = X_test_final[col].astype(str)

X_xgb = X.copy()
X_test_xgb = X_test_final.copy()
kf = KFold(n_splits=5, shuffle=True, random_state=42)

for col in cat_cols:
    X_xgb[col + '_te'] = 0.0
    for trred_idx, val_idx in kf.split(X, y):
        te = TargetEncoder()
        te.fit(X.loc[trred_idx, col], y.iloc[trred_idx])
        X_xgb.loc[val_idx, col + '_te'] = te.transform(X.loc[val_idx, col])
    te = TargetEncoder()
    te.fit(X[col], y)
    X_test_xgb[col + '_te'] = te.transform(X_test_final[col])
    X_xgb.drop(col, axis=1, inplace=True)
    X_test_xgb.drop(col, axis=1, inplace=True)

test_preds_xgb = np.zeros(len(X_test_xgb))
test_preds_cat = np.zeros(len(X_test_final))
test_preds_lgb = np.zeros(len(X_test_final))

train_preds_xgb = np.zeros(len(X_xgb))
train_preds_cat = np.zeros(len(X))
train_preds_lgb = np.zeros(len(X))

print("Starting 5-Fold Cross Validation...")
for i, (train_index, val_index) in enumerate(kf.split(X, y)):
    print(f"--- Fold {i+1} ---")
    
    # 1. XGBoost
    X_tr_x, y_tr = X_xgb.iloc[train_index], y.iloc[train_index]
    X_va_x, y_va = X_xgb.iloc[val_index], y.iloc[val_index]
    xgb_model = xgb.XGBRegressor(
        n_estimators=1000, learning_rate=0.08, max_depth=9, 
        subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1,
        early_stopping_rounds=50
    )
    xgb_model.fit(X_tr_x, y_tr, eval_set=[(X_va_x, y_va)], verbose=False)
    train_preds_xgb[val_index] = xgb_model.predict(X_va_x)
    test_preds_xgb += xgb_model.predict(X_test_xgb) / 5
    
    # 2. CatBoost
    X_tr, y_tr = X.iloc[train_index], y.iloc[train_index]
    X_va, y_va = X.iloc[val_index], y.iloc[val_index]
    cat_model = CatBoostRegressor(
        iterations=1000, learning_rate=0.1, depth=8,
        cat_features=cat_cols, random_state=42, verbose=False,
        early_stopping_rounds=50
    )
    cat_model.fit(X_tr, y_tr, eval_set=(X_va, y_va))
    train_preds_cat[val_index] = cat_model.predict(X_va)
    test_preds_cat += cat_model.predict(X_test_final) / 5
    
    # 3. LightGBM
    X_tr_lgb, X_va_lgb = X_tr.copy(), X_va.copy()
    X_test_lgb = X_test_final.copy()
    for col in cat_cols:
        X_tr_lgb[col] = X_tr_lgb[col].astype('category')
        X_va_lgb[col] = X_va_lgb[col].astype('category')
        X_test_lgb[col] = X_test_lgb[col].astype('category')
        
    lgb_model = lgb.LGBMRegressor(
        n_estimators=1000, learning_rate=0.08, num_leaves=127,
        random_state=42, n_jobs=-1
    )
    lgb_model.fit(
        X_tr_lgb, y_tr, eval_set=[(X_va_lgb, y_va)],
        callbacks=[lgb.early_stopping(50, verbose=False)]
    )
    train_preds_lgb[val_index] = lgb_model.predict(X_va_lgb)
    test_preds_lgb += lgb_model.predict(X_test_lgb) / 5

final_oof_predictions = (train_preds_xgb * 0.25) + (train_preds_cat * 0.45) + (train_preds_lgb * 0.3)
final_test_predictions = (test_preds_xgb * 0.25) + (test_preds_cat * 0.45) + (test_preds_lgb * 0.3)

blend_score = max(0, 100 * r2_score(y, final_oof_predictions))
print(f'Ensemble OOF R2 Score: {blend_score:.4f}')

submission = pd.DataFrame({
    'Index': test_df['Index'],
    'demand': final_test_predictions
})
submission.to_csv('submission.csv', index=False)
print('Submission saved as submission.csv')