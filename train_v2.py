import pandas as pd
import numpy as np
from sklearn.metrics import r2_score
import xgboost as xgb
from category_encoders import TargetEncoder
import geohash2
from sklearn.model_selection import KFold
import lightgbm as lgb
from catboost import CatBoostRegressor
from sklearn.linear_model import Ridge
import warnings
warnings.filterwarnings('ignore')

# ==============================================================================
# 1. DATA LOADING & CLEANING
# ==============================================================================
print('1. Loading dataset...')
train_df = pd.read_csv('dataset/train.csv')
test_df = pd.read_csv('dataset/test.csv')

train_df = train_df.drop_duplicates()

# Impute missing values
for col in train_df.columns:
    if pd.api.types.is_numeric_dtype(train_df[col]):
        med = train_df[col].median()
        train_df[col] = train_df[col].fillna(med)
        if col in test_df.columns:
            test_df[col] = test_df[col].fillna(med)
    else:
        mode_val = train_df[col].mode()[0]
        train_df[col] = train_df[col].fillna(mode_val)
        if col in test_df.columns:
            test_df[col] = test_df[col].fillna(mode_val)

# ==============================================================================
# 2. FEATURE ENGINEERING
# ==============================================================================
print('2. Engineering features...')

def get_timestamp_decimal(timestamp):
    parts = str(timestamp).split(':')
    return float(parts[0]) + float(parts[1]) / 60

for df in [train_df, test_df]:
    # Geohash decoding
    df['lat_lon'] = df['geohash'].apply(lambda x: geohash2.decode(x))
    df['lat'] = df['lat_lon'].apply(lambda x: float(x[0]))
    df['lon'] = df['lat_lon'].apply(lambda x: float(x[1]))
    df.drop(columns='lat_lon', inplace=True)

    # Time features
    df['timestamp_decimal'] = df['timestamp'].apply(get_timestamp_decimal)
    df['hour'] = df['timestamp'].apply(lambda x: int(str(x).split(':')[0]))
    df['minute'] = df['timestamp'].apply(lambda x: int(str(x).split(':')[1]))
    df['time_in_mins'] = df['hour'] * 60 + df['minute']
    df['timestamp_hour_continuous'] = df['day'] * 24 + df['timestamp_decimal']

    # Cyclical time encoding
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
    df['minute_sin'] = np.sin(2 * np.pi * df['time_in_mins'] / 1440)
    df['minute_cos'] = np.cos(2 * np.pi * df['time_in_mins'] / 1440)

    # Binary / derived features
    df['is_highway'] = (df['NumberofLanes'] >= 4).astype(int)
    df['is_peak_hour'] = df['hour'].apply(lambda h: 1 if 7 <= h <= 13 else 0)
    df['is_night'] = df['hour'].apply(lambda h: 1 if h <= 5 or h >= 22 else 0)

    # Geohash prefix features
    df['geo_prefix_4'] = df['geohash'].str[:4]
    df['geo_prefix_5'] = df['geohash'].str[:5]

    # Lat-Lon grid features
    df['lat_bin'] = pd.cut(df['lat'], bins=20, labels=False)
    df['lon_bin'] = pd.cut(df['lon'], bins=20, labels=False)

    df.drop(['timestamp'], axis=1, inplace=True)

# ==============================================================================
# 3. TARGET TRANSFORMATION (log1p to reduce skewness from 3.73 -> 2.97)
# ==============================================================================
print('3. Applying target transformation...')
y_raw = train_df['demand'].copy()
y = np.log1p(train_df['demand'])

# ==============================================================================
# 4. GEOHASH AGGREGATION FEATURES (out-of-fold to prevent leakage)
# ==============================================================================
print('4. Computing geohash aggregation features (OOF)...')

cat_cols = ['geohash', 'RoadType', 'LargeVehicles', 'Landmarks', 'Weather',
            'geo_prefix_4', 'geo_prefix_5']

for col in cat_cols:
    train_df[col] = train_df[col].astype(str)
    test_df[col] = test_df[col].astype(str)

X = train_df.drop(['Index', 'demand'], axis=1)
X_test_final = test_df.drop(['Index'], axis=1)

kf = KFold(n_splits=5, shuffle=True, random_state=42)

# Geohash-level aggregation features (OOF to prevent leakage)
agg_groups = ['geohash', 'geo_prefix_5', 'geo_prefix_4']
agg_funcs = {'mean': np.mean, 'median': np.median, 'std': np.std}

for grp in agg_groups:
    for agg_name, agg_func in agg_funcs.items():
        feat_name = grp + '_demand_' + agg_name
        X[feat_name] = 0.0
        for train_idx, val_idx in kf.split(X, y):
            grp_map = train_df.iloc[train_idx].groupby(grp)['demand'].agg(agg_func)
            X.loc[X.index[val_idx], feat_name] = X.iloc[val_idx][grp].map(grp_map)
        grp_map_full = train_df.groupby(grp)['demand'].agg(agg_func)
        X_test_final[feat_name] = X_test_final[grp].map(grp_map_full)
        global_val = agg_func(train_df['demand'].values)
        X[feat_name] = X[feat_name].fillna(global_val)
        X_test_final[feat_name] = X_test_final[feat_name].fillna(global_val)

# Geohash x Hour interaction aggregation
train_df_temp = train_df.copy()
train_df_temp['hour'] = X['hour']
for agg_name in ['mean', 'median']:
    feat_name = 'geohash_hour_demand_' + agg_name
    X[feat_name] = 0.0
    for train_idx, val_idx in kf.split(X, y):
        grp_map = train_df_temp.iloc[train_idx].groupby(['geohash', 'hour'])['demand'].agg(agg_name)
        val_keys = list(zip(X.iloc[val_idx]['geohash'], X.iloc[val_idx]['hour']))
        vals = [grp_map.get(k, np.nan) for k in val_keys]
        X.loc[X.index[val_idx], feat_name] = vals
    grp_map_full = train_df_temp.groupby(['geohash', 'hour'])['demand'].agg(agg_name)
    test_keys = list(zip(X_test_final['geohash'], X_test_final['hour']))
    X_test_final[feat_name] = [grp_map_full.get(k, np.nan) for k in test_keys]
    global_mean = train_df['demand'].mean()
    X[feat_name] = X[feat_name].fillna(global_mean)
    X_test_final[feat_name] = X_test_final[feat_name].fillna(global_mean)

# Geohash count feature
geo_count = train_df['geohash'].value_counts().to_dict()
X['geohash_count'] = X['geohash'].map(geo_count).fillna(1)
X_test_final['geohash_count'] = X_test_final['geohash'].map(geo_count).fillna(1)

# RoadType x Hour aggregation
for agg_name in ['mean']:
    feat_name = 'roadtype_hour_demand_' + agg_name
    X[feat_name] = 0.0
    for train_idx, val_idx in kf.split(X, y):
        grp_map = train_df_temp.iloc[train_idx].groupby(['RoadType', 'hour'])['demand'].agg(agg_name)
        val_keys = list(zip(X.iloc[val_idx]['RoadType'], X.iloc[val_idx]['hour']))
        vals = [grp_map.get(k, np.nan) for k in val_keys]
        X.loc[X.index[val_idx], feat_name] = vals
    grp_map_full = train_df_temp.groupby(['RoadType', 'hour'])['demand'].agg(agg_name)
    test_keys = list(zip(X_test_final['RoadType'], X_test_final['hour']))
    X_test_final[feat_name] = [grp_map_full.get(k, np.nan) for k in test_keys]
    X[feat_name] = X[feat_name].fillna(global_mean)
    X_test_final[feat_name] = X_test_final[feat_name].fillna(global_mean)

del train_df_temp

print('   Feature count:', X.shape[1])

# ==============================================================================
# 5. PREPARE DATA FOR MODELS
# ==============================================================================
print('5. Preparing model-specific data...')

X_xgb = X.copy()
X_test_xgb = X_test_final.copy()

te_cols = ['geohash', 'RoadType', 'LargeVehicles', 'Landmarks', 'Weather',
           'geo_prefix_4', 'geo_prefix_5']

for col in te_cols:
    X_xgb[col + '_te'] = 0.0
    for train_idx, val_idx in kf.split(X, y_raw):
        te = TargetEncoder(smoothing=10)
        te.fit(X.loc[X.index[train_idx], col], y_raw.iloc[train_idx])
        X_xgb.loc[X.index[val_idx], col + '_te'] = te.transform(X.loc[X.index[val_idx], col])
    te = TargetEncoder(smoothing=10)
    te.fit(X[col], y_raw)
    X_test_xgb[col + '_te'] = te.transform(X_test_final[col])
    X_xgb.drop(col, axis=1, inplace=True)
    X_test_xgb.drop(col, axis=1, inplace=True)

# ==============================================================================
# 6. MODEL TRAINING WITH 5-FOLD CV
# ==============================================================================
print('6. Starting 5-Fold Cross Validation...')

test_preds_xgb = np.zeros(len(X_test_xgb))
test_preds_cat = np.zeros(len(X_test_final))
test_preds_lgb = np.zeros(len(X_test_final))

train_preds_xgb = np.zeros(len(X_xgb))
train_preds_cat = np.zeros(len(X))
train_preds_lgb = np.zeros(len(X))

# Sample weights: upweight day 49 rows (test is all day 49)
sample_weights = np.ones(len(X))
sample_weights[train_df['day'] == 49] = 3.0

for i, (train_index, val_index) in enumerate(kf.split(X, y)):
    print('--- Fold', i+1, '---')

    # 1. XGBoost (log-target)
    X_tr_x, y_tr_log = X_xgb.iloc[train_index], y.iloc[train_index]
    X_va_x, y_va_log = X_xgb.iloc[val_index], y.iloc[val_index]
    w_tr = sample_weights[train_index]

    xgb_model = xgb.XGBRegressor(
        n_estimators=3000, learning_rate=0.03, max_depth=7,
        subsample=0.8, colsample_bytree=0.7, colsample_bylevel=0.7,
        reg_alpha=0.1, reg_lambda=1.0, min_child_weight=5,
        random_state=42, n_jobs=-1, early_stopping_rounds=100,
        tree_method='hist'
    )
    xgb_model.fit(X_tr_x, y_tr_log, eval_set=[(X_va_x, y_va_log)],
                  sample_weight=w_tr, verbose=False)
    train_preds_xgb[val_index] = np.expm1(xgb_model.predict(X_va_x))
    test_preds_xgb += np.expm1(xgb_model.predict(X_test_xgb)) / 5

    # 2. CatBoost (log-target)
    X_tr, y_tr_log = X.iloc[train_index], y.iloc[train_index]
    X_va, y_va_log = X.iloc[val_index], y.iloc[val_index]
    w_tr_cb = sample_weights[train_index]

    cat_model = CatBoostRegressor(
        iterations=3000, learning_rate=0.03, depth=7,
        cat_features=cat_cols,
        l2_leaf_reg=3.0, random_strength=0.5,
        bagging_temperature=0.8,
        random_state=42, verbose=False,
        early_stopping_rounds=100,
        use_best_model=True
    )
    cat_model.fit(X_tr, y_tr_log, eval_set=(X_va, y_va_log),
                  sample_weight=w_tr_cb)
    train_preds_cat[val_index] = np.expm1(cat_model.predict(X_va))
    test_preds_cat += np.expm1(cat_model.predict(X_test_final)) / 5

    # 3. LightGBM (log-target)
    X_tr_lgb, X_va_lgb = X_tr.copy(), X_va.copy()
    X_test_lgb = X_test_final.copy()
    for col in cat_cols:
        X_tr_lgb[col] = X_tr_lgb[col].astype('category')
        X_va_lgb[col] = X_va_lgb[col].astype('category')
        X_test_lgb[col] = X_test_lgb[col].astype('category')

    lgb_model = lgb.LGBMRegressor(
        n_estimators=3000, learning_rate=0.03, num_leaves=63,
        max_depth=7, subsample=0.8, colsample_bytree=0.7,
        reg_alpha=0.1, reg_lambda=1.0, min_child_samples=20,
        random_state=42, n_jobs=-1, verbose=-1
    )
    lgb_model.fit(
        X_tr_lgb, y_tr_log, eval_set=[(X_va_lgb, y_va_log)],
        sample_weight=w_tr_cb,
        callbacks=[lgb.early_stopping(100, verbose=False)]
    )
    train_preds_lgb[val_index] = np.expm1(lgb_model.predict(X_va_lgb))
    test_preds_lgb += np.expm1(lgb_model.predict(X_test_lgb)) / 5

# ==============================================================================
# 7. STACKING: LEARN OPTIMAL ENSEMBLE WEIGHTS
# ==============================================================================
print('')
print('7. Learning optimal ensemble weights via stacking...')

oof_stack = np.column_stack([train_preds_xgb, train_preds_cat, train_preds_lgb])
test_stack = np.column_stack([test_preds_xgb, test_preds_cat, test_preds_lgb])

meta_model = Ridge(alpha=1.0, fit_intercept=True)
meta_model.fit(oof_stack, y_raw)

print('   Meta-learner weights: XGB=' + str(round(meta_model.coef_[0], 4)) +
      ', CAT=' + str(round(meta_model.coef_[1], 4)) +
      ', LGB=' + str(round(meta_model.coef_[2], 4)) +
      ', intercept=' + str(round(meta_model.intercept_, 4)))

stacked_oof = meta_model.predict(oof_stack)
stacked_test = meta_model.predict(test_stack)

fixed_blend_oof = train_preds_xgb * 0.25 + train_preds_cat * 0.40 + train_preds_lgb * 0.35
fixed_blend_test = test_preds_xgb * 0.25 + test_preds_cat * 0.40 + test_preds_lgb * 0.35

# ==============================================================================
# 8. EVALUATION & COMPARISON
# ==============================================================================
print('')
print('8. Evaluation Results:')

xgb_score = max(0, 100 * r2_score(y_raw, train_preds_xgb))
cat_score = max(0, 100 * r2_score(y_raw, train_preds_cat))
lgb_score = max(0, 100 * r2_score(y_raw, train_preds_lgb))
fixed_score = max(0, 100 * r2_score(y_raw, fixed_blend_oof))
stacked_score = max(0, 100 * r2_score(y_raw, stacked_oof))

print('   XGBoost OOF R2:       ' + str(round(xgb_score, 4)))
print('   CatBoost OOF R2:      ' + str(round(cat_score, 4)))
print('   LightGBM OOF R2:      ' + str(round(lgb_score, 4)))
print('   Fixed Blend OOF R2:   ' + str(round(fixed_score, 4)))
print('   Stacked OOF R2:       ' + str(round(stacked_score, 4)))

if stacked_score >= fixed_score:
    final_test_predictions = stacked_test
    print('')
    print('   >> Using STACKED predictions (R2=' + str(round(stacked_score, 4)) + ')')
else:
    final_test_predictions = fixed_blend_test
    print('')
    print('   >> Using FIXED BLEND predictions (R2=' + str(round(fixed_score, 4)) + ')')

# ==============================================================================
# 9. POST-PROCESSING & SUBMISSION
# ==============================================================================
print('')
print('9. Post-processing and saving...')

final_test_predictions = np.clip(final_test_predictions, 0, 1)

submission = pd.DataFrame({
    'Index': test_df['Index'],
    'demand': final_test_predictions
})
submission.to_csv('submission.csv', index=False)
print('   Submission saved as submission.csv')
print('   Prediction stats: mean=' + str(round(final_test_predictions.mean(), 6)) +
      ', std=' + str(round(final_test_predictions.std(), 6)) +
      ', min=' + str(round(final_test_predictions.min(), 6)) +
      ', max=' + str(round(final_test_predictions.max(), 6)))
print('')
print('Done!')
