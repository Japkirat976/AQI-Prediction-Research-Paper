"""
AQI Prediction Pipeline — 5 Models
Data: CPCB Dataset (India)
Models: CatBoost, LightGBM (Bayesian), BiLSTM, GRU+PCA, Stacking Ensemble
"""

import warnings
warnings.filterwarnings("ignore")
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import (mean_squared_error, mean_absolute_error,
                              r2_score, mean_absolute_percentage_error)
from sklearn.pipeline import Pipeline
from sklearn.ensemble import StackingRegressor

from catboost import CatBoostRegressor
import lightgbm as lgb
import xgboost as xgb
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

import keras
from keras import layers

# ────────────────────────────────────────────────
# CONFIG
# ────────────────────────────────────────────────
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
OUTPUT_DIR = OUTPUT_DIR = os.path.expanduser("~/research-paper/aqi_outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

PALETTE = {
    "CatBoost":   "#E07B54",
    "LightGBM":   "#5BA4CF",
    "BiLSTM":     "#6DC087",
    "GRU+PCA":    "#B07CC6",
    "Stacking":   "#F5C242",
}
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
})

# ────────────────────────────────────────────────
# 1. LOAD & PREPROCESS
# ────────────────────────────────────────────────
print("=" * 60)
print("  STEP 1: LOADING & PREPROCESSING")
print("=" * 60)

df_raw = pd.read_csv("/home/japkirat/research-paper/cpcb_dataset.csv")
print(f"Raw shape: {df_raw.shape}")

# Pivot long → wide (one row per station, columns = pollutants)
df_wide = df_raw.pivot_table(
    index=["country", "state", "city", "station", "last_update", "latitude", "longitude"],
    columns="pollutant_id",
    values="pollutant_avg",
    aggfunc="mean"
).reset_index()
df_wide.columns.name = None
print(f"Wide shape: {df_wide.shape}")
print(f"Columns: {df_wide.columns.tolist()}")

# ── AQI Calculation (Indian AQI standard sub-index based)
# Sub-indices for each pollutant using piecewise linear interpolation
AQI_BREAKPOINTS = {
    "PM2.5": [(0,30,0,50),(31,60,51,100),(61,90,101,200),(91,120,201,300),(121,250,301,400),(251,500,401,500)],
    "PM10":  [(0,50,0,50),(51,100,51,100),(101,250,101,200),(251,350,201,300),(351,430,301,400),(431,600,401,500)],
    "NO2":   [(0,40,0,50),(41,80,51,100),(81,180,101,200),(181,280,201,300),(281,400,301,400),(401,800,401,500)],
    "NH3":   [(0,200,0,50),(201,400,51,100),(401,800,101,200),(801,1200,201,300),(1201,1800,301,400),(1801,2400,401,500)],
    "SO2":   [(0,40,0,50),(41,80,51,100),(81,380,101,200),(381,800,201,300),(801,1600,301,400),(1601,2100,401,500)],
    "CO":    [(0,1,0,50),(1,2,51,100),(2,10,101,200),(10,17,201,300),(17,34,301,400),(34,50,401,500)],
    "OZONE": [(0,50,0,50),(51,100,51,100),(101,168,101,200),(169,208,201,300),(209,748,301,400),(749,1000,401,500)],
}

def compute_sub_index(value, bp_list):
    """Piecewise linear AQI sub-index."""
    if pd.isna(value) or value < 0:
        return np.nan
    for (Clo, Chi, Ihi_minus, Ihi) in bp_list:  # note: (low, high, AQIlo, AQIhi)
        if Clo <= value <= Chi:
            return ((Ihi - Ihi_minus) / (Chi - Clo)) * (value - Clo) + Ihi_minus
    if value > bp_list[-1][1]:
        return 500
    return np.nan

def compute_aqi(row):
    sub_indices = []
    for poll, bp in AQI_BREAKPOINTS.items():
        if poll in row and not pd.isna(row[poll]):
            si = compute_sub_index(row[poll], bp)
            if si is not None and not np.isnan(si):
                sub_indices.append(si)
    return max(sub_indices) if sub_indices else np.nan

df_wide["AQI"] = df_wide.apply(compute_aqi, axis=1)
print(f"\nAQI computed. Non-null AQI rows: {df_wide['AQI'].notna().sum()}")
df_wide = df_wide.dropna(subset=["AQI"]).copy()
print(f"After dropping null AQI: {df_wide.shape}")

# ── Feature Engineering
pollutants = ["PM2.5", "PM10", "NO2", "NH3", "SO2", "CO", "OZONE"]
available_polls = [p for p in pollutants if p in df_wide.columns]

# Fill missing pollutant values with median
for p in available_polls:
    df_wide[p] = df_wide[p].fillna(df_wide[p].median())

# Date features
df_wide["last_update"] = pd.to_datetime(df_wide["last_update"], errors="coerce")
df_wide["month"] = df_wide["last_update"].dt.month.fillna(6).astype(int)
df_wide["season"] = df_wide["month"].map(
    lambda m: 0 if m in [12,1,2] else 1 if m in [3,4,5] else 2 if m in [6,7,8] else 3
)

# Label-encode state, city
le_state = LabelEncoder()
le_city  = LabelEncoder()
df_wide["state_enc"] = le_state.fit_transform(df_wide["state"].astype(str))
df_wide["city_enc"]  = le_city.fit_transform(df_wide["city"].astype(str))

# Final feature set
FEATURES = available_polls + ["latitude", "longitude", "month", "season", "state_enc", "city_enc"]
TARGET = "AQI"

X = df_wide[FEATURES].values
y = df_wide[TARGET].values

print(f"\nFeatures: {FEATURES}")
print(f"X shape: {X.shape}, y shape: {y.shape}")
print(f"AQI — min: {y.min():.1f}, max: {y.max():.1f}, mean: {y.mean():.1f}")

# ── Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE
)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

print(f"\nTrain: {X_train.shape}, Test: {X_test.shape}")

# ────────────────────────────────────────────────
# 2. METRIC HELPER
# ────────────────────────────────────────────────
def evaluate(name, y_true, y_pred):
    # Clip predictions to valid AQI range to prevent negative R²
    y_pred = np.clip(y_pred, 0, 500)
    r2   = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae  = mean_absolute_error(y_true, y_pred)
    mape = mean_absolute_percentage_error(y_true, y_pred) * 100
    print(f"  {name:30s}  R²={r2:.4f}  RMSE={rmse:.2f}  MAE={mae:.2f}  MAPE={mape:.2f}%")
    return {"Model": name, "R²": r2, "RMSE": rmse, "MAE": mae, "MAPE": mape,
            "y_pred": y_pred}

results = {}

# ────────────────────────────────────────────────
# 3. MODEL 1: CATBOOST
# ────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  MODEL 1: CatBoost Regressor")
print("=" * 60)

cat = CatBoostRegressor(
    iterations=800, learning_rate=0.05, depth=8,
    l2_leaf_reg=3, random_seed=RANDOM_STATE, verbose=0
)
cat.fit(X_train, y_train, eval_set=(X_test, y_test), verbose=0)
cat_pred = cat.predict(X_test)
results["CatBoost"] = evaluate("CatBoost", y_test, cat_pred)

# ────────────────────────────────────────────────
# 4. MODEL 2: LIGHTGBM + BAYESIAN TUNING
# ────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  MODEL 2: LightGBM + Bayesian Hyperparameter Tuning")
print("=" * 60)

def lgb_objective(trial):
    params = {
        "n_estimators":    trial.suggest_int("n_estimators", 200, 1000),
        "learning_rate":   trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "max_depth":       trial.suggest_int("max_depth", 4, 12),
        "num_leaves":      trial.suggest_int("num_leaves", 20, 150),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
        "subsample":       trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_alpha":       trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda":      trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
        "random_state": RANDOM_STATE, "verbose": -1
    }
    model = lgb.LGBMRegressor(**params)
    kf = KFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_val_score(model, X_train, y_train, cv=kf,
                              scoring="neg_root_mean_squared_error", n_jobs=-1)
    return -scores.mean()

study = optuna.create_study(direction="minimize")
study.optimize(lgb_objective, n_trials=40, show_progress_bar=False)
print(f"  Best Optuna RMSE: {study.best_value:.3f}")

lgb_model = lgb.LGBMRegressor(**study.best_params, verbose=-1)
lgb_model.fit(X_train, y_train)
lgb_pred = lgb_model.predict(X_test)
results["LightGBM"] = evaluate("LightGBM (Bayesian)", y_test, lgb_pred)

# ────────────────────────────────────────────────
# 5. MODEL 3: BiLSTM
# ────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  MODEL 3: Bidirectional LSTM (BiLSTM)")
print("=" * 60)

# Reshape for LSTM: (samples, timesteps=1, features)
X_train_lstm = X_train_sc.reshape(X_train_sc.shape[0], 1, X_train_sc.shape[1])
X_test_lstm  = X_test_sc.reshape(X_test_sc.shape[0], 1, X_test_sc.shape[1])

keras.utils.set_random_seed(RANDOM_STATE)
bilstm = keras.Sequential([
    layers.Input(shape=(1, X_train_sc.shape[1])),
    layers.Bidirectional(layers.LSTM(128, return_sequences=True)),
    layers.Dropout(0.2),
    layers.Bidirectional(layers.LSTM(64)),
    layers.Dropout(0.2),
    layers.Dense(64, activation="relu"),
    layers.Dense(32, activation="relu"),
    layers.Dense(1, activation="linear")
])
bilstm.compile(optimizer=keras.optimizers.Adam(0.001), loss="huber")

history_bilstm = bilstm.fit(
    X_train_lstm, y_train,
    validation_split=0.15, epochs=100, batch_size=32,
    callbacks=[keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True,
                                              monitor="val_loss")],
    verbose=0
)
bilstm_pred = bilstm.predict(X_test_lstm, verbose=0).flatten()
results["BiLSTM"] = evaluate("BiLSTM", y_test, bilstm_pred)

# ────────────────────────────────────────────────
# 6. MODEL 4: GRU + PCA
# ────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  MODEL 4: GRU + PCA Feature Reduction")
print("=" * 60)

# PCA — retain 95% variance
pca = PCA(n_components=0.95, random_state=RANDOM_STATE)
X_train_pca = pca.fit_transform(X_train_sc)
X_test_pca  = pca.transform(X_test_sc)
print(f"  PCA components retained: {pca.n_components_} (from {X_train_sc.shape[1]})")

X_train_gru = X_train_pca.reshape(X_train_pca.shape[0], 1, X_train_pca.shape[1])
X_test_gru  = X_test_pca.reshape(X_test_pca.shape[0], 1, X_test_pca.shape[1])

keras.utils.set_random_seed(RANDOM_STATE)
gru = keras.Sequential([
    layers.Input(shape=(1, X_train_pca.shape[1])),
    layers.GRU(128, return_sequences=True),
    layers.Dropout(0.2),
    layers.GRU(64),
    layers.Dropout(0.2),
    layers.Dense(64, activation="relu"),
    layers.Dense(32, activation="relu"),
    layers.Dense(1, activation="linear")
])
gru.compile(optimizer=keras.optimizers.Adam(0.001), loss="huber")

history_gru = gru.fit(
    X_train_gru, y_train,
    validation_split=0.15, epochs=100, batch_size=32,
    callbacks=[keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True,
                                              monitor="val_loss")],
    verbose=0
)
gru_pred = gru.predict(X_test_gru, verbose=0).flatten()
results["GRU+PCA"] = evaluate("GRU + PCA", y_test, gru_pred)

# ────────────────────────────────────────────────
# 7. MODEL 5: STACKING ENSEMBLE
# ────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  MODEL 5: Stacking Ensemble (CatBoost + LightGBM + XGBoost → Ridge)")
print("=" * 60)

xgb_base = xgb.XGBRegressor(
    n_estimators=600, learning_rate=0.05, max_depth=7,
    subsample=0.8, colsample_bytree=0.8,
    random_state=RANDOM_STATE, verbosity=0
)

stacking = StackingRegressor(
    estimators=[
        ("catboost", CatBoostRegressor(iterations=500, learning_rate=0.05,
                                        depth=7, random_seed=RANDOM_STATE, verbose=0)),
        ("lightgbm", lgb.LGBMRegressor(**{k: v for k, v in study.best_params.items()
                                           if k != "n_estimators"},
                                         n_estimators=500, verbose=-1)),
        ("xgboost",  xgb_base),
    ],
    final_estimator=Ridge(alpha=1.0),
    cv=5, n_jobs=-1
)
stacking.fit(X_train, y_train)
stack_pred = stacking.predict(X_test)
results["Stacking"] = evaluate("Stacking Ensemble", y_test, stack_pred)

# ────────────────────────────────────────────────
# 8. SUMMARY TABLE
# ────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  RESULTS SUMMARY")
print("=" * 60)
metrics_df = pd.DataFrame([
    {k: v for k, v in r.items() if k != "y_pred"}
    for r in results.values()
])
print(metrics_df.to_string(index=False))

# ────────────────────────────────────────────────
# 9. GRAPHS
# ────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  GENERATING GRAPHS")
print("=" * 60)

model_names  = list(results.keys())
colors       = [PALETTE[k] for k in model_names]
display_names = ["CatBoost", "LightGBM\n(Bayesian)", "BiLSTM", "GRU+PCA", "Stacking"]

# ── GRAPH 1: EDA — Distribution of AQI & Pollutants
fig, axes = plt.subplots(2, 4, figsize=(18, 8))
fig.suptitle("EDA — AQI & Pollutant Distributions (CPCB India)", fontsize=14, fontweight="bold", y=1.01)

ax = axes[0, 0]
ax.hist(y, bins=40, color="#5BA4CF", edgecolor="white", alpha=0.85)
ax.set_title("AQI Distribution", fontweight="bold")
ax.set_xlabel("AQI"); ax.set_ylabel("Count")
ax.axvline(y.mean(), color="red", ls="--", label=f"Mean={y.mean():.0f}")
ax.legend()

for i, poll in enumerate(available_polls):
    r, c = divmod(i + 1, 4)
    ax = axes[r, c]
    vals = df_wide[poll].dropna()
    ax.hist(vals, bins=35, color=list(PALETTE.values())[i % 5], edgecolor="white", alpha=0.85)
    ax.set_title(f"{poll}", fontweight="bold")
    ax.set_xlabel(f"{poll} (µg/m³)")
    ax.set_ylabel("Count")

# Turn off unused
for idx in range(len(available_polls) + 1, 8):
    r, c = divmod(idx, 4)
    axes[r, c].set_visible(False)

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/01_eda_distributions.png", bbox_inches="tight", dpi=150)
plt.close()
print("  Saved: 01_eda_distributions.png")

# ── GRAPH 2: Correlation Heatmap
fig, ax = plt.subplots(figsize=(10, 8))
corr_cols = available_polls + ["AQI"]
corr_data = df_wide[corr_cols].corr()
mask = np.triu(np.ones_like(corr_data, dtype=bool))
sns.heatmap(corr_data, mask=mask, annot=True, fmt=".2f", cmap="RdYlGn",
            center=0, linewidths=0.5, ax=ax, square=True,
            annot_kws={"size": 9})
ax.set_title("Pollutant & AQI Correlation Heatmap", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/02_correlation_heatmap.png", bbox_inches="tight", dpi=150)
plt.close()
print("  Saved: 02_correlation_heatmap.png")

# ── GRAPH 3: AQI by State (top 15)
fig, ax = plt.subplots(figsize=(14, 6))
state_aqi = df_wide.groupby("state")["AQI"].mean().sort_values(ascending=False).head(15)
bars = ax.bar(state_aqi.index, state_aqi.values,
              color=plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(state_aqi))),
              edgecolor="white", linewidth=0.5)
ax.set_title("Average AQI by State (Top 15)", fontsize=14, fontweight="bold")
ax.set_xlabel("State"); ax.set_ylabel("Average AQI")
ax.tick_params(axis="x", rotation=45)
for bar, val in zip(bars, state_aqi.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
            f"{val:.0f}", ha="center", va="bottom", fontsize=8)
ax.axhline(100, color="orange", ls="--", alpha=0.7, label="Moderate threshold (100)")
ax.axhline(200, color="red",    ls="--", alpha=0.7, label="Poor threshold (200)")
ax.legend()
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/03_aqi_by_state.png", bbox_inches="tight", dpi=150)
plt.close()
print("  Saved: 03_aqi_by_state.png")

# ── GRAPH 4: AQI Category Pie
fig, ax = plt.subplots(figsize=(8, 7))
cats = pd.cut(y, bins=[0, 50, 100, 200, 300, 400, 500],
              labels=["Good\n(0-50)", "Satisfactory\n(51-100)", "Moderate\n(101-200)",
                      "Poor\n(201-300)", "Very Poor\n(301-400)", "Severe\n(401-500)"])
cat_counts = cats.value_counts().sort_index()
pie_colors = ["#2ecc71", "#f1c40f", "#e67e22", "#e74c3c", "#8e44ad", "#2c3e50"]
wedges, texts, autotexts = ax.pie(
    cat_counts.values, labels=cat_counts.index, autopct="%1.1f%%",
    colors=pie_colors, startangle=90, pctdistance=0.75,
    wedgeprops={"edgecolor": "white", "linewidth": 1.5}
)
for autotext in autotexts:
    autotext.set_fontsize(9)
ax.set_title("AQI Category Distribution (CPCB Dataset)", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/04_aqi_category_pie.png", bbox_inches="tight", dpi=150)
plt.close()
print("  Saved: 04_aqi_category_pie.png")

# ── GRAPH 5: PCA Explained Variance
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("PCA Analysis (GRU+PCA Model)", fontsize=13, fontweight="bold")

evr = pca.explained_variance_ratio_
axes[0].bar(range(1, len(evr)+1), evr * 100, color="#B07CC6", edgecolor="white")
axes[0].set_xlabel("Principal Component"); axes[0].set_ylabel("Explained Variance (%)")
axes[0].set_title("Variance per Component")

cum_var = np.cumsum(evr) * 100
axes[1].plot(range(1, len(evr)+1), cum_var, "o-", color="#B07CC6", linewidth=2, markersize=7)
axes[1].axhline(95, color="red", ls="--", alpha=0.7, label="95% threshold")
axes[1].fill_between(range(1, len(evr)+1), cum_var, alpha=0.15, color="#B07CC6")
axes[1].set_xlabel("Number of Components"); axes[1].set_ylabel("Cumulative Variance (%)")
axes[1].set_title("Cumulative Explained Variance")
axes[1].legend()

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/05_pca_variance.png", bbox_inches="tight", dpi=150)
plt.close()
print("  Saved: 05_pca_variance.png")

# ── GRAPH 6: Training Loss Curves (BiLSTM & GRU)
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Deep Learning Training History", fontsize=13, fontweight="bold")

for ax, hist, name, color in [
    (axes[0], history_bilstm, "BiLSTM", "#6DC087"),
    (axes[1], history_gru,    "GRU+PCA", "#B07CC6")
]:
    ax.plot(hist.history["loss"], label="Train Loss", color=color, linewidth=2)
    ax.plot(hist.history["val_loss"], label="Val Loss", color=color,
            linewidth=2, ls="--", alpha=0.7)
    ax.set_title(f"{name} Loss Curve")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Huber Loss")
    ax.legend()

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/06_training_curves.png", bbox_inches="tight", dpi=150)
plt.close()
print("  Saved: 06_training_curves.png")

# ── GRAPH 7: Metric Comparison Bar Charts (R², RMSE, MAE, MAPE)
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Model Comparison — Performance Metrics", fontsize=14, fontweight="bold")

metric_info = [
    ("R²",   "R² Score (higher = better)",  True,  axes[0, 0]),
    ("RMSE", "RMSE (lower = better)",        False, axes[0, 1]),
    ("MAE",  "MAE (lower = better)",         False, axes[1, 0]),
    ("MAPE", "MAPE % (lower = better)",      False, axes[1, 1]),
]

for metric, title, higher_better, ax in metric_info:
    vals = [results[m][metric] for m in model_names]
    bar_colors = []
    best_idx = np.argmax(vals) if higher_better else np.argmin(vals)
    for i in range(len(model_names)):
        bar_colors.append(colors[i] if i == best_idx else colors[i] + "99")
    bars = ax.bar(display_names, vals, color=bar_colors, edgecolor="white", linewidth=0.5, width=0.6)
    ax.set_title(title, fontweight="bold")
    ax.set_ylabel(metric)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001 * max(vals),
                f"{val:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    # Highlight best
    bars[best_idx].set_edgecolor("gold")
    bars[best_idx].set_linewidth(2.5)

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/07_metric_comparison.png", bbox_inches="tight", dpi=150)
plt.close()
print("  Saved: 07_metric_comparison.png")

# ── GRAPH 8: Actual vs Predicted Scatter — all models
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle("Actual vs Predicted AQI — All Models", fontsize=14, fontweight="bold")
axes_flat = axes.flatten()

model_order = ["CatBoost", "LightGBM", "BiLSTM", "GRU+PCA", "Stacking"]
for i, mname in enumerate(model_order):
    ax = axes_flat[i]
    pred = results[mname]["y_pred"]
    ax.scatter(y_test, pred, alpha=0.4, s=20, color=PALETTE[mname], edgecolor="none")
    lims = [min(y_test.min(), pred.min()), max(y_test.max(), pred.max())]
    ax.plot(lims, lims, "k--", linewidth=1.5, label="Perfect fit")
    ax.set_xlabel("Actual AQI"); ax.set_ylabel("Predicted AQI")
    ax.set_title(f"{mname}\nR²={results[mname]['R²']:.4f}  RMSE={results[mname]['RMSE']:.2f}",
                 fontweight="bold")
    ax.legend(fontsize=8)

axes_flat[5].set_visible(False)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/08_actual_vs_predicted.png", bbox_inches="tight", dpi=150)
plt.close()
print("  Saved: 08_actual_vs_predicted.png")

# ── GRAPH 9: Residuals
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle("Residual Plots — All Models", fontsize=14, fontweight="bold")
axes_flat = axes.flatten()

for i, mname in enumerate(model_order):
    ax = axes_flat[i]
    pred = results[mname]["y_pred"]
    residuals = y_test - pred
    ax.scatter(pred, residuals, alpha=0.4, s=20, color=PALETTE[mname], edgecolor="none")
    ax.axhline(0, color="black", ls="--", linewidth=1.5)
    ax.set_xlabel("Predicted AQI"); ax.set_ylabel("Residuals (Actual − Predicted)")
    ax.set_title(f"{mname}", fontweight="bold")

axes_flat[5].set_visible(False)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/09_residuals.png", bbox_inches="tight", dpi=150)
plt.close()
print("  Saved: 09_residuals.png")

# ── GRAPH 10: CatBoost Feature Importance
fig, ax = plt.subplots(figsize=(9, 6))
feat_imp = pd.Series(cat.get_feature_importance(), index=FEATURES).sort_values(ascending=True)
colors_fi = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(feat_imp)))
feat_imp.plot.barh(ax=ax, color=colors_fi, edgecolor="white")
ax.set_title("CatBoost Feature Importance", fontsize=13, fontweight="bold")
ax.set_xlabel("Importance Score")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/10_feature_importance_catboost.png", bbox_inches="tight", dpi=150)
plt.close()
print("  Saved: 10_feature_importance_catboost.png")

# ── GRAPH 11: LightGBM Feature Importance
fig, ax = plt.subplots(figsize=(9, 6))
lgb_fi = pd.Series(lgb_model.feature_importances_, index=FEATURES).sort_values(ascending=True)
colors_fi = plt.cm.Blues(np.linspace(0.3, 0.9, len(lgb_fi)))
lgb_fi.plot.barh(ax=ax, color=colors_fi, edgecolor="white")
ax.set_title("LightGBM Feature Importance (Bayesian Tuned)", fontsize=13, fontweight="bold")
ax.set_xlabel("Importance Score")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/11_feature_importance_lgb.png", bbox_inches="tight", dpi=150)
plt.close()
print("  Saved: 11_feature_importance_lgb.png")

# ── GRAPH 12: Optuna Optimization History
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Bayesian Optimization (Optuna) — LightGBM", fontsize=13, fontweight="bold")

trial_vals = [t.value for t in study.trials if t.value is not None]
axes[0].plot(trial_vals, color="#5BA4CF", linewidth=1.5, alpha=0.6, label="Trial RMSE")
best_so_far = pd.Series(trial_vals).cummin()
axes[0].plot(best_so_far, color="red", linewidth=2, label="Best so far")
axes[0].set_xlabel("Trial"); axes[0].set_ylabel("RMSE (CV)")
axes[0].set_title("Optimization Progress")
axes[0].legend()

# Param importance proxy: plot best params
best_p = study.best_params
param_keys = [k for k in best_p if isinstance(best_p[k], (int, float))]
param_vals = [best_p[k] for k in param_keys]
axes[1].barh(param_keys, param_vals, color="#5BA4CF", edgecolor="white")
axes[1].set_title("Best Hyperparameters")
axes[1].set_xlabel("Value")

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/12_optuna_history.png", bbox_inches="tight", dpi=150)
plt.close()
print("  Saved: 12_optuna_history.png")

# ── GRAPH 13: Radar / Spider Chart — Model Comparison
fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
metrics_for_radar = ["R²", "RMSE", "MAE", "MAPE"]
N = len(metrics_for_radar)
angles = [n / float(N) * 2 * np.pi for n in range(N)]
angles += angles[:1]

# Normalize each metric 0→1 (1=best)
metric_arrays = {m: np.array([results[mn][m] for mn in model_names]) for m in metrics_for_radar}
norm = {}
for m in metrics_for_radar:
    arr = metric_arrays[m]
    if m == "R²":  # higher better
        norm[m] = (arr - arr.min()) / (arr.max() - arr.min() + 1e-9)
    else:           # lower better
        norm[m] = 1 - (arr - arr.min()) / (arr.max() - arr.min() + 1e-9)

ax.set_xticks(angles[:-1])
ax.set_xticklabels(metrics_for_radar, fontsize=11)
ax.set_ylim(0, 1)
ax.set_title("Model Performance Radar Chart\n(normalized, higher = better)",
              fontsize=12, fontweight="bold", pad=20)

for i, mname in enumerate(model_names):
    vals = [norm[m][i] for m in metrics_for_radar]
    vals += vals[:1]
    ax.plot(angles, vals, "o-", linewidth=2, color=PALETTE[mname], label=mname)
    ax.fill(angles, vals, alpha=0.08, color=PALETTE[mname])

ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=10)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/13_radar_chart.png", bbox_inches="tight", dpi=150)
plt.close()
print("  Saved: 13_radar_chart.png")

# ── GRAPH 14: Error Distribution (KDE)
fig, ax = plt.subplots(figsize=(12, 6))
for mname in model_names:
    errors = y_test - results[mname]["y_pred"]
    sns.kdeplot(errors, ax=ax, label=mname, color=PALETTE[mname], linewidth=2)
ax.axvline(0, color="black", ls="--", linewidth=1.5, alpha=0.6)
ax.set_xlabel("Prediction Error (Actual − Predicted)")
ax.set_ylabel("Density")
ax.set_title("Prediction Error Distribution — All Models", fontsize=13, fontweight="bold")
ax.legend()
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/14_error_kde.png", bbox_inches="tight", dpi=150)
plt.close()
print("  Saved: 14_error_kde.png")

# ── GRAPH 15: Summary Metrics Table as Image
fig, ax = plt.subplots(figsize=(12, 4))
ax.set_visible(False)
table_data = []
for mname in model_names:
    r = results[mname]
    table_data.append([mname, f"{r['R²']:.4f}", f"{r['RMSE']:.2f}",
                        f"{r['MAE']:.2f}", f"{r['MAPE']:.2f}%"])

tbl = plt.table(
    cellText=table_data,
    colLabels=["Model", "R²", "RMSE", "MAE", "MAPE"],
    loc="center", cellLoc="center"
)
tbl.auto_set_font_size(False)
tbl.set_fontsize(11)
tbl.scale(1.3, 2.2)

# Color header
for j in range(5):
    tbl[0, j].set_facecolor("#2c3e50")
    tbl[0, j].set_text_props(color="white", fontweight="bold")

# Color rows by model
for i, mname in enumerate(model_names, start=1):
    tbl[i, 0].set_facecolor(PALETTE[mname] + "66")

plt.title("Complete Model Performance Summary", fontsize=14, fontweight="bold", pad=30)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/15_metrics_table.png", bbox_inches="tight", dpi=150)
plt.close()
print("  Saved: 15_metrics_table.png")

# ────────────────────────────────────────────────
# 10. SAVE METRICS CSV
# ────────────────────────────────────────────────
metrics_df.to_csv(f"{OUTPUT_DIR}/model_metrics.csv", index=False)
print("\n  Saved: model_metrics.csv")

print("\n" + "=" * 60)
print("  ALL DONE — 15 Graphs + Metrics CSV saved to /outputs")
print("=" * 60)