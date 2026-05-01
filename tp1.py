import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.holtwinters import ExponentialSmoothing
import os

# Configuration des sorties
OUT_BASE = "tp_output/images/global"
os.makedirs(f"{OUT_BASE}/tp1", exist_ok=True)
os.makedirs(f"{OUT_BASE}/tp2", exist_ok=True)
os.makedirs(f"{OUT_BASE}/tp3", exist_ok=True)

# 0. CHARGEMENT & PRÉPARATION
# On utilise block_0.csv entièrement
df_raw = pd.read_csv("block_0.csv", parse_dates=["day"])
# Agrégation par jour pour tout le bloc
df_global = df_raw.groupby("day")["energy_mean"].mean().asfreq("D").interpolate("linear")

# 1. TP1 — STATISTIQUES & AUTOCORRÉLATION
def compute_autocorr(x, k):
    if k == 0: return 1.0
    mu, n = np.mean(x), len(x)
    num = np.sum((x[:n-k] - mu) * (x[k:] - mu))
    den = np.sum((x - mu)**2)
    return num / den

x = df_global.values
# Graphiques TP1 (Série et ACF)
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
ax1.plot(df_global.index, x, color="#2196F3")
ax1.set_title("Série Temporelle Globale (Moyenne block_0.csv)")

acf_vals = [compute_autocorr(x, k) for k in range(1, 41)]
ax2.bar(range(1, 41), acf_vals, color="#2196F3")
ax2.axhline(1.96/np.sqrt(len(x)), color="red", linestyle="--")
plt.savefig(f"{OUT_BASE}/tp1/tp1_global.png")

# 2. TP2 — LISSAGE EXPONENTIEL SIMPLE (SES)
split_idx = int(len(df_global) * 0.9)
train, test = df_global.iloc[:split_idx], df_global.iloc[split_idx:]

plt.figure(figsize=(14, 6))
for a in [0.01, 0.1, 0.3, 0.5, 0.9]:
    model = ExponentialSmoothing(train, trend=None, seasonal=None).fit(smoothing_level=a)
    plt.plot(train.index, model.fittedvalues, label=f"α={a}")
plt.legend()
plt.title("TP2 : SES sur l'ensemble du bloc")
plt.savefig(f"{OUT_BASE}/tp2/tp2_global.png")

# 3. TP3 — PRÉVISIONS HOLT-WINTERS
# Comparaison Modèle Simple vs Tendance vs Saisonnier
methods = {
    "SES": {"trend": None, "seasonal": None},
    "Holt": {"trend": "add", "seasonal": None},
    "HW (7j)": {"trend": "add", "seasonal": "add", "seasonal_periods": 7}
}

plt.figure(figsize=(15, 7))
plt.plot(df_global.index, x, color="black", alpha=0.2)
for name, cfg in methods.items():
    m = ExponentialSmoothing(train, **cfg).fit()
    plt.plot(test.index, m.forecast(len(test)), label=name)
plt.axvline(df_global.index[split_idx], color="red", linestyle="--")
plt.title("TP3 : Prévisions sur block_0.csv")
plt.legend()
plt.savefig(f"{OUT_BASE}/tp3/tp3_global.png")

print("Analyse terminée. Les graphiques sont dans :", OUT_BASE)
