# =========================
# IMPORT LIBRARIES
# =========================
import pandas as pd
import matplotlib.pyplot as plt
import os

# Create outputs folder
os.makedirs("outputs", exist_ok=True)

# =========================
# LOAD DATA
# =========================
df_trades = pd.read_csv("historical_data.csv")
df_sentiment = pd.read_csv("fear_greed_index.csv")

# =========================
# DATA PREPARATION
# =========================
df_trades.columns = df_trades.columns.str.strip()

df_trades['time'] = pd.to_datetime(df_trades['Timestamp'], unit='ms')
df_trades['date'] = pd.to_datetime(df_trades['time'].dt.date)

df_sentiment['date'] = pd.to_datetime(df_sentiment['date'])

# =========================
# FEATURE ENGINEERING
# =========================

# Daily PnL
daily_pnl = df_trades.groupby(['Account', 'date'])['Closed PnL'].sum().reset_index()
daily_pnl.rename(columns={'Closed PnL': 'daily_pnl'}, inplace=True)

# Win rate
df_trades['win'] = df_trades['Closed PnL'] > 0
win_rate = df_trades.groupby(['Account', 'date'])['win'].mean().reset_index()
win_rate.rename(columns={'win': 'win_rate'}, inplace=True)

# Avg trade size
avg_trade_size = df_trades.groupby(['Account', 'date'])['Size USD'].mean().reset_index()
avg_trade_size.rename(columns={'Size USD': 'avg_trade_size'}, inplace=True)

# Trades per day
trades_per_day = df_trades.groupby(['Account', 'date']).size().reset_index(name='num_trades')

# Long/Short ratio
long_trades = df_trades[df_trades['Side'] == 'BUY'].groupby(['Account', 'date']).size()
short_trades = df_trades[df_trades['Side'] == 'SELL'].groupby(['Account', 'date']).size()

long_short_ratio = (long_trades / short_trades).reset_index()
long_short_ratio.rename(columns={0: 'long_short_ratio'}, inplace=True)
long_short_ratio.replace([float('inf'), -float('inf')], 0, inplace=True)
long_short_ratio.fillna(0, inplace=True)

# =========================
# MERGE
# =========================
df_metrics = daily_pnl.merge(win_rate, on=['Account', 'date']) \
                     .merge(avg_trade_size, on=['Account', 'date']) \
                     .merge(trades_per_day, on=['Account', 'date']) \
                     .merge(long_short_ratio, on=['Account', 'date'])

df_final = df_metrics.merge(df_sentiment, on='date', how='left')

# =========================
# CLUSTERING (IMPORTANT)
# =========================
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

cluster_features = df_final[['win_rate', 'avg_trade_size', 'num_trades']].fillna(0)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(cluster_features)

kmeans = KMeans(n_clusters=3, random_state=42)
df_final['cluster'] = kmeans.fit_predict(X_scaled)

# =========================
# SAVE FINAL DATA (VERY IMPORTANT)
# =========================
df_final.to_csv("final_data.csv", index=False)

print(" final_data.csv created successfully with cluster column!")

print(df_final.columns)

"""## Insight 1 (Performance)

Average PnL and win rate differ between Fear and Greed regimes, indicating that market sentiment impacts trading outcomes.

## Insight 2 (Behavior)

Traders adjust behavior based on sentiment — trading frequency and position sizes vary across Fear vs Greed periods.

## Insight 3 (Risk)

High-risk traders (larger position sizes) exhibit higher PnL volatility and are more sensitive to sentiment shifts.

## Insight 4

Consistent traders maintain stable performance across sentiment regimes, while inconsistent traders are more affected by market conditions.

## Strategy Recommendations
##1. Risk Adjustment Based on Market Sentiment

During Fear periods, traders should reduce position sizes, particularly those in high-risk segments. This helps mitigate drawdowns caused by increased market volatility and uncertainty.

##2. Selective Aggression in Greed Markets

During Greed periods, only consistent traders (high win rate) should increase trading frequency and position size. Inconsistent traders should maintain lower activity to avoid losses due to overtrading.

## 3. Trade Frequency Control

Trading frequency should be reduced during Fear periods, especially for low win-rate traders, to avoid panic-driven decisions and unnecessary losses.


"""
