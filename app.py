import streamlit as st
import pandas as pd

# Load data
df = pd.read_csv("final_data.csv")

# Clean column names
df.columns = df.columns.str.strip()

st.title("Trader Behavior vs Market Sentiment")

# Filter
sentiment = st.selectbox(
    "Select Sentiment",
    df['classification'].dropna().unique()
)

filtered = df[df['classification'] == sentiment]

# PnL
st.subheader("Average PnL")
st.bar_chart(filtered.groupby('date')['daily_pnl'].mean())

# Trades
st.subheader("Trade Frequency")
st.bar_chart(filtered.groupby('date')['num_trades'].mean())

# Cluster
st.subheader("Cluster Distribution")
st.bar_chart(df['cluster'].value_counts())