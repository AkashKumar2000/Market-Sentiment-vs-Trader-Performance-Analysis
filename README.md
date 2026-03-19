# Trader Behavior vs Market Sentiment Analysis

## 📌 Objective

Analyze how market sentiment (Fear vs Greed) impacts trader behavior and performance using Hyperliquid trading data.

---

## ⚙️ Methodology

1. **Data Preparation**

   * Cleaned and aligned trade data with sentiment data on a daily level
   * Created key metrics:

     * Daily PnL per trader
     * Win rate
     * Average trade size (risk proxy)
     * Number of trades
     * Long/Short ratio

2. **Analysis**

   * Compared performance across Fear vs Greed regimes
   * Studied behavioral changes (activity, risk-taking, bias)
   * Segmented traders:

     * High vs Low risk
     * High vs Low activity
     * Consistent vs Inconsistent traders

3. **Modeling (Bonus)**

   * Built a classification model to predict next-day profitability
   * Applied clustering to identify trader archetypes

---

## 📊 Key Insights

* Trader performance varies significantly across sentiment regimes
* During Fear periods, volatility increases and performance becomes unstable
* Traders tend to change behavior:

  * Trade frequency and position sizes vary with sentiment
* High-risk traders show higher sensitivity to market conditions
* Consistent traders perform more robustly across regimes

---

## 💡 Strategy Recommendations

1. **Risk Reduction in Fear Markets**

   * Reduce position sizes during Fear periods
   * Helps mitigate drawdowns and volatility exposure

2. **Selective Aggression in Greed Markets**

   * Increase trading activity only for consistent traders
   * Avoid overtrading for low win-rate traders

---

## 🚀 How to Run

### Run Notebook

Open `notebook.ipynb` in Jupyter/Colab and execute all cells.

### Run Dashboard

```bash
pip install -r requirements.txt
streamlit run app.py
```

---

## 📁 Files

* `notebook.ipynb` → Full analysis
* `app.py` → Streamlit dashboard
* `final_data.csv` → Processed dataset
* `outputs/` → Charts & visualizations

---
