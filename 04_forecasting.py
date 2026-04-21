# ============================================
# PHASE 3B — Failure Forecasting
# AI Technique: Meta's Prophet
# ============================================

import pandas as pd
import numpy as np
from prophet import Prophet
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

print("Loading data with anomalies...")
df = pd.read_csv('data_with_anomalies.csv')
print(f"Data loaded: {df.shape[0]} rows, {df['engine_id'].nunique()} engines")

# -----------------------------------------------
# WHAT IS PROPHET?
# -----------------------------------------------
# Prophet is a forecasting tool built by Meta (Facebook)
# It was designed to predict future values based on
# historical patterns — originally for business metrics
# like website traffic or sales.
#
# We use it here to answer:
# "Based on how this engine's RUL has been dropping,
#  when will it reach zero (failure)?"
#
# Prophet needs exactly 2 columns:
# 'ds' = timestamps (dates or times)
# 'y'  = the value we want to forecast (RUL)
#
# Since our data uses cycles not real dates,
# we convert cycles into dates starting from Jan 1 2024
# -----------------------------------------------

def forecast_engine(engine_id, df, show_plot=True):
    """
    Forecasts the Remaining Useful Life for one engine.
    Returns the predicted failure point.
    """
    print(f"\nForecasting Engine {engine_id}...")

    # Get data for this engine only
    engine_df = df[df['engine_id'] == engine_id].copy()
    total_cycles = engine_df['cycle'].max()
    final_rul = engine_df['RUL'].iloc[-1]

    print(f"  Cycles recorded : {total_cycles}")
    print(f"  Final RUL       : {final_rul} cycles remaining")

    # --- Convert cycles to dates for Prophet ---
    import datetime
    base_date = datetime.date(2024, 1, 1)

    prophet_df = pd.DataFrame({
        'ds': pd.to_datetime([
            base_date + datetime.timedelta(days=int(c))
            for c in engine_df['cycle']
        ]),
        'y': engine_df['RUL'].values
    })

    # --- Train Prophet model ---
    model = Prophet(
        changepoint_prior_scale=0.1,
        yearly_seasonality=False,
        weekly_seasonality=False,
        daily_seasonality=False,
        uncertainty_samples=200
    )

    model.fit(prophet_df)

    # --- Forecast 50 cycles into the future ---
    future = model.make_future_dataframe(periods=50)
    forecast = model.predict(future)

    # --- Find predicted failure point ---
    # Failure = when predicted RUL drops to 0 or below
    failure_rows = forecast[forecast['yhat'] <= 0]

    if not failure_rows.empty:
        failure_date = failure_rows['ds'].iloc[0]
        # Convert back to cycle number
        failure_cycle = total_cycles + (failure_date - prophet_df['ds'].iloc[-1]).days
        print(f"  ⚠️  Predicted failure at cycle : {failure_cycle}")
    else:
        failure_cycle = None
        print(f"  ✅ No failure predicted in next 50 cycles")

    # --- Save forecast to CSV ---
    forecast_out = forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].copy()
    forecast_out['engine_id'] = engine_id
    forecast_out.to_csv(
        f'forecast_engine_{engine_id}.csv',
        index=False
    )

    # --- Plot if requested ---
    if show_plot:
        fig, axes = plt.subplots(1, 2, figsize=(16, 5))

        # Plot 1: Full forecast with confidence band
        axes[0].fill_between(
            forecast['ds'],
            forecast['yhat_lower'],
            forecast['yhat_upper'],
            alpha=0.3,
            color='steelblue',
            label='Confidence range'
        )
        axes[0].plot(
            forecast['ds'],
            forecast['yhat'],
            color='steelblue',
            linewidth=2,
            label='Predicted RUL'
        )
        axes[0].plot(
            prophet_df['ds'],
            prophet_df['y'],
            color='black',
            linewidth=1,
            linestyle='--',
            label='Actual RUL'
        )
        axes[0].axhline(
            y=0,
            color='red',
            linestyle='--',
            linewidth=1.5,
            label='Failure point (RUL = 0)'
        )
        axes[0].axhline(
            y=30,
            color='orange',
            linestyle='--',
            linewidth=1.5,
            label='Danger zone (RUL = 30)'
        )
        axes[0].set_title(
            f'Engine {engine_id} — RUL Forecast (Prophet)',
            fontsize=13
        )
        axes[0].set_xlabel('Time (cycles as dates)')
        axes[0].set_ylabel('Remaining Useful Life')
        axes[0].legend(fontsize=8)

        # Plot 2: RUL degradation rate
        axes[1].plot(
            engine_df['cycle'],
            engine_df['RUL'],
            color='green',
            linewidth=2,
            label='Actual RUL over time'
        )
        # Highlight anomaly points on RUL curve
        anomaly_points = engine_df[engine_df['anomaly'] == 1]
        axes[1].scatter(
            anomaly_points['cycle'],
            anomaly_points['RUL'],
            color='red',
            s=40,
            zorder=5,
            label=f'Anomaly detected ({len(anomaly_points)} points)'
        )
        axes[1].axhline(
            y=30,
            color='orange',
            linestyle='--',
            label='Danger zone'
        )
        axes[1].set_title(
            f'Engine {engine_id} — RUL with Anomalies Marked',
            fontsize=13
        )
        axes[1].set_xlabel('Engine Cycle')
        axes[1].set_ylabel('Remaining Useful Life')
        axes[1].legend(fontsize=8)

        plt.tight_layout()
        plt.savefig(f'forecast_chart_engine_{engine_id}.png', dpi=150)
        plt.show()
        print(f"  Chart saved as forecast_chart_engine_{engine_id}.png ✅")

    return failure_cycle

# -----------------------------------------------
# Run forecasting for 3 engines
# Engine 1  — we've been tracking this one throughout
# Engine 10 — a mid-range engine
# Engine 50 — another sample
# -----------------------------------------------

print("\n========================================")
print("  FLEET FAILURE FORECAST REPORT")
print("========================================")

results = {}
for eid in [1, 10, 50]:
    failure_at = forecast_engine(eid, df, show_plot=(eid == 1))
    results[eid] = failure_at

# --- Print summary table ---
print("\n--- Forecast Summary ---")
print(f"{'Engine':<10} {'Predicted Failure Cycle':<25}")
print("-" * 35)
for eid, cycle in results.items():
    if cycle:
        print(f"Engine {eid:<5} Cycle {cycle}")
    else:
        print(f"Engine {eid:<5} No failure in forecast window")

print("\nForecasting complete! 🎯")