import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


st.set_page_config(
    page_title="Predictive Maintenance Dashboard",
    page_icon="🚗",
    layout="wide"
)


@st.cache_data
def load_data():
    return pd.read_csv('data_with_anomalies.csv')

df = load_data()


st.title("🚗 Vehicle Predictive Maintenance Dashboard")
st.markdown("**AI-powered engine health monitoring | NASA CMAPSS Dataset**")
st.markdown("*Anomaly Detection: Isolation Forest | Forecasting: Meta Prophet*")
st.markdown("---")


st.sidebar.header("🔧 Engine Inspector")
st.sidebar.markdown("Select an engine to inspect its health in detail.")

engine_ids = sorted(df['engine_id'].unique())
selected_engine = st.sidebar.selectbox("Engine ID", engine_ids)


failure_predictions = {
    1: 192, 10: 223, 50: 199
}


engine_df_full = df[df['engine_id'] == selected_engine].copy()
# Show 80% snapshot for KPI cards 
snapshot_idx = int(len(engine_df_full) * 0.8)
engine_df = engine_df_full.iloc[:snapshot_idx].copy()

#
current_rul    = int(engine_df['RUL'].iloc[-1])
total_cycles   = int(engine_df['cycle'].max())
anomaly_count  = int(engine_df['anomaly'].sum())
anomaly_rate   = round(engine_df['anomaly'].mean() * 100, 1)
predicted_fail = failure_predictions.get(selected_engine, None)


if current_rul <= 30:
    st.error(
        f"⚠️ ENGINE {selected_engine} — CRITICAL: "
        f"Only {current_rul} cycles remaining. Immediate maintenance required!"
    )
elif current_rul <= 60:
    st.warning(
        f"🔶 ENGINE {selected_engine} — WARNING: "
        f"{current_rul} cycles remaining. Schedule maintenance soon."
    )
else:
    st.success(
        f"✅ ENGINE {selected_engine} — HEALTHY: "
        f"{current_rul} cycles remaining. No action needed."
    )


col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        label="🔄 Cycles Completed",
        value=f"{total_cycles}",
        delta="Engine runtime"
    )

with col2:
    st.metric(
        label="⏳ Remaining Useful Life",
        value=f"{current_rul} cycles",
        delta="Safe ✅" if current_rul > 60 else (
            "Warning ⚠️" if current_rul > 30 else "Critical 🔴"
        )
    )

with col3:
    st.metric(
        label="🤖 Anomalies Detected",
        value=f"{anomaly_count}",
        delta=f"{anomaly_rate}% of readings"
    )

with col4:
    if predicted_fail:
        cycles_to_fail = predicted_fail - total_cycles
        st.metric(
            label="🔮 Predicted Failure",
            value=f"Cycle {predicted_fail}",
            delta=f"{cycles_to_fail} cycles away"
        )
    else:
        st.metric(
            label="🔮 Predicted Failure",
            value="Not yet forecast",
            delta="Run forecasting model"
        )

st.markdown("---")


col_left, col_right = st.columns(2)

with col_left:
    st.subheader("📉 RUL Degradation Over Time")

    fig_rul = go.Figure()

    # RUL line
    fig_rul.add_trace(go.Scatter(
        x=engine_df['cycle'],
        y=engine_df['RUL'],
        mode='lines',
        name='Remaining Useful Life',
        line=dict(color='steelblue', width=2)
    ))

    # Danger zone line at RUL = 30
    fig_rul.add_hline(
        y=30,
        line_dash="dash",
        line_color="red",
        annotation_text="⚠️ Danger Zone (30 cycles)",
        annotation_position="top right"
    )

    # Predicted failure marker
    if predicted_fail:
        fig_rul.add_vline(
            x=predicted_fail,
            line_dash="dot",
            line_color="orange",
            annotation_text=f"🔮 Predicted Failure: Cycle {predicted_fail}",
            annotation_position="top left"
        )

    fig_rul.update_layout(
        xaxis_title="Engine Cycle",
        yaxis_title="Remaining Useful Life",
        showlegend=True,
        height=380
    )
    st.plotly_chart(fig_rul, use_container_width=True)

with col_right:
    st.subheader("🔴 AI Anomaly Detection")

    normal_pts   = engine_df[engine_df['anomaly'] == 0]
    anomaly_pts  = engine_df[engine_df['anomaly'] == 1]

    fig_anom = go.Figure()

    # Normal readings
    fig_anom.add_trace(go.Scatter(
        x=normal_pts['cycle'],
        y=normal_pts['s11'],
        mode='lines',
        name='Normal readings',
        line=dict(color='steelblue', width=1.5)
    ))

    # Anomaly points
    fig_anom.add_trace(go.Scatter(
        x=anomaly_pts['cycle'],
        y=anomaly_pts['s11'],
        mode='markers',
        name=f'Anomaly ({len(anomaly_pts)} detected)',
        marker=dict(color='red', size=8, symbol='x')
    ))

    fig_anom.update_layout(
        xaxis_title="Engine Cycle",
        yaxis_title="Sensor s11 Reading",
        showlegend=True,
        height=380
    )
    st.plotly_chart(fig_anom, use_container_width=True)


st.markdown("---")
st.subheader("🔬 Sensor Inspector")
st.markdown("Select any sensor to inspect its readings over time.")

sensor_options = ['s2', 's3', 's4', 's7', 's8',
                  's9', 's11', 's12', 's13', 's14']
sensor_options = [s for s in sensor_options if s in engine_df.columns]

col_sel, col_info = st.columns([1, 3])
with col_sel:
    selected_sensor = st.selectbox("Choose sensor", sensor_options)

with col_info:
    sensor_mean = engine_df[selected_sensor].mean()
    sensor_std  = engine_df[selected_sensor].std()
    st.markdown(f"""
    **Sensor {selected_sensor} stats for Engine {selected_engine}:**
    Average reading: `{sensor_mean:.2f}` | 
    Std deviation: `{sensor_std:.2f}`
    """)

fig_sensor = go.Figure()

# Raw sensor reading
fig_sensor.add_trace(go.Scatter(
    x=engine_df['cycle'],
    y=engine_df[selected_sensor],
    mode='lines',
    name=f'Sensor {selected_sensor}',
    line=dict(color='gray', width=1),
    opacity=0.6
))

# Rolling average (smoother line)
rolling_col = f'{selected_sensor}_rolling'
if rolling_col in engine_df.columns:
    fig_sensor.add_trace(go.Scatter(
        x=engine_df['cycle'],
        y=engine_df[rolling_col],
        mode='lines',
        name=f'Rolling average',
        line=dict(color='steelblue', width=2)
    ))

fig_sensor.update_layout(
    xaxis_title="Engine Cycle",
    yaxis_title=f"Sensor {selected_sensor} Reading",
    height=350
)
st.plotly_chart(fig_sensor, use_container_width=True)


st.markdown("---")
st.subheader("🚦 Full Fleet Health Overview")
st.markdown("Health status of all 100 engines in the dataset.")

# Show health at 80% of each engine's life
mid_life_rows = []
for eid, group in df.groupby('engine_id'):
    mid_idx = int(len(group) * 0.8)
    mid_row = group.iloc[mid_idx]
    mid_life_rows.append({
        'Engine'        : eid,
        'Cycles Run'    : int(mid_row['cycle']),
        'RUL Remaining' : int(mid_row['RUL']),
        'Anomalies'     : int(group['anomaly'].sum())
    })

fleet = pd.DataFrame(mid_life_rows)

# Assign status
def get_status(rul):
    if rul <= 30:
        return '🔴 Critical'
    elif rul <= 60:
        return '🟡 Warning'
    else:
        return '🟢 Healthy'

fleet['Status'] = fleet['RUL Remaining'].apply(get_status)

# Fleet summary stats
total_engines   = len(fleet)
critical_count  = len(fleet[fleet['Status'] == '🔴 Critical'])
warning_count   = len(fleet[fleet['Status'] == '🟡 Warning'])
healthy_count   = len(fleet[fleet['Status'] == '🟢 Healthy'])

# Fleet KPIs
fc1, fc2, fc3, fc4 = st.columns(4)
fc1.metric("Total Engines",    total_engines)
fc2.metric("🟢 Healthy",       healthy_count)
fc3.metric("🟡 Warning",       warning_count)
fc4.metric("🔴 Critical",      critical_count)

st.dataframe(
    fleet.sort_values('RUL Remaining'),
    use_container_width=True,
    height=400
)


st.markdown("---")
st.caption(
    "🚗 Predictive Maintenance Dashboard | "
    "Dataset: NASA CMAPSS | "
    "AI: Isolation Forest + Meta Prophet | "
    "Stack: Python · Streamlit · Plotly · scikit-learn"
)