import torch
# Monkey-patch to fix streamlit file watcher bug with PyTorch on Python 3.13
torch.classes.__path__ = []

import streamlit as st
import numpy as np
import os
import sys
import datetime
import pandas as pd
import io
from typing import Optional

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.loaders.imd_parser import IMDDataParser
from data.preprocessing.transformers import ClimatePreprocessor
from models.extreme_head import ClimateDigitalTwinV1
from twin.state_manager import ClimateTwinState, ClimateTwinEngine, ClimateState
from simulation.sensitivity import run_warming_scenario, run_rainfall_scenario

# Set Streamlit page config
st.set_page_config(
    page_title="India Climate Digital Twin", 
    page_icon=":material/public:",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Plotly imports check
try:
    import plotly.express as px
    import plotly.graph_objects as go
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False
    import matplotlib.pyplot as plt

# Grid size configuration (Full India Grid)
PILOT_CROP = None

# File paths pointing to local workspace data
rain_path = r"data/Rainfall_ind2025_rfp25.grd"
tmax_path = r"data/Maxtemp_MaxT_2025.GRD"
tmin_path = r"data/Mintemp_MinT_2025.GRD"

# Load data and cache it
@st.cache_resource
def load_and_preprocess_data(model_mtime, preprocessor_mtime):
    parser = IMDDataParser()
    rain_data = parser.read_binary_grd(rain_path, parser.rain_shape, 365)
    tmax_data = parser.read_binary_grd(tmax_path, parser.temp_shape, 365)
    tmin_data = parser.read_binary_grd(tmin_path, parser.temp_shape, 365)
    
    # Align grids
    rain_aligned, tmax_aligned, tmin_aligned = parser.align_grids(rain_data, tmax_data, tmin_data)
    mask = parser.create_land_mask(rain_aligned)
    
    # Set ocean pixels to NaN in raw rain observations (Task 6)
    rain_aligned = rain_aligned.copy()
    for t in range(rain_aligned.shape[0]):
        rain_aligned[t][mask == 0] = np.nan
    
    # Load preprocessor
    preprocessor = ClimatePreprocessor.load('checkpoints/preprocessor.pkl')
    tensor = preprocessor.transform(rain_aligned, tmax_aligned, tmin_aligned)
    
    # Load model
    model = ClimateDigitalTwinV1(in_channels=3, hidden_dim=16)
    model.load_state_dict(torch.load('checkpoints/best_climate_twin.pth'))
    model.eval()
    
    return parser, preprocessor, model, rain_aligned, tmax_aligned, tmin_aligned, tensor, mask

try:
    model_mtime = os.path.getmtime('checkpoints/best_climate_twin.pth')
    preprocessor_mtime = os.path.getmtime('checkpoints/preprocessor.pkl')
    parser, preprocessor, model, rain_aligned, tmax_aligned, tmin_aligned, tensor, mask = load_and_preprocess_data(model_mtime, preprocessor_mtime)
except Exception as e:
    st.error(f"Error loading datasets or checkpoints. Ensure training has completed first. Details: {e}")
    st.stop()

# Helper function to get date from Day Index
def get_date_str(day):
    base_date = datetime.date(2025, 1, 1)
    selected_date = base_date + datetime.timedelta(days=int(day) - 1)
    return selected_date.strftime("%d %b %Y")

# Sidebar Controls Grouping
st.sidebar.markdown("## :material/settings: Climate Twin Controls")
st.sidebar.divider()

# Group 1: Data Controls
with st.sidebar.expander(":material/calendar_today: Data Controls", expanded=True):
    if "day_slider_val" not in st.session_state:
        st.session_state.day_slider_val = 180
    day_idx = st.slider(
        "Select Day of Year 2025 (Jan 08 - Dec 31)",
        min_value=7,
        max_value=364,
        key="day_slider_val",
        help="Select the day in the validation year 2025 to run next-day predictions."
    )
    st.info(f"**Forecast Date Target:** {get_date_str(day_idx + 1)}")

# Group 2: Forecast Controls
with st.sidebar.expander(":material/online_prediction: Forecast Controls", expanded=True):
    mc_samples = st.slider(
        "Monte Carlo Dropout Samples",
        min_value=5,
        max_value=50,
        value=15,
        step=5,
        help="Number of forward passes to run with active dropout to compute ensemble statistics and uncertainty variance."
    )
    st.caption("Higher values improve uncertainty map quality but increase model execution time.")
    horizon_str = st.selectbox(
        "Simulation Horizon",
        ["1 day", "3 days", "7 days", "14 days", "30 days"],
        index=2,
        help="Select simulation horizon to forecast future states recursively."
    )
    horizon_days = int(horizon_str.split()[0])

# Group 3: Scenario Controls (What-If)
with st.sidebar.expander(":material/public: Scenario Controls", expanded=True):
    temp_delta = st.slider(
        "Warming Scenario: Temp Increase (°C)",
        min_value=0.0,
        max_value=4.0,
        value=0.0,
        step=0.5,
        help="Add temperature delta to raw historical observations to simulate warming."
    )
    rain_scale = st.slider(
        "Rainfall Scenario: Scaling (%)",
        min_value=-50,
        max_value=50,
        value=0,
        step=10,
        help="Scale raw precipitation observations by scaling percentage."
    )

# Group 4: Advanced Options
with st.sidebar.expander(":material/tune: Advanced Options", expanded=False):
    device = st.selectbox(
        "PyTorch Device",
        options=["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"],
        index=0,
        help="Select CPU or GPU acceleration."
    )
    st.text_input("Checkpoint loaded", value="checkpoints/best_climate_twin.pth", disabled=True)
    st.markdown("**Grid Bounding Box (Pilot Crop):**")
    st.code(f"Rows: 0-{mask.shape[0]}\nCols: 0-{mask.shape[1]}")

# Header
st.title("AI-Powered Climate Digital Twin")
st.markdown("##### Real-time AI Climate Intelligence for India")

# Initialize engine if not already in session state
if 'engine' not in st.session_state:
    st.session_state.engine = ClimateTwinEngine(model=model, device=device, preprocessor=preprocessor, parser=parser)
    st.session_state.last_day_idx = -1
    st.session_state.last_horizon = -1

# Add sidebar reset option
if st.sidebar.button(":material/restart_alt: Reset Climate Twin Engine"):
    st.session_state.engine.reset()
    st.session_state.last_day_idx = -1
    st.session_state.last_horizon = -1
    st.success("Digital Twin Engine has been reset.")
    st.rerun()

# Run initialization and update only when day context changes
if st.session_state.last_day_idx != day_idx:
    # Grab previous 7 days sequence
    hist_seq = tensor[day_idx-7:day_idx]
    hist_tensor = torch.FloatTensor(hist_seq).unsqueeze(0)
    timestamp_seq = [get_date_str(d + 1) for d in range(day_idx - 7, day_idx)]
    
    st.session_state.engine.initialize(hist_tensor, timestamp_seq, crop_region=None)
    
    # Update with today's observation
    today_obs = tensor[day_idx]
    today_obs_tensor = torch.FloatTensor(today_obs).unsqueeze(0)
    today_timestamp = get_date_str(day_idx + 1)
    
    st.session_state.engine.update(today_obs_tensor, today_timestamp, crop_region=None)
    st.session_state.last_day_idx = day_idx
    # Run initial simulation
    st.session_state.engine.simulate(days=horizon_days, crop_region=None, num_samples=mc_samples)
    st.session_state.last_horizon = horizon_days

# Re-simulate if horizon increases or changes
elif st.session_state.last_horizon != horizon_days:
    st.session_state.engine.simulate(days=horizon_days, crop_region=None, num_samples=mc_samples)
    st.session_state.last_horizon = horizon_days

# Retrieve states
current_state = st.session_state.engine.get_current_state()
previous_state = st.session_state.engine.previous_state
timeline = st.session_state.engine.simulation_timeline
forecast_state = timeline[0] if len(timeline) > 0 else None

# Simulation Timeline Navigation in sidebar
st.sidebar.markdown("---")
st.sidebar.subheader(":material/timeline: Simulation Navigation")

inspect_day = st.sidebar.slider(
    "Select Day to Inspect",
    min_value=0,
    max_value=len(timeline),
    value=1 if len(timeline) > 0 else 0,
    format="Day +%d"
)

# Retrieve the selected state
if inspect_day == 0:
    inspected_state = current_state
    state_label = "Current State"
else:
    inspected_state = timeline[inspect_day - 1]
    state_label = f"Simulated Day +{inspect_day}"

# Synchronize With Observation button
if inspect_day > 0 and (day_idx + inspect_day < 365):
    if st.sidebar.button(":material/sync: Synchronize Day with Observation"):
        # Update twin recurrent memory with real observations up to target day
        for d in range(1, inspect_day + 1):
            target_day = day_idx + d
            obs = tensor[target_day]
            obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
            timestamp = get_date_str(target_day + 1)
            st.session_state.engine.update(obs_tensor, timestamp, crop_region=None)
            
        # Advance the slider index to the synchronized day
        st.session_state.day_slider_val = day_idx + inspect_day
        st.session_state.last_day_idx = day_idx + inspect_day
        
        # Re-run simulation from this corrected state
        st.session_state.engine.simulate(days=horizon_days, crop_region=None, num_samples=mc_samples)
        st.success(f"Synchronized with observations up to {get_date_str(day_idx + inspect_day + 1)}! Simulation resumed from corrected state.")
        st.rerun()

# Map outputs for backward compatibility with downstream display logic
if inspected_state:
    rain_map = inspected_state.rainfall
    tmax_map = inspected_state.tmax
    tmin_map = inspected_state.tmin
    risk_map = inspected_state.extreme_probability
    unc_map = inspected_state.metadata.get("rainfall_uncertainty", np.zeros_like(rain_map))
    
    forecast = {
        'rainfall_mm': rain_map,
        'rainfall_uncertainty': unc_map,
        'tmax_celsius': tmax_map,
        'tmin_celsius': tmin_map,
        'extreme_probability': risk_map
    }
    
    # Embedding and state vector
    h_t_val = inspected_state.latent_hidden_state[0] if inspected_state.latent_hidden_state else st.session_state.engine.hidden_state[0]
    date_str = inspected_state.timestamp
    state_vector = {
        'date': date_str,
        'embedding': h_t_val[0].cpu().detach().numpy(),
        'extreme_risk': float(np.nanmean(risk_map)) if np.any(~np.isnan(risk_map)) else 0.0,
        'uncertainty': float(np.nanmean(unc_map)) if np.any(~np.isnan(unc_map)) else 0.0
    }
else:
    # Fallbacks
    rain_map = np.zeros((32, 32))
    tmax_map = np.zeros((32, 32))
    tmin_map = np.zeros((32, 32))
    risk_map = np.zeros((32, 32))
    unc_map = np.zeros((32, 32))
    forecast = {
        'rainfall_mm': rain_map,
        'rainfall_uncertainty': unc_map,
        'tmax_celsius': tmax_map,
        'tmin_celsius': tmin_map,
        'extreme_probability': risk_map
    }
    state_vector = {}

# Metadata row
m_col1, m_col2, m_col3, m_col4 = st.columns(4)
with m_col1:
    st.success("Model Status: Active :material/check_circle:")
with m_col2:
    st.info(f"Loaded Test Year: 2025 :material/calendar_month:")
with m_col3:
    st.warning(f"Date: {date_str} ({state_label}) :material/today:")
with m_col4:
    st.info("Checkpoint: `best_climate_twin.pth` :material/save:")

st.divider()

# Enforce physical colorbar scales based on observed max rainfall (Task 1)
target_day_idx = min(day_idx + 1, rain_aligned.shape[0] - 1)
tomorrow_rain_raw = rain_aligned[target_day_idx]
land_obs_rain = tomorrow_rain_raw[mask == 1]
max_obs_rain = np.nanmax(land_obs_rain) if len(land_obs_rain) > 0 else 0.0
rain_zmax = 50.0 if max_obs_rain > 50.0 else 50.0

valid_rain = rain_map[~np.isnan(rain_map)]
valid_tmax = tmax_map[~np.isnan(tmax_map)]
valid_tmin = tmin_map[~np.isnan(tmin_map)]
valid_risk = risk_map[~np.isnan(risk_map)]
valid_unc = unc_map[~np.isnan(unc_map)]

avg_rain = float(np.mean(valid_rain)) if len(valid_rain) > 0 else 0.0
avg_tmax = float(np.mean(valid_tmax)) if len(valid_tmax) > 0 else 0.0
avg_tmin = float(np.mean(valid_tmin)) if len(valid_tmin) > 0 else 0.0
max_risk = float(np.max(valid_risk)) if len(valid_risk) > 0 else 0.0
avg_unc = float(np.mean(valid_unc)) if len(valid_unc) > 0 else 0.0
avg_risk = float(np.mean(valid_risk)) if len(valid_risk) > 0 else 0.0

# Calculate confidence text & color badge
if avg_unc < 0.02:
    confidence_text = "High"
    confidence_color = ":green[High]"
elif avg_unc < 0.06:
    confidence_text = "Medium"
    confidence_color = ":orange[Medium]"
else:
    confidence_text = "Low"
    confidence_color = ":red[Low]"

# Dynamic AI Assessment Generator
def generate_ai_summary_list(avg_r, avg_t_max, avg_t_min, max_rsk, avg_u):
    bullets = []
    
    # Rainfall
    if avg_r > 15.0:
        bullets.append(f":material/rainy: **Heavy Rainfall Alert**: Heavy rainfall expected over the pilot region (average: {avg_r:.1f} mm/day).")
    elif avg_r > 5.0:
        bullets.append(f":material/rainy: **Moderate Rainfall**: Moderate rainfall expected over the pilot region (average: {avg_r:.1f} mm/day).")
    else:
        bullets.append(f":material/wb_sunny: **Dry Weather**: Light or no precipitation is expected (average: {avg_r:.1f} mm/day).")
        
    # Temperature
    if avg_t_max > 32.0:
        bullets.append(f":material/thermostat: **Warm Conditions**: Warm day conditions expected with average Tmax peaking around {avg_t_max:.1f}°C.")
    elif avg_t_max < 22.0:
        bullets.append(f":material/ac_unit: **Cool Conditions**: Cool day conditions expected with average Tmax around {avg_t_max:.1f}°C.")
    else:
        bullets.append(f":material/thermostat: **Moderate Temp**: Pleasant day conditions expected. Avg Tmax: {avg_t_max:.1f}°C, Avg Tmin: {avg_t_min:.1f}°C.")
        
    # Extreme Risk
    if max_rsk > 0.7:
        bullets.append(f":material/error: **CRITICAL**: Extreme rainfall probability is HIGH (max risk: {max_rsk*100:.1f}%).")
    elif max_rsk > 0.3:
        bullets.append(f":material/warning: **WARNING**: Moderate probability of extreme rainfall detected (max risk: {max_rsk*100:.1f}%).")
    else:
        bullets.append(f":material/check_circle: **Low Extreme Risk**: Extreme rainfall probability remains low across all grid cells (max risk: {max_rsk*100:.1f}%).")
        
    # Confidence
    if avg_u < 0.02:
        bullets.append(f":material/verified_user: **High Confidence**: Model confidence is high based on tight ensemble variance ({avg_u:.4f}).")
    elif avg_u < 0.06:
        bullets.append(f":material/gpp_maybe: **Medium Confidence**: Model confidence is medium with moderate ensemble variance ({avg_u:.4f}).")
    else:
        bullets.append(f":material/gpp_bad: **Low Confidence**: Model confidence is low (higher uncertainty in rainfall patterns, variance: {avg_u:.4f}).")
        
    return bullets

ai_bullets = generate_ai_summary_list(avg_rain, avg_tmax, avg_tmin, max_risk, avg_unc)

# Top KPI Cards
kpi1, kpi2, kpi3, kpi4, kpi5, kpi6 = st.columns(6)
with kpi1:
    st.metric(":material/rainy: Avg Rainfall", f"{avg_rain:.2f} mm", help="Average predicted rainfall for tomorrow.")
with kpi2:
    st.metric(":material/thermostat: Avg Tmax", f"{avg_tmax:.1f} °C", help="Average predicted maximum temperature.")
with kpi3:
    st.metric(":material/ac_unit: Avg Tmin", f"{avg_tmin:.1f} °C", help="Average predicted minimum temperature.")
with kpi4:
    st.metric(":material/warning: Max Extreme Risk", f"{max_risk*100:.1f}%", help="Maximum predicted probability of extreme rainfall.")
with kpi5:
    st.metric(":material/verified_user: Confidence", confidence_text, delta=f"Var: {avg_unc:.4f}", delta_color="inverse", help="Prediction confidence badge based on MC Dropout variance.")
with kpi6:
    st.metric(":material/schedule: Horizon", "Tomorrow (24h)", help="Forecast temporal target.")

st.write("") # Spacing

# Plotly map drawing helper
def plot_plotly_map(data, title, colormap, zmin=None, zmax=None, label_name="Value"):
    fig = px.imshow(
        data,
        color_continuous_scale=colormap,
        origin='lower',
        zmin=zmin,
        zmax=zmax,
        labels={'color': label_name}
    )
    fig.update_layout(
        title={
            'text': title,
            'y': 0.95,
            'x': 0.5,
            'xanchor': 'center',
            'yanchor': 'top',
            'font': {'size': 14, 'color': '#e0e0e0'}
        },
        margin=dict(l=10, r=10, t=40, b=10),
        xaxis_visible=False,
        yaxis_visible=False,
        coloraxis_colorbar=dict(
            title=label_name,
            thicknessmode="pixels", thickness=12,
            lenmode="fraction", len=0.8,
            yanchor="middle", y=0.5
        ),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)'
    )
    return fig

# Matplotlib map drawing helper (fallback)
def plot_matplotlib_map(data, title, colormap, zmin=None, zmax=None, label_name="Value"):
    fig, ax = plt.subplots(figsize=(5, 4), facecolor='none')
    im = ax.imshow(data, origin='lower', cmap=colormap, vmin=zmin, vmax=zmax)
    ax.set_title(title, fontsize=10, fontweight='bold', pad=8)
    fig.colorbar(im, ax=ax, label=label_name, shrink=0.7)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['bottom'].set_visible(False)
    ax.spines['left'].set_visible(False)
    plt.tight_layout()
    return fig

# Grid renderer that chooses Plotly or Matplotlib
def render_heatmap_grid(data, title, colormap, zmin=None, zmax=None, label_name="Value"):
    if HAS_PLOTLY:
        fig = plot_plotly_map(data, title, colormap, zmin, zmax, label_name)
        st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})
    else:
        fig = plot_matplotlib_map(data, title, colormap, zmin, zmax, label_name)
        st.pyplot(fig)
        plt.close(fig)

# Helper to render small thumbnails
def render_thumbnail(data, title, colormap, zmin=None, zmax=None):
    if HAS_PLOTLY:
        fig = px.imshow(data, color_continuous_scale=colormap, origin='lower', zmin=zmin, zmax=zmax)
        fig.update_layout(
            height=130,
            margin=dict(l=5, r=5, t=25, b=5),
            xaxis_visible=False,
            yaxis_visible=False,
            coloraxis_showscale=False,
            title={'text': title, 'font': {'size': 11}, 'x': 0.5, 'xanchor': 'center'},
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)'
        )
        st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})
    else:
        fig, ax = plt.subplots(figsize=(2, 1.8), facecolor='none')
        ax.imshow(data, origin='lower', cmap=colormap, vmin=zmin, vmax=zmax)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title, fontsize=8)
        st.pyplot(fig)
        plt.close(fig)

# Helper to convert numpy array to CSV for download
def convert_array_to_csv(arr):
    df = pd.DataFrame(arr)
    csv_buf = io.StringIO()
    df.to_csv(csv_buf, index=False, header=False)
    return csv_buf.getvalue().encode('utf-8')

# Expand Modal dialog function
@st.dialog("Expanded Map Analysis", width="large")
def show_expanded_map(data, title, colormap, zmin, zmax, label_name, description):
    st.markdown(f"### {title}")
    st.write(description)
    if HAS_PLOTLY:
        fig = px.imshow(
            data,
            color_continuous_scale=colormap,
            origin='lower',
            zmin=zmin,
            zmax=zmax,
            labels={'color': label_name}
        )
        fig.update_layout(
            height=500,
            margin=dict(l=20, r=20, t=30, b=20),
            xaxis_visible=True,
            yaxis_visible=True,
            coloraxis_colorbar=dict(title=label_name)
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        fig, ax = plt.subplots(figsize=(8, 6))
        im = ax.imshow(data, origin='lower', cmap=colormap, vmin=zmin, vmax=zmax)
        fig.colorbar(im, ax=ax, label=label_name)
        st.pyplot(fig)
        plt.close(fig)
        
    # Spatial metrics
    valid_vals = data[~np.isnan(data)]
    if len(valid_vals) > 0:
        c1, c2, c3 = st.columns(3)
        c1.metric("Maximum Value", f"{np.max(valid_vals):.2f}")
        c2.metric("Mean Value", f"{np.mean(valid_vals):.2f}")
        c3.metric("Minimum Value", f"{np.min(valid_vals):.2f}")

# Main Tabs Layout with Material Icons
tabs = st.tabs([
    ":material/explore: Overview", 
    ":material/map: Forecast Maps", 
    ":material/science: Scenario Simulator", 
    ":material/memory: Digital Twin State", 
    ":material/analytics: Model Insights"
])

# ==================== TAB 1: OVERVIEW ====================
with tabs[0]:
    st.markdown("### :material/explore: Indian Climate Twin Overview")
    
    # Today's AI Assessment
    with st.container(border=True):
        st.markdown("#### :material/assignment: Today's AI Assessment")
        for bullet in ai_bullets:
            st.markdown(f"- {bullet}")
            
    # Risk Assessment and Progress bar
    st.markdown("#### :material/warning: Extreme Event Risk Visualizer")
    r_col1, r_col2 = st.columns([1, 2])
    with r_col1:
        st.markdown(f"**Average Regional Risk:** `{avg_risk*100:.1f}%`  \n**Maximum Grid cell Risk:** `{max_risk*100:.1f}%`  \n**Confidence Level:** {confidence_color}")
    with r_col2:
        st.progress(min(1.0, max_risk), text=f"Max Localized Extreme Risk Index: {max_risk:.2f}")

    # Observation vs Forecast Summary
    st.markdown("#### :material/analytics: Digital Twin States Comparison")
    
    # Calculate statistics for the states
    def get_state_stats(state: Optional[ClimateState]):
        if state is None:
            return {"avg_rain": 0.0, "avg_tmax": 0.0, "avg_tmin": 0.0, "avg_risk": 0.0}
        r_val = state.rainfall[~np.isnan(state.rainfall)]
        tx_val = state.tmax[~np.isnan(state.tmax)]
        tn_val = state.tmin[~np.isnan(state.tmin)]
        rk_val = state.extreme_probability[~np.isnan(state.extreme_probability)]
        return {
            "avg_rain": float(np.mean(r_val)) if len(r_val) > 0 else 0.0,
            "avg_tmax": float(np.mean(tx_val)) if len(tx_val) > 0 else 0.0,
            "avg_tmin": float(np.mean(tn_val)) if len(tn_val) > 0 else 0.0,
            "avg_risk": float(np.mean(rk_val)) if len(rk_val) > 0 else 0.0
        }
        
    current_stats = get_state_stats(current_state)
    previous_stats = get_state_stats(previous_state)
    forecast_stats = get_state_stats(forecast_state)

    sum_df = pd.DataFrame({
        "Meteorological Parameter": [
            "Average Precipitation Rate (mm/day)", 
            "Average Maximum Temp (°C)", 
            "Average Minimum Temp (°C)",
            "Average Extreme Event Risk Index (%)"
        ],
        f"Previous State ({previous_state.timestamp if previous_state else 'N/A'})": [
            f"{previous_stats['avg_rain']:.2f} mm" if previous_state else "N/A",
            f"{previous_stats['avg_tmax']:.1f} °C" if previous_state else "N/A",
            f"{previous_stats['avg_tmin']:.1f} °C" if previous_state else "N/A",
            f"{previous_stats['avg_risk']*100:.1f}%" if previous_state else "N/A"
        ],
        f"Current Twin State ({current_state.timestamp if current_state else 'N/A'})": [
            f"{current_stats['avg_rain']:.2f} mm" if current_state else "N/A",
            f"{current_stats['avg_tmax']:.1f} °C" if current_state else "N/A",
            f"{current_stats['avg_tmin']:.1f} °C" if current_state else "N/A",
            f"{current_stats['avg_risk']*100:.1f}%" if current_state else "N/A"
        ],
        f"Forecast State ({forecast_state.timestamp if forecast_state else 'N/A'})": [
            f"{forecast_stats['avg_rain']:.2f} mm" if forecast_state else "N/A",
            f"{forecast_stats['avg_tmax']:.1f} °C" if forecast_state else "N/A",
            f"{forecast_stats['avg_tmin']:.1f} °C" if forecast_state else "N/A",
            f"{forecast_stats['avg_risk']*100:.1f}%" if forecast_state else "N/A"
        ]
    })
    st.table(sum_df)
    
    # Small preview maps
    st.markdown("#### :material/map: Tomorrow's Spatial Forecast Preview")
    prev_c1, prev_c2, prev_c3, prev_c4 = st.columns(4)
    with prev_c1:
        render_thumbnail(rain_map, "Rainfall (mm/day)", "Blues", zmin=0.0, zmax=rain_zmax)
    with prev_c2:
        render_thumbnail(tmax_map, "Tmax (°C)", "Oranges")
    with prev_c3:
        render_thumbnail(risk_map, "Extreme Risk", "Reds", zmin=0.0, zmax=1.0)
    with prev_c4:
        render_thumbnail(unc_map, "Ensemble Uncertainty", "Purples")


# ==================== TAB 2: FORECAST MAPS ====================
with tabs[1]:
    st.markdown("### :material/map: Tomorrow's Forecast Spatial Maps")
    st.markdown("Interactive spatial grids showing the physical forecast parameters. Hover to check cell values, click **Expand** to view coordinates, or **Download** the raw CSV arrays.")
    
    m_row1_c1, m_row1_c2 = st.columns(2)
    
    with m_row1_c1:
        with st.container(border=True):
            st.markdown("#### :material/rainy: Rainfall Forecast")
            render_heatmap_grid(rain_map, "Rainfall Forecast", "Blues", zmin=0.0, zmax=rain_zmax, label_name="mm/day")
            st.caption("Expected rain accumulation rates mapped across the agricultural pilot grid.")
            col_b1, col_b2 = st.columns(2)
            with col_b1:
                if st.button(":material/zoom_in: Expand Rainfall", key="btn_exp_rain"):
                    show_expanded_map(
                        rain_map,
                        "Expected Rainfall Forecast",
                        "Blues",
                        0.0,
                        rain_zmax,
                        "mm/day",
                        "Tomorrow's predicted precipitation rate downscaled across the 32x32 crop pilot grid."
                    )
            with col_b2:
                st.download_button(
                    label=":material/download: Download Data",
                    data=convert_array_to_csv(rain_map),
                    file_name=f"rainfall_forecast_{get_date_str(day_idx + 1).replace(' ', '_')}.csv",
                    mime="text/csv",
                    key="btn_dl_rain"
                )

    with m_row1_c2:
        with st.container(border=True):
            st.markdown("#### :material/thermostat: Tmax Temperature")
            render_heatmap_grid(tmax_map, "Tmax Forecast", "Oranges", label_name="°C")
            st.caption("Maximum temperature values predicted for the next 24 hours.")
            col_b1, col_b2 = st.columns(2)
            with col_b1:
                if st.button(":material/zoom_in: Expand Tmax", key="btn_exp_tmax"):
                    show_expanded_map(
                        tmax_map,
                        "Maximum Temperature Forecast",
                        "Oranges",
                        None, None,
                        "°C",
                        "Tomorrow's predicted maximum grid-level temperature in Celsius."
                    )
            with col_b2:
                st.download_button(
                    label=":material/download: Download Data",
                    data=convert_array_to_csv(tmax_map),
                    file_name=f"tmax_forecast_{get_date_str(day_idx + 1).replace(' ', '_')}.csv",
                    mime="text/csv",
                    key="btn_dl_tmax"
                )

    st.write("") # Spacing

    m_row2_c1, m_row2_c2 = st.columns(2)
    
    with m_row2_c1:
        with st.container(border=True):
            st.markdown("#### :material/warning: Extreme Precipitation Risk")
            render_heatmap_grid(risk_map, "Extreme Risk Probability", "Reds", zmin=0.0, zmax=1.0, label_name="Risk")
            st.caption("Localized probability of heavy rain exceeding historic 95th percentile quantiles.")
            col_b1, col_b2 = st.columns(2)
            with col_b1:
                if st.button(":material/zoom_in: Expand Extreme Risk", key="btn_exp_risk"):
                    show_expanded_map(
                        risk_map,
                        "Extreme Rainfall Risk Probability",
                        "Reds",
                        0.0, 1.0,
                        "Risk",
                        "Spatio-temporal extreme event probability output from the ConvLSTM classification head."
                    )
            with col_b2:
                st.download_button(
                    label=":material/download: Download Data",
                    data=convert_array_to_csv(risk_map),
                    file_name=f"extreme_risk_{get_date_str(day_idx + 1).replace(' ', '_')}.csv",
                    mime="text/csv",
                    key="btn_dl_risk"
                )

    with m_row2_c2:
        with st.container(border=True):
            st.markdown("#### :material/shield_alert: Forecast Uncertainty")
            render_heatmap_grid(unc_map, "Uncertainty Variance", "Purples", label_name="Variance")
            st.caption("Estimated prediction variance across stochastic Monte Carlo Dropout forward passes.")
            col_b1, col_b2 = st.columns(2)
            with col_b1:
                if st.button(":material/zoom_in: Expand Uncertainty", key="btn_exp_unc"):
                    show_expanded_map(
                        unc_map,
                        "Model Prediction Uncertainty Map",
                        "Purples",
                        None, None,
                        "Variance",
                        "Epistemic uncertainty estimated as variance across forward passes with stochastic dropout enabled."
                    )
            with col_b2:
                st.download_button(
                    label=":material/download: Download Data",
                    data=convert_array_to_csv(unc_map),
                    file_name=f"uncertainty_variance_{get_date_str(day_idx + 1).replace(' ', '_')}.csv",
                    mime="text/csv",
                    key="btn_dl_unc"
                )


# ==================== TAB 3: SCENARIO SIMULATOR ====================
with tabs[2]:
    st.markdown("### :material/science: What-If Scenario Simulator")
    
    scen_active = (temp_delta > 0.0) or (rain_scale != 0)
    
    if not scen_active:
        st.info("💡 **What-If Scenario Simulation is currently inactive.**\nAdjust the **Warming Scenario (Temperature Increase)** or **Rainfall Scenario (Precipitation Scaling)** sliders in the left sidebar to execute simulations and view side-by-side comparisons.")
    else:
        # Run simulation using exact backend logic
        rain_seq = rain_aligned[day_idx-7:day_idx]
        tmax_seq = tmax_aligned[day_idx-7:day_idx]
        tmin_seq = tmin_aligned[day_idx-7:day_idx]
        raw_seq = np.stack([rain_seq, tmax_seq, tmin_seq], axis=1)
        
        scen_results = forecast
        diff_results = None
        
        with st.spinner("Executing Digital Twin climate scenario prediction..."):
            if temp_delta > 0.0:
                _, scen_results, diff_results = run_warming_scenario(
                    model=model,
                    preprocessor=preprocessor,
                    raw_sequence=raw_seq,
                    delta_temp=temp_delta,
                    device=device,
                    num_samples=mc_samples,
                    crop_region=None
                )
            elif rain_scale != 0:
                scale_factor = 1.0 + (rain_scale / 100.0)
                _, scen_results, diff_results = run_rainfall_scenario(
                    model=model,
                    preprocessor=preprocessor,
                    raw_sequence=raw_seq,
                    scale_factor=scale_factor,
                    device=device,
                    num_samples=mc_samples,
                    crop_region=None
                )
        
        if diff_results is not None:
            # Stats comparison banner
            avg_scen_rain = float(np.nanmean(scen_results['rainfall_mm']))
            delta_rain = avg_scen_rain - avg_rain
            
            avg_scen_tmax = float(np.nanmean(scen_results['tmax_celsius']))
            delta_tmax = avg_scen_tmax - avg_tmax
            
            avg_scen_risk = float(np.nanmean(scen_results['extreme_probability']))
            delta_risk = avg_scen_risk - avg_risk
            
            st.markdown(f"#### :material/analytics: Simulated Scenarios Delta Summary")
            st.markdown(f"Simulating: Temperature Delta: **+{temp_delta}°C** | Rainfall Scale: **{rain_scale}%**")
            
            sc_col1, sc_col2, sc_col3 = st.columns(3)
            with sc_col1:
                st.metric("Scenario Rainfall (Avg)", f"{avg_scen_rain:.2f} mm", delta=f"{delta_rain:.2f} mm")
            with sc_col2:
                st.metric("Scenario Tmax (Avg)", f"{avg_scen_tmax:.1f} °C", delta=f"{delta_tmax:.1f} °C")
            with sc_col3:
                st.metric("Scenario Extreme Risk (Avg)", f"{avg_scen_risk*100:.1f}%", delta=f"{delta_risk*100:.1f}%")
                
            st.divider()
            
            # Selectbox for simulator map variable
            sim_var = st.selectbox(
                "Select Meteorological Map Variable to compare:",
                options=["Precipitation Rate (mm/day)", "Tmax Temperature (°C)", "Extreme Event Risk"],
                index=0
            )
            
            if sim_var == "Precipitation Rate (mm/day)":
                base_data = rain_map
                scen_data = scen_results['rainfall_mm']
                diff_data = diff_results['rainfall_diff']
                var_title = "Rainfall"
                cmap_base = "Blues"
                cmap_scen = "Blues"
                cmap_diff = "RdBu"
                v_min_diff, v_max_diff = -rain_zmax/5.0, rain_zmax/5.0
                z_min_b, z_max_b = 0.0, rain_zmax
                val_unit = "mm/day"
            elif sim_var == "Tmax Temperature (°C)":
                base_data = tmax_map
                scen_data = scen_results['tmax_celsius']
                diff_data = diff_results['tmax_diff']
                var_title = "Tmax"
                cmap_base = "Oranges"
                cmap_scen = "Oranges"
                cmap_diff = "coolwarm"
                v_min_diff, v_max_diff = -2.0, 2.0
                z_min_b, z_max_b = None, None
                val_unit = "°C"
            else: # Extreme Risk
                base_data = risk_map
                scen_data = scen_results['extreme_probability']
                diff_data = diff_results['extreme_probability_diff']
                var_title = "Extreme Risk"
                cmap_base = "Reds"
                cmap_scen = "Reds"
                cmap_diff = "PRGn"
                v_min_diff, v_max_diff = -0.2, 0.2
                z_min_b, z_max_b = 0.0, 1.0
                val_unit = "Risk"
                
            # Split screen layout
            s_c1, s_c2, s_c3 = st.columns(3)
            
            with s_c1:
                st.markdown("##### 1. Baseline Forecast")
                render_heatmap_grid(base_data, f"Baseline {var_title}", cmap_base, zmin=z_min_b, zmax=z_max_b, label_name=val_unit)
                st.download_button(
                    label=":material/download: Download Baseline Map",
                    data=convert_array_to_csv(base_data),
                    file_name=f"baseline_{var_title.lower()}_{day_idx + 1}.csv",
                    mime="text/csv",
                    key="dl_sim_base"
                )
                
            with s_c2:
                st.markdown("##### 2. Scenario Forecast")
                render_heatmap_grid(scen_data, f"Scenario {var_title}", cmap_scen, zmin=z_min_b, zmax=z_max_b, label_name=val_unit)
                st.download_button(
                    label=":material/download: Download Scenario Map",
                    data=convert_array_to_csv(scen_data),
                    file_name=f"scenario_{var_title.lower()}_{day_idx + 1}.csv",
                    mime="text/csv",
                    key="dl_sim_scen"
                )
                
            with s_c3:
                st.markdown("##### 3. Scenario Difference")
                render_heatmap_grid(diff_data, f"Delta (Scenario - Baseline)", cmap_diff, zmin=v_min_diff, zmax=v_max_diff, label_name=val_unit)
                st.download_button(
                    label=":material/download: Download Difference Map",
                    data=convert_array_to_csv(diff_data),
                    file_name=f"difference_{var_title.lower()}_{day_idx + 1}.csv",
                    mime="text/csv",
                    key="dl_sim_diff"
                )


# ==================== TAB 4: DIGITAL TWIN STATE ====================
with tabs[3]:
    st.markdown("### :material/memory: ConvLSTM Digital Twin Recurrent State")
    st.markdown("The Digital Twin tracks climate state variables dynamically. Below is the metadata and the latent spatial representation of the twin's memory.")
    
    dt_c1, dt_c2 = st.columns([1, 2])
    
    with dt_c1:
        with st.container(border=True):
            st.markdown("#### Twin State Vector Summary")
            st.markdown(f"**Test Observation Date:** `{state_vector['date']}`")
            st.markdown(f"**Hidden Dimension Shape:** `{state_vector['embedding'].shape}` (channels, height, width)")
            st.markdown(f"**Average Regional Extreme Risk:** `{state_vector['extreme_risk']*100:.2f}%`")
            st.markdown(f"**Average Regional Uncertainty:** `{state_vector['uncertainty']:.5f}`")
            st.markdown(f"**Compute Device:** `{device.upper()}`")
            
            # Export State Summary Text
            sum_txt = (
                f"India Climate Digital Twin State Summary\n"
                f"=========================================\n"
                f"Observation Date: {get_date_str(day_idx)} (Day index {day_idx})\n"
                f"Forecast Target Date: {get_date_str(day_idx + 1)} (Day index {day_idx + 1})\n"
                f"Hidden cell state dimensions: {state_vector['embedding'].shape}\n"
                f"Average forecast rainfall: {avg_rain:.2f} mm/day\n"
                f"Average forecast extreme event risk: {state_vector['extreme_risk']*100:.2f}%\n"
                f"Average forecast uncertainty variance: {state_vector['uncertainty']:.5f}\n"
                f"Model checkpoint path: checkpoints/best_climate_twin.pth\n"
            )
            st.download_button(
                label=":material/download: Export State Summary Text",
                data=sum_txt,
                file_name=f"twin_state_summary_{get_date_str(day_idx + 1).replace(' ', '_')}.txt",
                mime="text/plain",
                key="btn_dl_state_text"
            )
            
    with dt_c2:
        with st.container(border=True):
            st.markdown("#### Latent Memory Embedding Visualizer")
            render_heatmap_grid(state_vector['embedding'][0], "ConvLSTM Hidden State (Channel 0)", "plasma", label_name="Activation")
            st.caption("Activation map of the first channel of the ConvLSTM hidden cell state memory representation ($h_t$).")
            
    st.divider()
    
    with st.expander("📚 Details: What does the Climate Digital Twin store?", expanded=False):
        st.markdown("""
        #### 🧠 Memory and State Mechanics
        The **Climate Digital Twin** maintains a recurrent memory of weather patterns across the crop pilot region using a **ConvLSTM (Convolutional Long Short-Term Memory)** network structure. It stores:
        
        1. **Recurrent Hidden State ($h_t$):**
           - Captures spatial features and high-level meteorological trends (e.g., pressure gradients, moisture transport patterns) over the last 7 days.
           - Direct spatial size matches the pilot crop region grid ($32 \\times 32$ pixels) with a depth of $16$ latent channels.
        
        2. **Recurrent Cell State ($c_t$):**
           - Keeps long-term climate anomalies and soil moisture memory.
           - Prevents gradients from vanishing, allowing the model to recall climate states from a week prior.
        
        3. **Ensemble Variance (Epistemic Uncertainty):**
           - Estimated dynamically by running Monte Carlo Dropout at inference time. This estimates the system's "confidence" in its physical predictions.
           
        #### ⚙️ How Feedback and Updates Work
        Each day, the model is fed the day's actual observations (Rainfall, Tmax, Tmin). The **Digital Twin State Manager** updates its internal hidden and cell states ($h_t, c_t \\to h_{t+1}, c_{t+1}$) by passing the new daily grid through the ConvLSTM cell. This updated memory is then decoded to produce tomorrow's physical predictions.
        """)


# ==================== TAB 5: MODEL INSIGHTS ====================
with tabs[4]:
    st.markdown("### :material/analytics: Operational AI & Model Architecture Insights")
    st.markdown("Review the pipeline architecture, dataset configurations, and inference design.")
    
    ins_col1, ins_col2 = st.columns([3, 2])
    
    with ins_col1:
        st.markdown("#### :material/settings: Pipeline Components & Workflow")
        
        st.markdown("""
        The climate intelligence platform executes predictions in a multi-stage workflow:
        
        1. **IMD Observational Ingestion**: Gridded binary observation files are parsed for daily rainfall, maximum temperature (Tmax), and minimum temperature (Tmin).
        2. **Spatial Alignment & Preprocessing**: Coarser temperature grids (1.0°) are upsampled/aligned to match the high-resolution rainfall grid (0.25°), normalized, and cropped to the $32 \\times 32$ Crop Pilot Bounding Box.
        3. **ConvLSTM Spatio-Temporal Encoder**: Recurrent memory cells process the 7-day input context sequence to build the recurrent hidden memory ($h_t$).
        4. **Shared Decoder & Dropout**: Extract shared spatial features from the hidden memory. Keeping Dropout active allows ensemble simulations.
        5. **Multi-Task Prediction Heads**: Separate convolutional decoders predict rainfall, temperatures, and extreme precipitation event probabilities.
        """)
        
        st.markdown("""
        **Pipeline Flow Diagram:**
        ```
        [ 7-Day Context Sequence ] (Rainfall, Tmax, Tmin)
                   │
                   ▼
        [ Spatio-Temporal Encoder (ConvLSTM Cell) ] ──► Updates [ Hidden State Memory (h_t) ]
                   │
                   ▼
        [ Shared Convolutional Decoder ] (32 Channels, Dropout Active)
                   │
         ┌─────────┼─────────┐
         ▼         ▼         ▼
        [Rain Head] [Temp Head] [Extreme Head]
         │         │         │
         ▼         ▼         ▼
        [Rainfall] [Tmax/Tmin] [Extreme Risk]
        ```
        """)
        
    with ins_col2:
        with st.container(border=True):
            st.markdown("#### :material/public: India Meteorological Department (IMD) Data Source")
            st.markdown("""
            - **Rainfall (0.25° grid)**: High-resolution daily gridded precipitation data.
            - **Temperature (1.00° grid)**: Daily maximum (Tmax) and minimum (Tmin) temperature data.
            - **Loaded Test Year**: 2025 (Gridded observations provided on disk).
            """)
            
        with st.container(border=True):
            st.markdown("#### :material/memory: ConvLSTM Model Hyperparameters")
            st.markdown("""
            - **Input Channels**: 3 (Precipitation, Tmax, Tmin)
            - **ConvLSTM Hidden Dimension**: 16 channels
            - **Encoder Kernel Size**: $3 \\times 3$
            - **Shared Decoder Dimension**: 32 channels
            - **Dropout Probability**: 20%
            - **Inference Mode**: Monte Carlo Dropout Enabled (stochastic decoding)
            """)
            
        with st.container(border=True):
            st.markdown("#### :material/shield_alert: Monte Carlo Dropout (Epistemic Uncertainty)")
            st.markdown("""
            Standard deterministic networks can produce overconfident incorrect predictions. 
            By keeping the **Dropout2d** layers active during inference and running $N$ Monte Carlo forward passes, the network samples different decoder weights. 
            The variance of the resulting rainfall predictions yields a map of **Forecasting Uncertainty**.
            """)
