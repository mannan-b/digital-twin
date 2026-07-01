import streamlit as st
import numpy as np
import torch
import matplotlib.pyplot as plt
import os
import sys

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.loaders.imd_parser import IMDDataParser
from data.preprocessing.transformers import ClimatePreprocessor
from models.extreme_head import ClimateDigitalTwinV1
from twin.state_manager import ClimateTwinState, ClimateTwinEngine, ClimateState
from simulation.sensitivity import run_warming_scenario, run_rainfall_scenario

# Set Streamlit page config
st.set_page_config(page_title="India Climate Digital Twin", layout="wide")

st.title("🇮🇳 AI-Powered Climate Digital Twin of India")
st.markdown("""
This dashboard represents a Proof-of-Concept for an **AI-powered Extreme Event-Aware Climate Digital Twin** of India.
It utilizes historical IMD gridded daily rainfall and temperature observations, downscaling/upsampling grids, and a lightweight **Spatio-Temporal ConvLSTM encoder** model combined with multi-task prediction heads.
""")

# Grid size configuration (Full India Grid)
PILOT_CROP = None

# File paths
rain_path = r"data/Rainfall_ind2025_rfp25.grd"
tmax_path = r"data/Maxtemp_MaxT_2025.GRD"
tmin_path = r"data/Mintemp_MinT_2025.GRD"

import datetime

# Helper function to get date from Day Index
def get_date_str(day):
    base_date = datetime.date(2025, 1, 1)
    selected_date = base_date + datetime.timedelta(days=int(day) - 1)
    return selected_date.strftime("%d %b %Y")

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
    st.success("Successfully loaded model checkpoints and preprocessed observation datasets!")
except Exception as e:
    st.error(f"Error loading datasets or checkpoints. Ensure training has completed first. Details: {e}")
    st.stop()

# Sidebar controls
st.sidebar.header("Digital Twin Controls")

# Selection of Day (valid test set indices are between 7 and 364)
day_idx = st.sidebar.slider("Select Day of Year 2025 (Jan 08 - Dec 31)", min_value=7, max_value=364, value=180)

st.sidebar.header("What-If Simulation Scenarios")
temp_delta = st.sidebar.slider("Warming Scenario: Temp Increase (°C)", min_value=0.0, max_value=4.0, value=0.0, step=0.5)
rain_scale = st.sidebar.slider("Rainfall Scenario: Precipitation Scaling (%)", min_value=-50, max_value=50, value=0, step=10)

# Main Dashboard layout
col1, col2 = st.columns([1, 3])

with col1:
    st.subheader("Twin State & Memory")
    
    # Initialize engine if not already in session state
    if 'engine' not in st.session_state:
        st.session_state.engine = ClimateTwinEngine(model=model, device='cpu', preprocessor=preprocessor, parser=parser)
        st.session_state.last_day_idx = -1
        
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

    # Generate tomorrow's forecast
    tomorrow_timestamp = get_date_str(day_idx + 2)
    forecast_state = st.session_state.engine.forecast(num_samples=10, crop_region=None, timestamp=tomorrow_timestamp)
    
    current_state = st.session_state.engine.get_current_state()
    previous_state = st.session_state.engine.previous_state
    
    forecast = {
        'rainfall_mm': forecast_state.rainfall,
        'rainfall_uncertainty': forecast_state.metadata['rainfall_uncertainty'],
        'tmax_celsius': forecast_state.tmax,
        'tmin_celsius': forecast_state.tmin,
        'extreme_probability': forecast_state.extreme_probability
    }
    
    # Enforce physical colorbar scales based on observed max rainfall (Task 1)
    target_day_idx = min(day_idx + 1, rain_aligned.shape[0] - 1)
    tomorrow_rain_raw = rain_aligned[target_day_idx]
    land_obs_rain = tomorrow_rain_raw[mask == 1]
    max_obs_rain = np.max(land_obs_rain) if len(land_obs_rain) > 0 else 0.0
    rain_zmax = 300.0 if max_obs_rain > 50.0 else 50.0
    
    date_str = f"2025-Day-{day_idx}"
    state_vector = {
        'date': date_str,
        'embedding': st.session_state.engine.hidden_state[0][0].cpu().detach().numpy(),
        'extreme_risk': float(np.nanmean(forecast_state.extreme_probability)) if np.any(~np.isnan(forecast_state.extreme_probability)) else 0.0,
        'uncertainty': float(np.nanmean(forecast['rainfall_uncertainty'])) if np.any(~np.isnan(forecast['rainfall_uncertainty'])) else 0.0
    }
    
    st.metric("State Vector Date", state_vector['date'])
    st.metric("Avg Regional Extreme Risk", f"{state_vector['extreme_risk']*100:.2f}%")
    st.metric("Avg Regional Uncertainty", f"{state_vector['uncertainty']:.4f}")
    
    # Visualizing latent state embedding representation
    st.markdown("**Latent State Embedding Map**")
    fig_embed, ax_embed = plt.subplots(figsize=(4, 4))
    # Plot first channel of the ConvLSTM hidden state
    ax_embed.imshow(state_vector['embedding'][0], origin='lower', cmap='plasma')
    ax_embed.set_xticks([])
    ax_embed.set_yticks([])
    st.pyplot(fig_embed)
    plt.close()

with col2:
    st.subheader("Forecast Predictions & Spatial Maps")
    
    # Create tabs
    tab1, tab2 = st.tabs(["Standard Forecasts", "Scenario Simulation Diffs"])
    
    with tab1:
        # Display 2x2 grid of predictions
        fig, axes = plt.subplots(2, 2, figsize=(10, 8))
        
        # Rainfall map
        im0 = axes[0, 0].imshow(forecast['rainfall_mm'], origin='lower', cmap='Blues', vmin=0.0, vmax=rain_zmax)
        axes[0, 0].set_title("Tomorrow's Rainfall Forecast (mm/day)")
        fig.colorbar(im0, ax=axes[0, 0])
        
        # Tmax map
        im1 = axes[0, 1].imshow(forecast['tmax_celsius'], origin='lower', cmap='Oranges')
        axes[0, 1].set_title("Tomorrow's Tmax Forecast (°C)")
        fig.colorbar(im1, ax=axes[0, 1])
        
        # Extreme Risk map
        im2 = axes[1, 0].imshow(forecast['extreme_probability'], origin='lower', cmap='Reds', vmin=0, vmax=1)
        axes[1, 0].set_title("Extreme Rain Probability (0.0 to 1.0)")
        fig.colorbar(im2, ax=axes[1, 0])
        
        # Uncertainty map
        im3 = axes[1, 1].imshow(forecast['rainfall_uncertainty'], origin='lower', cmap='Purples')
        axes[1, 1].set_title("Forecasting Uncertainty (MC Dropout Variance)")
        fig.colorbar(im3, ax=axes[1, 1])
        
        for ax in axes.flat:
            ax.set_xticks([])
            ax.set_yticks([])
            
        st.pyplot(fig)
        plt.close()
        
    with tab2:
        if temp_delta == 0.0 and rain_scale == 0:
            st.info("Adjust the sliders in the sidebar to simulate what-if warming or rainfall scenarios and inspect the resulting change maps.")
        else:
            # Construct raw sequence for simulation
            rain_seq = rain_aligned[day_idx-7:day_idx]
            tmax_seq = tmax_aligned[day_idx-7:day_idx]
            tmin_seq = tmin_aligned[day_idx-7:day_idx]
            raw_seq = np.stack([rain_seq, tmax_seq, tmin_seq], axis=1) # (7, 3, 129, 135)
            
            # Run appropriate simulations
            # We can run both if user adjusted both, but for mapping:
            # Let's run warming first if temp_delta > 0
            scen_results = forecast
            diff_results = None
            
            if temp_delta > 0.0:
                _, scen_results, diff_results = run_warming_scenario(
                    model=model,
                    preprocessor=preprocessor,
                    raw_sequence=raw_seq,
                    delta_temp=temp_delta,
                    device='cpu',
                    num_samples=10,
                    crop_region=None
                )
                
            elif rain_scale != 0:
                scale_factor = 1.0 + (rain_scale / 100.0)
                _, scen_results, diff_results = run_rainfall_scenario(
                    model=model,
                    preprocessor=preprocessor,
                    raw_sequence=raw_seq,
                    scale_factor=scale_factor,
                    device='cpu',
                    num_samples=10,
                    crop_region=None
                )
                
            if diff_results is not None:
                st.markdown(f"### Scenario Results: Tmax Temp Delta = +{temp_delta}°C | Rainfall Scale = {rain_scale}%")
                
                fig_diff, axes_diff = plt.subplots(2, 2, figsize=(10, 8))
                
                # Baseline vs Scenario Tmax difference
                im_d0 = axes_diff[0, 0].imshow(diff_results['tmax_diff'], origin='lower', cmap='coolwarm', vmin=-2, vmax=2)
                axes_diff[0, 0].set_title("Temperature Change Map (°C)")
                fig_diff.colorbar(im_d0, ax=axes_diff[0, 0])
                
                # Rainfall difference
                im_d1 = axes_diff[0, 1].imshow(diff_results['rainfall_diff'], origin='lower', cmap='RdBu', vmin=-rain_zmax/5.0, vmax=rain_zmax/5.0)
                axes_diff[0, 1].set_title("Rainfall Change Map (mm/day)")
                fig_diff.colorbar(im_d1, ax=axes_diff[0, 1])
                
                # Extreme risk probability change
                im_d2 = axes_diff[1, 0].imshow(diff_results['extreme_probability_diff'], origin='lower', cmap='PRGn', vmin=-0.2, vmax=0.2)
                axes_diff[1, 0].set_title("Extreme Probability Shift")
                fig_diff.colorbar(im_d2, ax=axes_diff[1, 0])
                
                # Scenario Tomorrow's Tmax Map
                im_d3 = axes_diff[1, 1].imshow(scen_results['tmax_celsius'], origin='lower', cmap='Oranges')
                axes_diff[1, 1].set_title("Scenario Tomorrow's Tmax (°C)")
                fig_diff.colorbar(im_d3, ax=axes_diff[1, 1])
                
                for ax in axes_diff.flat:
                    ax.set_xticks([])
                    ax.set_yticks([])
                    
                st.pyplot(fig_diff)
                plt.close()
