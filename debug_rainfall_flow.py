import os
import sys
import json
import numpy as np
import torch

# Add workspace path
sys.path.append(os.getcwd())

from data.loaders.imd_parser import IMDDataParser
from data.preprocessing.transformers import ClimatePreprocessor
from models.extreme_head import ClimateDigitalTwinV1

def get_stats(arr, name):
    valid = arr[~np.isnan(arr)] if np.any(np.isnan(arr)) else arr
    stats = {
        'shape': list(arr.shape),
        'min': float(np.min(valid)),
        'max': float(np.max(valid)),
        'mean': float(np.mean(valid)),
        'std': float(np.std(valid))
    }
    print(f"[{name}]")
    print(f"  Shape: {stats['shape']}")
    print(f"  Range: [{stats['min']:.4f}, {stats['max']:.4f}]")
    print(f"  Mean:  {stats['mean']:.4f} | Std: {stats['std']:.4f}")
    return stats

def main():
    print("=" * 60)
    print("AUDITING RAINFALL PIPELINE DATA FLOW")
    print("=" * 60)
    
    # Load dataset
    parser = IMDDataParser()
    rain = parser.read_binary_grd('data/Rainfall_ind2025_rfp25.grd', parser.rain_shape)
    tmax = parser.read_binary_grd('data/Maxtemp_MaxT_2025.GRD', parser.temp_shape)
    tmin = parser.read_binary_grd('data/Mintemp_MinT_2025.GRD', parser.temp_shape)
    
    rain_aligned, tmax_aligned, tmin_aligned = parser.align_grids(rain, tmax, tmin)
    mask = parser.create_land_mask(rain_aligned)
    
    preprocessor = ClimatePreprocessor.load('checkpoints/preprocessor.pkl')
    tensor = preprocessor.transform(rain_aligned, tmax_aligned, tmin_aligned)
    
    model = ClimateDigitalTwinV1(in_channels=3, hidden_dim=16)
    model.load_state_dict(torch.load('checkpoints/best_climate_twin.pth'))
    model.eval()
    
    PILOT_CROP = (50, 82, 50, 82)
    r_start, r_end, c_start, c_end = PILOT_CROP
    crop_mask = mask[r_start:r_end, c_start:c_end]
    
    # -------------------------------------------------
    # PATH 1: CURRENT OBSERVATION AUDIT (Day 180)
    # -------------------------------------------------
    print("\n--- PATH 1: CURRENT OBSERVATION (Day 180) ---")
    
    # 1. Raw IMD
    raw_rain_day = rain_aligned[180]
    raw_stats = get_stats(raw_rain_day, "1. Raw IMD Rain Grid (Day 180)")
    
    # 2. Preprocessor Transform
    trans_rain_day = tensor[180, 0] # channel 0 is rain
    trans_stats = get_stats(trans_rain_day, "2. Preprocessed Transformed Rain Grid (Day 180)")
    
    # 3. Dataset Tensor (cropped region)
    cropped_tensor = tensor[180, 0, r_start:r_end, c_start:c_end]
    crop_stats = get_stats(cropped_tensor, "3. Cropped Dataset Input Grid (Day 180)")
    
    # 4. Dashboard Current Observation (with correct NaN masking)
    today_rain_masked = raw_rain_day.copy()
    today_rain_masked[mask == 0] = np.nan
    obs_stats = get_stats(today_rain_masked[r_start:r_end, c_start:c_end], "4. Masked Dashboard Current Observation (Crop Region)")
    
    # -------------------------------------------------
    # PATH 2: MODEL FORECAST AUDIT (Day 181 forecast)
    # -------------------------------------------------
    print("\n--- PATH 2: MODEL FORECAST (Day 181 Target) ---")
    
    # 1. Model input sequence
    hist_seq = tensor[180-7:180, :, r_start:r_end, c_start:c_end]
    hist_tensor = torch.FloatTensor(hist_seq).unsqueeze(0)
    
    h_t, c_t = model.encoder_cell.init_hidden(batch_size=1, image_size=(32, 32))
    with torch.no_grad():
        for t in range(7):
            h_t, c_t = model.encoder_cell(hist_tensor[:, t], (h_t, c_t))
            
        today_obs = tensor[180, :, r_start:r_end, c_start:c_end]
        h_t, c_t = model.encoder_cell(torch.FloatTensor(today_obs).unsqueeze(0), (h_t, c_t))
        
        shared = model.shared_decoder(h_t)
        pred_rain_norm = model.rain_head(shared)[0, 0].cpu().numpy()
        
    model_stats = get_stats(pred_rain_norm, "1. Model Output Normalized Prediction")
    
    # 2. Inverse Transform
    pred_rain_mm = preprocessor.inverse_transform_rain(pred_rain_norm, crop_mask)
    inv_stats = get_stats(pred_rain_mm, "2. Inverse Transformed Rain (Physical mm/day)")
    
    # 3. Dashboard Forecast (masked)
    forecast_masked = pred_rain_mm.copy()
    forecast_masked[crop_mask == 0] = np.nan
    fc_stats = get_stats(forecast_masked, "3. Masked Dashboard Forecast Map")
    
    # Save debug results
    debug_log = {
        'path_1_observation': {
            'raw_imd_stats': raw_stats,
            'preprocessor_transformed_stats': trans_stats,
            'cropped_dataset_stats': crop_stats,
            'dashboard_current_obs_stats': obs_stats
        },
        'path_2_forecast': {
            'model_output_norm_stats': model_stats,
            'inverse_transformed_stats': inv_stats,
            'dashboard_forecast_stats': fc_stats
        }
    }
    
    with open('rainfall_pipeline_debug.json', 'w') as f:
        json.dump(debug_log, f, indent=4)
        
    print("\n" + "=" * 60)
    print("AUDIT COMPLETE. Saved statistics to: rainfall_pipeline_debug.json")
    print("=" * 60)

if __name__ == '__main__':
    main()
