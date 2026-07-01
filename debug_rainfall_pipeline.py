import os
import sys
import numpy as np
import torch

# Ensure workspace root is in path
sys.path.append(os.getcwd())

from data.loaders.imd_parser import IMDDataParser
from data.preprocessing.transformers import ClimatePreprocessor
from data.loaders.twin_dataset import ClimateSequenceDataset
from models.extreme_head import ClimateDigitalTwinV1

def print_stats(name, array):
    """Prints shape, min, max, mean, % of zeros, and % of NaNs for a given array."""
    arr = np.array(array)
    shape = arr.shape
    total_elements = arr.size
    
    # Calculate % of NaNs
    nans_count = np.sum(np.isnan(arr))
    pct_nans = (nans_count / total_elements) * 100.0 if total_elements > 0 else 0.0
    
    # Mask NaNs for regular stats
    valid_arr = arr[~np.isnan(arr)]
    
    if valid_arr.size > 0:
        minimum = np.min(valid_arr)
        maximum = np.max(valid_arr)
        mean = np.mean(valid_arr)
        zeros_count = np.sum(valid_arr == 0.0)
        pct_zeros = (zeros_count / valid_arr.size) * 100.0
    else:
        minimum, maximum, mean, pct_zeros = np.nan, np.nan, np.nan, 0.0
        
    print(f"[{name}]")
    print(f"  Shape:               {shape}")
    print(f"  Min:                 {minimum:.4f}")
    print(f"  Max:                 {maximum:.4f}")
    print(f"  Mean:                {mean:.4f}")
    print(f"  Percentage of Zeros: {pct_zeros:.2f}%")
    print(f"  Percentage of NaNs:  {pct_nans:.2f}%")
    print("-" * 50)

def main():
    print("=" * 60)
    print("RUNNING CLIMATE DIGITAL TWIN RAINFALL PIPELINE DEBUGGER")
    print("=" * 60)
    
    # File paths
    rain_path = "data/Rainfall_ind2025_rfp25.grd"
    tmax_path = "data/Maxtemp_MaxT_2025.GRD"
    tmin_path = "data/Mintemp_MinT_2025.GRD"
    preprocessor_path = "checkpoints/preprocessor.pkl"
    model_path = "checkpoints/best_climate_twin.pth"
    
    # Bounding box for crop pilot region
    PILOT_CROP = (50, 82, 50, 82)
    
    # ----------------------------------------------------
    # CHECK 1: RAW DATA IMD PARSING
    # ----------------------------------------------------
    print("\n--- CHECK 1: RAW DATA ---")
    parser = IMDDataParser()
    rain_raw = parser.read_binary_grd(rain_path, parser.rain_shape)
    tmax_raw = parser.read_binary_grd(tmax_path, parser.temp_shape)
    tmin_raw = parser.read_binary_grd(tmin_path, parser.temp_shape)
    
    # Align grids
    rain_aligned, tmax_aligned, tmin_aligned = parser.align_grids(rain_raw, tmax_raw, tmin_raw)
    mask = parser.create_land_mask(rain_aligned)
    
    # Grab Day 180 (June 29, monsoon season) for testing
    day_idx = 180
    raw_rain_day = rain_aligned[day_idx]
    
    print_stats("Raw IMD Rainfall Grid (Day 180)", raw_rain_day)
    
    # Find a rainy land pixel for verification
    land_rain = raw_rain_day[mask == 1]
    rainy_indices = np.where((mask == 1) & (raw_rain_day > 10.0))
    if len(rainy_indices[0]) > 0:
        r, c = rainy_indices[0][0], rainy_indices[1][0]
        print(f"Found rainy land pixel at (r={r}, c={c}): before preprocessing = {raw_rain_day[r, c]:.2f} mm/day")
    else:
        print("No land pixels with >10mm rain found on Day 180.")
        r, c = 60, 60 # fallback
        
    # ----------------------------------------------------
    # CHECK 2: PREPROCESSING (ROUND-TRIP TEST)
    # ----------------------------------------------------
    print("\n--- CHECK 2: PREPROCESSING ---")
    preprocessor = ClimatePreprocessor.load(preprocessor_path)
    
    # Fit transform all years or load preprocessor transforms
    tensor = preprocessor.transform(rain_aligned, tmax_aligned, tmin_aligned)
    preprocessed_rain_day = tensor[day_idx, 0] # channel 0 is rain
    
    print_stats("Preprocessed Normalized Rainfall (Day 180)", preprocessed_rain_day)
    
    # Inverse transform
    reconstructed_rain_day = preprocessor.inverse_transform_rain(preprocessed_rain_day, mask)
    print_stats("Reconstructed Rainfall Map (Day 180)", reconstructed_rain_day)
    
    # Calculate round-trip RMSE on valid land mask
    raw_land = raw_rain_day[mask == 1]
    recon_land = reconstructed_rain_day[mask == 1]
    rmse = np.sqrt(np.mean((raw_land - recon_land)**2))
    print(f"Round-trip Reconstruction RMSE (Raw vs. Reconstructed on Land): {rmse:.6f} mm/day")
    
    # ----------------------------------------------------
    # CHECK 3: DATASET STRUCTURE & CHANNEL ORDERING
    # ----------------------------------------------------
    print("\n--- CHECK 3: DATASET ---")
    dataset = ClimateSequenceDataset(
        data_tensor=tensor,
        raw_rain_tensor=rain_aligned,
        extreme_threshold_grid=preprocessor.extreme_threshold,
        seq_length=7,
        min_rain_threshold=5.0,
        crop_region=PILOT_CROP
    )
    
    # Grab sample at index 173 (which targets Day 180 because target is idx + seq_length)
    x, target_rain, target_temp, y_extreme = dataset[173]
    
    # Verify input channel ordering and statistics
    print_stats("Dataset Input tensor sequence (last day in history, channel 0: rain)", x[-1, 0].numpy())
    print_stats("Dataset Input tensor sequence (last day in history, channel 1: Tmax)", x[-1, 1].numpy())
    print_stats("Dataset Input tensor sequence (last day in history, channel 2: Tmin)", x[-1, 2].numpy())
    
    print_stats("Dataset Target Rainfall (channel 0: rain)", target_rain[0].numpy())
    print_stats("Dataset Target Temperature (channel 1: Tmax/Tmin)", target_temp.numpy())
    
    # ----------------------------------------------------
    # CHECK 4: MODEL OUTPUT PREDICTION
    # ----------------------------------------------------
    print("\n--- CHECK 4: MODEL OUTPUT ---")
    model = ClimateDigitalTwinV1(in_channels=3, hidden_dim=16)
    model.load_state_dict(torch.load(model_path))
    model.eval()
    
    # Unpack sequence and run model forward pass
    x_input = x.unsqueeze(0) # add batch dim
    with torch.no_grad():
        pred_rain, pred_temp, pred_extreme_logits = model(x_input)
        
    pred_rain_norm = pred_rain[0, 0].numpy()
    print_stats("Raw Model Output (Normalized Rainfall)", pred_rain_norm)
    
    # Check if predictions collapsed to constant
    val_variance = np.var(pred_rain_norm)
    print(f"Model Output Spatial Variance: {val_variance:.8f}")
    if val_variance < 1e-6:
        print("WARNING: Model predictions have collapsed to a constant value!")
    else:
        print("Success: Model predictions contain spatial variation.")
        
    # ----------------------------------------------------
    # CHECK 5: INVERSE TRANSFORMATION OF PREDICTION
    # ----------------------------------------------------
    print("\n--- CHECK 5: INVERSE TRANSFORMATION ---")
    crop_mask = mask[PILOT_CROP[0]:PILOT_CROP[1], PILOT_CROP[2]:PILOT_CROP[3]]
    
    # Verify inverse transform on model output
    inverse_rain_pred = preprocessor.inverse_transform_rain(pred_rain_norm, crop_mask)
    print_stats("Inverse-Transformed Predicted Rainfall Map (Pilot Crop)", inverse_rain_pred)
    
    # ----------------------------------------------------
    # CHECK 6: VISUALIZATION METRICS
    # ----------------------------------------------------
    print("\n--- CHECK 6: VISUALIZATION OUTPUT ---")
    # Verify there are non-zero values on the land mask area
    land_pred_rain = inverse_rain_pred[crop_mask == 1]
    non_zeros = np.sum(land_pred_rain > 0.0)
    print(f"Total Valid Land Pixels:               {land_pred_rain.size}")
    print(f"Non-Zero Predicted Rain Pixels on Land: {non_zeros} ({non_zeros/land_pred_rain.size*100.0:.2f}%)")
    print(f"Mean Predicted Rain on Land:           {np.mean(land_pred_rain):.4f} mm/day")
    print(f"Max Predicted Rain on Land:            {np.max(land_pred_rain):.4f} mm/day")
    
    print("\n" + "=" * 60)
    print("DEBUGGING COMPLETE")
    print("=" * 60)

if __name__ == '__main__':
    main()
