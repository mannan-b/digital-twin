import numpy as np
import torch
import copy
from inference import predict_with_uncertainty

def run_warming_scenario(model, preprocessor, raw_sequence, delta_temp=2.0, device='cpu', num_samples=15, crop_region=None):
    """
    Simulates a warming scenario (e.g. +2.0°C temperature increase) by adding delta_temp to tmax and tmin raw observations.
    
    raw_sequence: (7, 3, 129, 135) - Raw daily observations on full grid
    Returns: (baseline_results, scenario_results, diff_results)
    """
    # 1. Baseline normalization
    rain_raw = raw_sequence[:, 0]
    tmax_raw = raw_sequence[:, 1]
    tmin_raw = raw_sequence[:, 2]
    
    # Transform baseline on the full grid
    baseline_tensor = preprocessor.transform(rain_raw, tmax_raw, tmin_raw)
    
    # Crop the normalized tensor to the pilot region if specified
    if crop_region is not None:
        r_start, r_end, c_start, c_end = crop_region
        baseline_tensor = baseline_tensor[:, :, r_start:r_end, c_start:c_end]
        
    baseline_input = torch.FloatTensor(baseline_tensor).unsqueeze(0) # (1, 7, 3, H_crop, W_crop)
    
    # 2. Scenario modification: add delta_temp to raw temperatures
    tmax_scenario = tmax_raw + delta_temp
    tmin_scenario = tmin_raw + delta_temp
    
    # Transform scenario on the full grid
    scenario_tensor = preprocessor.transform(rain_raw, tmax_scenario, tmin_scenario)
    
    # Crop the normalized tensor to the pilot region if specified
    if crop_region is not None:
        r_start, r_end, c_start, c_end = crop_region
        scenario_tensor = scenario_tensor[:, :, r_start:r_end, c_start:c_end]
        
    scenario_input = torch.FloatTensor(scenario_tensor).unsqueeze(0) # (1, 7, 3, H_crop, W_crop)
    
    # 3. Run predictions
    print(f"Running baseline prediction (warming scenario)...")
    baseline_results = predict_with_uncertainty(
        model=model,
        x=baseline_input,
        preprocessor=preprocessor,
        device=device,
        num_samples=num_samples,
        crop_region=crop_region
    )
    
    print(f"Running warming scenario (+{delta_temp}C) prediction...")
    scenario_results = predict_with_uncertainty(
        model=model,
        x=scenario_input,
        preprocessor=preprocessor,
        device=device,
        num_samples=num_samples,
        crop_region=crop_region
    )
    
    # 4. Compute differences (Scenario - Baseline)
    diff_results = {
        'rainfall_diff': scenario_results['rainfall_mm'] - baseline_results['rainfall_mm'],
        'extreme_probability_diff': scenario_results['extreme_probability'] - baseline_results['extreme_probability'],
        'tmax_diff': scenario_results['tmax_celsius'] - baseline_results['tmax_celsius'],
        'tmin_diff': scenario_results['tmin_celsius'] - baseline_results['tmin_celsius']
    }
    
    return baseline_results, scenario_results, diff_results

def run_rainfall_scenario(model, preprocessor, raw_sequence, scale_factor=0.8, device='cpu', num_samples=15, crop_region=None):
    """
    Simulates a rainfall change scenario (e.g. -20% rainfall) by multiplying raw rainfall by scale_factor.
    
    raw_sequence: (7, 3, 129, 135) - Raw daily observations on full grid
    Returns: (baseline_results, scenario_results, diff_results)
    """
    # 1. Baseline normalization
    rain_raw = raw_sequence[:, 0]
    tmax_raw = raw_sequence[:, 1]
    tmin_raw = raw_sequence[:, 2]
    
    # Transform baseline on the full grid
    baseline_tensor = preprocessor.transform(rain_raw, tmax_raw, tmin_raw)
    
    # Crop the normalized tensor to the pilot region if specified
    if crop_region is not None:
        r_start, r_end, c_start, c_end = crop_region
        baseline_tensor = baseline_tensor[:, :, r_start:r_end, c_start:c_end]
        
    baseline_input = torch.FloatTensor(baseline_tensor).unsqueeze(0)
    
    # 2. Scenario modification: scale raw rainfall
    rain_scenario = rain_raw * scale_factor
    
    # Transform scenario on the full grid
    scenario_tensor = preprocessor.transform(rain_scenario, tmax_raw, tmin_raw)
    
    # Crop the normalized tensor to the pilot region if specified
    if crop_region is not None:
        r_start, r_end, c_start, c_end = crop_region
        scenario_tensor = scenario_tensor[:, :, r_start:r_end, c_start:c_end]
        
    scenario_input = torch.FloatTensor(scenario_tensor).unsqueeze(0)
    
    # 3. Run predictions
    print(f"Running baseline prediction (rainfall scenario)...")
    baseline_results = predict_with_uncertainty(
        model=model,
        x=baseline_input,
        preprocessor=preprocessor,
        device=device,
        num_samples=num_samples,
        crop_region=crop_region
    )
    
    print(f"Running rainfall scenario ({int((scale_factor - 1)*100)}%) prediction...")
    scenario_results = predict_with_uncertainty(
        model=model,
        x=scenario_input,
        preprocessor=preprocessor,
        device=device,
        num_samples=num_samples,
        crop_region=crop_region
    )
    
    # 4. Compute differences
    diff_results = {
        'rainfall_diff': scenario_results['rainfall_mm'] - baseline_results['rainfall_mm'],
        'extreme_probability_diff': scenario_results['extreme_probability'] - baseline_results['extreme_probability'],
        'tmax_diff': scenario_results['tmax_celsius'] - baseline_results['tmax_celsius'],
        'tmin_diff': scenario_results['tmin_celsius'] - baseline_results['tmin_celsius']
    }
    
    return baseline_results, scenario_results, diff_results
