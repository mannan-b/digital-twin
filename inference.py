import torch
import numpy as np

def enable_dropout(model):
    """Forces dropout layers to remain active during inference for MC Dropout."""
    for m in model.modules():
        if m.__class__.__name__.startswith('Dropout'):
            m.train()

def predict_with_uncertainty(model, x, preprocessor, device, num_samples=20, crop_region=None):
    """
    x: (1, 7, 3, h_crop, w_crop) - Last 7 days of climate data
    Returns physically scaled predictions and uncertainty maps with restored spatial masks.
    """
    model.to(device)
    model.eval()
    enable_dropout(model) # Activate MC Dropout
    
    mc_rain_preds = []
    mc_tmax_preds = []
    mc_tmin_preds = []
    mc_extreme_probs = []
    
    with torch.no_grad():
        x = x.to(device)
        
        # Run forward pass N times to build distribution
        for _ in range(num_samples):
            pred_rain, pred_temp, pred_extreme_logits = model(x)
            
            mc_rain_preds.append(pred_rain.cpu().numpy())
            mc_tmax_preds.append(pred_temp[:, 0:1].cpu().numpy())
            mc_tmin_preds.append(pred_temp[:, 1:2].cpu().numpy())
            mc_extreme_probs.append(torch.sigmoid(pred_extreme_logits).cpu().numpy())
            
    # Stack samples: Shape becomes (Samples, Batch, Channels, H, W)
    mc_rain_preds = np.stack(mc_rain_preds)
    mc_tmax_preds = np.stack(mc_tmax_preds)
    mc_tmin_preds = np.stack(mc_tmin_preds)
    mc_extreme_probs = np.stack(mc_extreme_probs)
    
    # Calculate Mean (The actual prediction)
    mean_rain_norm = np.mean(mc_rain_preds, axis=0)
    mean_tmax_norm = np.mean(mc_tmax_preds, axis=0)
    mean_tmin_norm = np.mean(mc_tmin_preds, axis=0)
    mean_extreme_prob = np.mean(mc_extreme_probs, axis=0)
    
    # Calculate Variance (The uncertainty/confidence map)
    var_rain = np.var(mc_rain_preds, axis=0)
    
    # --- GET SPATIAL MASK & CROP IF APPLICABLE ---
    if crop_region is not None:
        r_start, r_end, c_start, c_end = crop_region
        mask = preprocessor.land_mask[r_start:r_end, c_start:c_end]
    else:
        mask = preprocessor.land_mask
        
    valid_mask = mask == 1
    
    # Initialize output grids as NaN (preserves the ocean/non-land spatial mask)
    rain_mm = np.full(mask.shape, np.nan)
    rain_uncertainty = np.full(mask.shape, np.nan)
    tmax_celsius = np.full(mask.shape, np.nan)
    tmin_celsius = np.full(mask.shape, np.nan)
    extreme_probability = np.full(mask.shape, np.nan)
    
    # --- INVERSE TRANSFORMATIONS ---
    if np.any(valid_mask):
        # 1. Inverse Gaussian Transform for Rainfall (Outputs mm/day)
        # Using the preprocessor fitted transform
        raw_rain = preprocessor.inverse_transform_rain(mean_rain_norm[0, 0], mask)
        rain_mm[valid_mask] = raw_rain[valid_mask]
        
        # 2. Uncertainty Variance
        rain_uncertainty[valid_mask] = var_rain[0, 0][valid_mask]
        
        # 3. Inverse Standard Scaling for Temperature (Outputs Celsius)
        flat_tmax = mean_tmax_norm[0, 0][valid_mask].reshape(-1, 1)
        flat_tmin = mean_tmin_norm[0, 0][valid_mask].reshape(-1, 1)
        
        tmax_celsius[valid_mask] = preprocessor.tmax_scaler.inverse_transform(flat_tmax).flatten()
        tmin_celsius[valid_mask] = preprocessor.tmin_scaler.inverse_transform(flat_tmin).flatten()
        
        # 4. Extreme Event Probability
        extreme_probability[valid_mask] = mean_extreme_prob[0, 0][valid_mask]
    
    # Compile final results payload
    results = {
        'rainfall_mm': rain_mm,                          # Array: expected mm/day
        'rainfall_uncertainty': rain_uncertainty,        # Array: variance
        'tmax_celsius': tmax_celsius,                    # Array: Max Temp
        'tmin_celsius': tmin_celsius,                    # Array: Min Temp
        'extreme_probability': extreme_probability       # Array: 0.0 to 1.0 probability
    }
    
    return results