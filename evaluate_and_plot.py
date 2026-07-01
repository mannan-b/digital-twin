import os
import sys
import datetime
import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score

# Add workspace path
sys.path.append(os.getcwd())

from data.loaders.imd_parser import IMDDataParser
from data.preprocessing.transformers import ClimatePreprocessor
from models.extreme_head import ClimateDigitalTwinV1

def get_date_str(day):
    base_date = datetime.date(2025, 1, 1)
    selected_date = base_date + datetime.timedelta(days=int(day) - 1)
    return selected_date.strftime("%d %b %Y")

def main():
    print("=" * 60)
    print("RUNNING POST-TRAINING EVALUATION & VISUALIZATION PLOTTER")
    print("=" * 60)
    
    # Paths
    preprocessor_path = 'checkpoints/preprocessor.pkl'
    model_path = 'checkpoints/best_climate_twin.pth'
    rain_path = 'data/Rainfall_ind2025_rfp25.grd'
    tmax_path = 'data/Maxtemp_MaxT_2025.GRD'
    tmin_path = 'data/Mintemp_MinT_2025.GRD'
    
    artifacts_scratch = r"C:\Users\Mannan Bajaj\.gemini\antigravity-ide\brain\a142a458-3b06-4460-992d-94f7c8fa6438"
    os.makedirs(artifacts_scratch, exist_ok=True)
    
    # Load dataset
    parser = IMDDataParser()
    rain = parser.read_binary_grd(rain_path, parser.rain_shape)
    tmax = parser.read_binary_grd(tmax_path, parser.temp_shape)
    tmin = parser.read_binary_grd(tmin_path, parser.temp_shape)
    rain_aligned, tmax_aligned, tmin_aligned = parser.align_grids(rain, tmax, tmin)
    mask = parser.create_land_mask(rain_aligned)
    
    preprocessor = ClimatePreprocessor.load(preprocessor_path)
    tensor = preprocessor.transform(rain_aligned, tmax_aligned, tmin_aligned)
    
    # Load model
    model = ClimateDigitalTwinV1(in_channels=3, hidden_dim=16)
    model.load_state_dict(torch.load(model_path))
    model.eval()
    
    # Crop config
    PILOT_CROP = (50, 82, 50, 82)
    r_start, r_end, c_start, c_end = PILOT_CROP
    crop_mask = mask[r_start:r_end, c_start:c_end]
    crop_val_rain = rain_aligned[:, r_start:r_end, c_start:c_end]
    crop_ext_threshold = preprocessor.extreme_threshold[r_start:r_end, c_start:c_end]
    
    # First: Run inference across all validation days to calibrate threshold
    all_probs = []
    all_targets = []
    all_pred_rains = []
    all_targ_rains = []
    
    print("Scanning entire validation set to calibrate extreme event threshold...")
    for idx in range(7, 364):
        target_day = idx + 1
        hist_seq = tensor[idx-7:idx, :, r_start:r_end, c_start:c_end]
        hist_tensor = torch.FloatTensor(hist_seq).unsqueeze(0)
        
        h_t, c_t = model.encoder_cell.init_hidden(batch_size=1, image_size=(32, 32))
        with torch.no_grad():
            for t in range(7):
                h_t, c_t = model.encoder_cell(hist_tensor[:, t], (h_t, c_t))
                
            today_obs = tensor[idx, :, r_start:r_end, c_start:c_end]
            h_t, c_t = model.encoder_cell(torch.FloatTensor(today_obs).unsqueeze(0), (h_t, c_t))
            
            shared = model.shared_decoder(h_t)
            pred_rain_norm = model.rain_head(shared)[0, 0].cpu().numpy()
            pred_extreme_logits = model.extreme_head(shared)[0, 0]
            pred_extreme_prob = torch.sigmoid(pred_extreme_logits).cpu().numpy()
            
        all_probs.append(pred_extreme_prob)
        
        # Ground truth extreme pixels
        obs_rain = crop_val_rain[target_day]
        is_ext = (obs_rain > crop_ext_threshold) & (obs_rain >= 5.0)
        all_targets.append(is_ext.astype(float))
        
        pred_rain_mm = preprocessor.inverse_transform_rain(pred_rain_norm, crop_mask)
        all_pred_rains.append(pred_rain_mm[crop_mask == 1])
        all_targ_rains.append(obs_rain[crop_mask == 1])
        
    flat_probs = np.concatenate([p[crop_mask == 1] for p in all_probs])
    flat_targets = np.concatenate([t[crop_mask == 1] for t in all_targets])
    
    # Calibrate
    thresholds = [0.1, 0.2, 0.3, 0.5]
    best_f1 = -1.0
    best_thresh = 0.5
    best_prec = 0.0
    best_rec = 0.0
    
    for th in thresholds:
        flat_preds = (flat_probs >= th).astype(float)
        prec = precision_score(flat_targets, flat_preds, zero_division=0)
        rec = recall_score(flat_targets, flat_preds, zero_division=0)
        f1 = f1_score(flat_targets, flat_preds, zero_division=0)
        print(f"  Threshold {th:.1f} | Precision: {prec:.4f} | Recall: {rec:.4f} | F1: {f1:.4f}")
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = th
            best_prec = prec
            best_rec = rec
            
    auc = roc_auc_score(flat_targets, flat_probs)
    print(f"\nCalibrated Best Validation Threshold: {best_thresh:.1f}")
    print(f"Calibrated Extreme Head Metrics: F1: {best_f1:.4f} | Precision: {best_prec:.4f} | Recall: {best_rec:.4f} | AUC: {auc:.4f}")
    
    flat_pred_r = np.concatenate(all_pred_rains)
    flat_targ_r = np.concatenate(all_targ_rains)
    val_rmse = np.sqrt(np.mean((flat_pred_r - flat_targ_r)**2))
    val_mae = np.mean(np.abs(flat_pred_r - flat_targ_r))
    print(f"Overall Validation Rainfall Regression: MAE = {val_mae:.4f} mm/day | RMSE = {val_rmse:.4f} mm/day")
    
    # Scan validation days (Day 7 to Day 364) to select 3 target days
    valid_days_stats = []
    for idx in range(7, 364):
        tomorrow_target_rain = crop_val_rain[idx + 1]
        land_rain = tomorrow_target_rain[crop_mask == 1]
        
        is_ext = (tomorrow_target_rain > crop_ext_threshold) & (tomorrow_target_rain >= 5.0)
        ext_pixels_count = np.sum(is_ext & (crop_mask == 1))
        
        valid_days_stats.append({
            'idx': idx, 
            'target_day_idx': idx + 1,
            'mean': np.mean(land_rain),
            'max': np.max(land_rain),
            'ext_pixels': int(ext_pixels_count)
        })
        
    # 1. Extreme Rain Day (highest max rain in 2025)
    extreme_day = max(valid_days_stats, key=lambda x: x['max'])
    
    # 2. Heavy Rain Day (mean between 3.0 and 10.0, max > 20.0, excluding extreme)
    heavy_candidates = [x for x in valid_days_stats if 3.0 <= x['mean'] <= 10.0 and x['max'] > 20.0 and x['idx'] != extreme_day['idx']]
    if len(heavy_candidates) > 0:
        heavy_day = heavy_candidates[0]
    else:
        heavy_day = max([x for x in valid_days_stats if x['idx'] != extreme_day['idx']], key=lambda x: x['mean'])
        
    # 3. Normal Day (mean < 1.0, max < 5.0)
    normal_candidates = [x for x in valid_days_stats if x['mean'] < 1.0 and x['max'] < 5.0 and x['idx'] not in [extreme_day['idx'], heavy_day['idx']]]
    if len(normal_candidates) > 0:
        normal_day = normal_candidates[0]
    else:
        normal_day = min(valid_days_stats, key=lambda x: x['mean'])
        
    days_to_evaluate = {
        'Normal Rainfall Day': normal_day,
        'Heavy Rainfall Day': heavy_day,
        'Extreme Rainfall Day': extreme_day
    }
    
    print("\n==========================================")
    print("EVALUATION OF VALIDATION CASES:")
    print("==========================================")
    
    for label, day_info in days_to_evaluate.items():
        idx = day_info['idx']
        target_day = day_info['target_day_idx']
        date_str = get_date_str(target_day)
        
        # Prepare inputs
        hist_seq = tensor[idx-7:idx, :, r_start:r_end, c_start:c_end]
        hist_tensor = torch.FloatTensor(hist_seq).unsqueeze(0)
        
        # Run encoder
        h_t, c_t = model.encoder_cell.init_hidden(batch_size=1, image_size=(32, 32))
        with torch.no_grad():
            for t in range(7):
                h_t, c_t = model.encoder_cell(hist_tensor[:, t], (h_t, c_t))
                
            today_obs = tensor[idx, :, r_start:r_end, c_start:c_end]
            h_t, c_t = model.encoder_cell(torch.FloatTensor(today_obs).unsqueeze(0), (h_t, c_t))
            
            # Predict
            shared = model.shared_decoder(h_t)
            pred_rain_norm = model.rain_head(shared)[0, 0].cpu().numpy()
            pred_extreme_logits = model.extreme_head(shared)[0, 0]
            pred_extreme_prob = torch.sigmoid(pred_extreme_logits).cpu().numpy()
            
        # Inverse transform
        pred_rain_mm = preprocessor.inverse_transform_rain(pred_rain_norm, crop_mask)
        obs_rain_mm = crop_val_rain[target_day]
        
        # Calculate error map
        error_map = obs_rain_mm - pred_rain_mm
        
        # Apply mask to outputs to set ocean to NaN
        pred_rain_mm[crop_mask == 0] = np.nan
        obs_rain_mm[crop_mask == 0] = np.nan
        error_map[crop_mask == 0] = np.nan
        pred_extreme_prob[crop_mask == 0] = np.nan
        
        # Regional statistics on land
        land_obs = obs_rain_mm[crop_mask == 1]
        land_pred = pred_rain_mm[crop_mask == 1]
        land_prob = pred_extreme_prob[crop_mask == 1]
        
        obs_max = np.max(land_obs)
        pred_max = np.max(land_pred)
        obs_ext_count = day_info['ext_pixels']
        pred_ext_count = np.sum((land_prob >= best_thresh))
        pred_avg_prob = np.mean(land_prob)
        
        print(f"\n[{label}]")
        print(f"  Target Date:              {date_str} (Day {target_day})")
        print(f"  Observed Max Rainfall:    {obs_max:.2f} mm/day")
        print(f"  Predicted Max Rainfall:   {pred_max:.2f} mm/day")
        print(f"  Observed Extreme Pixels:  {obs_ext_count}")
        print(f"  Predicted Extreme Pixels: {pred_ext_count} (at threshold {best_thresh:.1f})")
        print(f"  Avg Predicted Prob:       {pred_avg_prob*100.0:.2f}%")
        
        # ----------------------------------------------------
        # GENERATE PLOTS
        # ----------------------------------------------------
        fig, axes = plt.subplots(2, 2, figsize=(10, 8))
        
        # Enforce physically meaningful color ranges (Task 1)
        day_zmax = 300.0 if obs_max > 50.0 else 50.0
        
        # 1. Observed Rainfall Map
        im0 = axes[0, 0].imshow(obs_rain_mm, origin='lower', cmap='Blues', vmin=0, vmax=day_zmax)
        axes[0, 0].set_title(f"Observed Rainfall (Max: {obs_max:.1f} mm)")
        fig.colorbar(im0, ax=axes[0, 0], label="mm/day")
        
        # 2. Predicted Rainfall Map
        im1 = axes[0, 1].imshow(pred_rain_mm, origin='lower', cmap='Blues', vmin=0, vmax=day_zmax)
        axes[0, 1].set_title(f"Predicted Rainfall (Max: {pred_max:.1f} mm)")
        fig.colorbar(im1, ax=axes[0, 1], label="mm/day")
        
        # 3. Error Map
        im2 = axes[1, 0].imshow(error_map, origin='lower', cmap='RdBu_r', vmin=-day_zmax/2, vmax=day_zmax/2)
        axes[1, 0].set_title("Error Map (Observed - Predicted)")
        fig.colorbar(im2, ax=axes[1, 0], label="mm/day")
        
        # 4. Extreme Event Probability Map
        im3 = axes[1, 1].imshow(pred_extreme_prob, origin='lower', cmap='Reds', vmin=0, vmax=1.0)
        axes[1, 1].set_title(f"Predicted Extreme Prob (Avg: {pred_avg_prob*100.0:.1f}%)")
        fig.colorbar(im3, ax=axes[1, 1], label="Probability")
        
        for ax in axes.flat:
            ax.set_xticks([])
            ax.set_yticks([])
            
        plt.tight_layout()
        
        # Save plot to brain folder for user inspection
        filename = label.lower().replace(" ", "_") + ".png"
        filepath = os.path.join(artifacts_scratch, filename)
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  Saved comparison map to: {filepath}")
        
    print("\n" + "=" * 60)
    print("PLOTTING COMPLETE")
    print("=" * 60)

if __name__ == '__main__':
    main()
