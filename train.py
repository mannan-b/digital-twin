import os
import sys
import argparse
import copy
import yaml
import logging
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score

from data.loaders.imd_parser import IMDDataParser
from data.preprocessing.transformers import ClimatePreprocessor
from data.loaders.twin_dataset import ClimateSequenceDataset
from models.extreme_head import ClimateDigitalTwinV1
from evaluation.metrics import MultiTaskClimateLoss

# Create logger
logger = logging.getLogger("climate_twin")

class EarlyStopping:
    def __init__(self, patience=7, delta=0.0):
        self.patience = patience
        self.delta = delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False

    def __call__(self, val_loss):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0

def run_synthetic_overfit_test(device='cpu'):
    """
    TEST 1: Verify gradient flow and network backpropagation on synthetic data.
    """
    logger.info("\n==========================================")
    logger.info("RUNNING TEST 1: Synthetic Overfit Test...")
    logger.info("==========================================")
    
    b, seq, c, h, w = 2, 7, 3, 32, 32
    
    x = torch.randn(b, seq, c, h, w).to(device)
    target_rain = torch.randn(b, 1, h, w).to(device)
    target_temp = torch.randn(b, 2, h, w).to(device)
    target_extreme = torch.randint(0, 2, (b, 1, h, w)).float().to(device)
    
    model = ClimateDigitalTwinV1(in_channels=3, hidden_dim=16).to(device)
    criterion = MultiTaskClimateLoss(pos_weight=15.0).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=1e-2)
    
    initial_loss = None
    final_loss = None
    initial_weights = copy.deepcopy(model.rain_head[2].weight.data)
    
    for step in range(50):
        model.train()
        optimizer.zero_grad()
        pred_rain, pred_temp, pred_extreme_logits = model(x)
        loss, l_rain, l_temp, l_ext = criterion(
            pred_rain, pred_temp, pred_extreme_logits,
            target_rain, target_temp, target_extreme
        )
        loss.backward()
        optimizer.step()
        
        if step == 0:
            initial_loss = loss.item()
        if step == 49:
            final_loss = loss.item()
            
    updated_weights = model.rain_head[2].weight.data
    weight_diff = torch.sum(torch.abs(initial_weights - updated_weights)).item()
    
    logger.info(f"Initial synthetic loss: {initial_loss:.4f} | Final loss: {final_loss:.4f}")
    logger.info(f"Weight difference after 50 steps: {weight_diff:.6f}")
    assert weight_diff > 1e-4, "Gradients are not flowing! Weights did not change."
    assert final_loss < initial_loss, f"Loss did not decrease!"
    logger.info("TEST 1 PASSED: Model successfully overfitted synthetic sample. Gradients flow correctly.")
    return True

def run_real_overfit_test(rain_path, tmax_path, tmin_path, device='cpu'):
    """
    TEST 2: Verify learning capability by overfitting on 30 real samples in a spatial pilot region.
    """
    logger.info("\n==========================================")
    logger.info("RUNNING TEST 2: Small Real-Data Overfit Test...")
    logger.info("==========================================")
    
    parser = IMDDataParser()
    rain_data = parser.read_binary_grd(rain_path, parser.rain_shape)
    tmax_data = parser.read_binary_grd(tmax_path, parser.temp_shape)
    tmin_data = parser.read_binary_grd(tmin_path, parser.temp_shape)
    
    rain_aligned, tmax_aligned, tmin_aligned = parser.align_grids(rain_data, tmax_data, tmin_data)
    mask = parser.create_land_mask(rain_aligned)
    
    preprocessor = ClimatePreprocessor(min_rain_threshold=5.0)
    tensor = preprocessor.fit_transform(rain_aligned, tmax_aligned, tmin_aligned, mask)
    
    pilot_crop = (50, 82, 50, 82)
    dataset = ClimateSequenceDataset(
        data_tensor=tensor[:30],
        raw_rain_tensor=rain_aligned[:30],
        extreme_threshold_grid=preprocessor.extreme_threshold,
        seq_length=7,
        min_rain_threshold=5.0,
        crop_region=pilot_crop
    )
    
    loader = DataLoader(dataset, batch_size=2, shuffle=False)
    model = ClimateDigitalTwinV1(in_channels=3, hidden_dim=16).to(device)
    criterion = MultiTaskClimateLoss(pos_weight=15.0).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3)
    
    initial_loss = None
    final_loss = None
    
    for epoch in range(80):
        model.train()
        epoch_loss = 0.0
        for x, y_rain, y_temp, y_extreme in loader:
            x, y_rain, y_temp, y_extreme = x.to(device), y_rain.to(device), y_temp.to(device), y_extreme.to(device)
            optimizer.zero_grad()
            pred_rain, pred_temp, pred_extreme_logits = model(x)
            loss, _, _, _ = criterion(
                pred_rain, pred_temp, pred_extreme_logits,
                y_rain, y_temp, y_extreme
            )
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            
        epoch_loss /= len(loader)
        if epoch == 0:
            initial_loss = epoch_loss
        if epoch == 79:
            final_loss = epoch_loss
            
    logger.info(f"Initial real-overfit loss: {initial_loss:.4f} | Final loss: {final_loss:.4f}")
    logger.info(f"Loss reduction factor: {initial_loss / (final_loss + 1e-8):.2f}x")
    assert final_loss < initial_loss * 0.5, "Model failed to memorize real pilot region!"
    logger.info("TEST 2 PASSED: Model memorized real-data pilot region successfully.")
    return True

def load_consolidated_dataset(parser, config):
    """
    Consolidates data across all configured years (in-memory fallback mode).
    Performs grid orientation and dimension validation during audit.
    """
    rain_files = config['files']['rainfall']
    tmax_files = config['files']['tmax']
    tmin_files = config['files']['tmin']
    
    train_years = config['data']['train_years']
    val_years = config['data']['val_years']
    all_years = sorted(list(set(train_years + val_years)))
    
    logger.info("\n==========================================")
    logger.info("IMD DATASET INVENTORY AUDIT:")
    logger.info("==========================================")
    
    audited_data = {}
    
    for year in all_years:
        if year not in rain_files or year not in tmax_files or year not in tmin_files:
            raise ValueError(f"Year {year} is missing in file paths config!")
            
        r_path = rain_files[year]
        tx_path = tmax_files[year]
        tn_path = tmin_files[year]
        
        # Verify files exist
        for path in [r_path, tx_path, tn_path]:
            if not os.path.exists(path):
                raise FileNotFoundError(f"File not found: {path}")
                
        # Parse datasets
        rain_grid = parser.read_binary_grd(r_path, parser.rain_shape)
        tmax_grid = parser.read_binary_grd(tx_path, parser.temp_shape)
        tmin_grid = parser.read_binary_grd(tn_path, parser.temp_shape)
        
        r_days = rain_grid.shape[0]
        tx_days = tmax_grid.shape[0]
        tn_days = tmin_grid.shape[0]
        
        if not (r_days == tx_days == tn_days):
            raise ValueError(f"Temporal day mismatch in year {year}: Rain={r_days}, Tmax={tx_days}, Tmin={tn_days}")
            
        logger.info(f"Rainfall  | Year {year} | {os.path.basename(r_path)} | Days: {r_days} | Grid Shape: {rain_grid.shape[1:]}")
        logger.info(f"Tmax      | Year {year} | {os.path.basename(tx_path)} | Days: {tx_days} | Grid Shape: {tmax_grid.shape[1:]}")
        logger.info(f"Tmin      | Year {year} | {os.path.basename(tn_path)} | Days: {tn_days} | Grid Shape: {tmin_grid.shape[1:]}")
        logger.info("-" * 65)
        
        audited_data[year] = {
            'rain': rain_grid,
            'tmax': tmax_grid,
            'tmin': tmin_grid,
            'days': r_days
        }
        
    logger.info("Dataset audit complete. Verifying dimensions and consolidating along time axis...")
    
    is_single_year = len(all_years) == 1
    
    if is_single_year:
        logger.info("Single-Year Mode: Splitting chronologically (80% Train, 20% Val).")
        year = all_years[0]
        rain_all = audited_data[year]['rain']
        tmax_all = audited_data[year]['tmax']
        tmin_all = audited_data[year]['tmin']
        
        rain_aligned, tmax_aligned, tmin_aligned = parser.align_grids(rain_all, tmax_all, tmin_all)
        mask = parser.create_land_mask(rain_aligned)
        
        split_idx = int(rain_aligned.shape[0] * 0.8)
        
        train_rain = rain_aligned[:split_idx]
        train_tmax = tmax_aligned[:split_idx]
        train_tmin = tmin_aligned[:split_idx]
        
        val_rain = rain_aligned[split_idx:]
        val_tmax = tmax_aligned[split_idx:]
        val_tmin = tmin_aligned[split_idx:]
    else:
        logger.info(f"Multi-Year Mode: Train years: {train_years} | Val years: {val_years}")
        train_rain_list = [audited_data[y]['rain'] for y in train_years]
        train_tmax_list = [audited_data[y]['tmax'] for y in train_years]
        train_tmin_list = [audited_data[y]['tmin'] for y in train_years]
        
        val_rain_list = [audited_data[y]['rain'] for y in val_years]
        val_tmax_list = [audited_data[y]['tmax'] for y in val_years]
        val_tmin_list = [audited_data[y]['tmin'] for y in val_years]
        
        train_rain_all = np.concatenate(train_rain_list, axis=0)
        train_tmax_all = np.concatenate(train_tmax_list, axis=0)
        train_tmin_all = np.concatenate(train_tmin_list, axis=0)
        
        val_rain_all = np.concatenate(val_rain_list, axis=0)
        val_tmax_all = np.concatenate(val_tmax_list, axis=0)
        val_tmin_all = np.concatenate(val_tmin_list, axis=0)
        
        train_rain, train_tmax, train_tmin = parser.align_grids(train_rain_all, train_tmax_all, train_tmin_all)
        val_rain, val_tmax, val_tmin = parser.align_grids(val_rain_all, val_tmax_all, val_tmin_all)
        
        mask = parser.create_land_mask(train_rain)
        
    return train_rain, train_tmax, train_tmin, val_rain, val_tmax, val_tmin, mask

def fit_preprocessor_memory_efficiently(config, parser, mask):
    """
    Fits the preprocessor memory-efficiently by loading files incrementally
    rather than storing the fully aligned temporal grid in memory.
    """
    logger.info("Fitting preprocessor dynamically (memory-efficient)...")
    train_years = config['data']['train_years']
    
    rain_list = []
    tmax_list = []
    tmin_list = []
    raw_rain_list = []
    
    for year in train_years:
        r_path = config['files']['rainfall'][year]
        tx_path = config['files']['tmax'][year]
        tn_path = config['files']['tmin'][year]
        
        # Read raw
        rain_grid = parser.read_binary_grd(r_path)
        tmax_grid = parser.read_binary_grd(tx_path)
        tmin_grid = parser.read_binary_grd(tn_path)
        
        # Align
        rain_aligned, tmax_aligned, tmin_aligned = parser.align_grids(rain_grid, tmax_grid, tmin_grid)
        
        # Extract land pixels
        valid_rain = rain_aligned[:, mask == 1].reshape(-1, 1)
        valid_tmax = tmax_aligned[:, mask == 1].reshape(-1, 1)
        valid_tmin = tmin_aligned[:, mask == 1].reshape(-1, 1)
        
        rain_list.append(np.log1p(valid_rain))
        tmax_list.append(valid_tmax)
        tmin_list.append(valid_tmin)
        
        # Raw rainfall grid to compute spatial percentiles
        raw_rain_list.append(rain_aligned)
        
    # Fit standard scalers
    all_rain = np.concatenate(rain_list, axis=0)
    all_tmax = np.concatenate(tmax_list, axis=0)
    all_tmin = np.concatenate(tmin_list, axis=0)
    
    preprocessor = ClimatePreprocessor(min_rain_threshold=config['data']['min_rain_threshold'])
    preprocessor.land_mask = mask
    
    preprocessor.rain_transformer.fit(all_rain)
    preprocessor.tmax_scaler.fit(all_tmax)
    preprocessor.tmin_scaler.fit(all_tmin)
    
    # Extreme percentile grid (95th percentile computed temporally per cell)
    all_raw_rain = np.concatenate(raw_rain_list, axis=0)
    preprocessor.extreme_threshold = np.percentile(all_raw_rain, 95, axis=0)
    
    logger.info("Preprocessor fit completed.")
    return preprocessor

def report_distribution_stats(rain, tmax, tmin, mask, label_name):
    """
    Computes and prints mean, std, min, max stats of input variables on the land mask region.
    """
    valid_rain = rain[:, mask == 1]
    valid_tmax = tmax[:, mask == 1]
    valid_tmin = tmin[:, mask == 1]
    
    logger.info(f"\n=== Distribution Statistics: {label_name} ===")
    logger.info(f"Rainfall (mm) | Mean: {np.mean(valid_rain):.4f} | Std: {np.std(valid_rain):.4f} | Min: {np.min(valid_rain):.4f} | Max: {np.max(valid_rain):.4f}")
    logger.info(f"Tmax (°C)     | Mean: {np.nanmean(valid_tmax):.4f} | Std: {np.nanstd(valid_tmax):.4f} | Min: {np.nanmin(valid_tmax):.4f} | Max: {np.nanmax(valid_tmax):.4f}")
    logger.info(f"Tmin (°C)     | Mean: {np.nanmean(valid_tmin):.4f} | Std: {np.nanstd(valid_tmin):.4f} | Min: {np.nanmin(valid_tmin):.4f} | Max: {np.nanmax(valid_tmin):.4f}")

def compute_evaluation_metrics(preds_logits, targets, mask):
    """
    Computes extreme event classification metrics (Precision, Recall, F1, ROC-AUC)
    and calibrates classification threshold over [0.1, 0.2, 0.3, 0.5] to maximize F1.
    """
    b = preds_logits.shape[0]
    mask_expanded = np.tile(mask == 1, (b, 1, 1, 1))
    
    flat_logits = preds_logits[mask_expanded]
    flat_targets = targets[mask_expanded]
    
    flat_probs = 1.0 / (1.0 + np.exp(-flat_logits)) # Sigmoid activation
    flat_targets_bin = (flat_targets > 0.5).astype(float)
    
    thresholds = [0.1, 0.2, 0.3, 0.5]
    best_f1 = -1.0
    best_thresh = 0.5
    best_prec = 0.0
    best_rec = 0.0
    
    for th in thresholds:
        flat_preds = (flat_probs >= th).astype(float)
        if np.sum(flat_targets_bin) == 0:
            prec, rec, f1 = 0.0, 0.0, 0.0
        else:
            prec = precision_score(flat_targets_bin, flat_preds, zero_division=0)
            rec = recall_score(flat_targets_bin, flat_preds, zero_division=0)
            f1 = f1_score(flat_targets_bin, flat_preds, zero_division=0)
            
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = th
            best_prec = prec
            best_rec = rec
            
    try:
        roc_auc = roc_auc_score(flat_targets_bin, flat_probs)
    except ValueError:
        roc_auc = 0.5
        
    diagnostics = {
        'mean_prob': np.mean(flat_probs),
        'min_prob': np.min(flat_probs),
        'max_prob': np.max(flat_probs),
        'pct_above_threshold': np.mean(flat_probs >= best_thresh) * 100.0,
        'pct_actual_extreme': np.mean(flat_targets_bin >= 0.5) * 100.0,
        'best_threshold': best_thresh
    }
    
    return best_prec, best_rec, best_f1, roc_auc, diagnostics

def compute_detailed_val_metrics(pred_rain_all, target_rain_all, pred_temp_all, target_temp_all, mask, preprocessor):
    b = pred_rain_all.shape[0]
    raw_pred_r_list = []
    raw_targ_r_list = []
    
    for i in range(b):
        p_r = preprocessor.inverse_transform_rain(pred_rain_all[i, 0], mask)
        t_r = preprocessor.inverse_transform_rain(target_rain_all[i, 0], mask)
        raw_pred_r_list.append(p_r[mask == 1])
        raw_targ_r_list.append(t_r[mask == 1])
        
    flat_pred_r = np.concatenate(raw_pred_r_list)
    flat_targ_r = np.concatenate(raw_targ_r_list)
    
    rain_rmse = np.sqrt(np.mean((flat_pred_r - flat_targ_r)**2))
    rain_mae = np.mean(np.abs(flat_pred_r - flat_targ_r))
    
    from scipy.stats import pearsonr
    if len(flat_pred_r) > 1 and np.std(flat_pred_r) > 1e-6 and np.std(flat_targ_r) > 1e-6:
        rain_corr, _ = pearsonr(flat_pred_r, flat_targ_r)
    else:
        rain_corr = 0.0
        
    pred_t_norm = pred_temp_all[np.tile(mask == 1, (b, 2, 1, 1))].reshape(-1, 2)
    targ_t_norm = target_temp_all[np.tile(mask == 1, (b, 2, 1, 1))].reshape(-1, 2)
    
    flat_pred_tmax = pred_t_norm[:, 0:1]
    flat_targ_tmax = targ_t_norm[:, 0:1]
    
    raw_pred_tmax = preprocessor.tmax_scaler.inverse_transform(flat_pred_tmax).flatten()
    raw_targ_tmax = preprocessor.tmax_scaler.inverse_transform(flat_targ_tmax).flatten()
    
    tmax_rmse = np.sqrt(np.mean((raw_pred_tmax - raw_targ_tmax)**2))
    tmax_mae = np.mean(np.abs(raw_pred_tmax - raw_targ_tmax))
    
    return {
        'rain_rmse': rain_rmse,
        'rain_mae': rain_mae,
        'rain_corr': rain_corr,
        'tmax_rmse': tmax_rmse,
        'tmax_mae': tmax_mae
    }

def create_weighted_sampler(dataset, config, mask):
    from torch.utils.data import WeightedRandomSampler
    logger.info("Calculating weights for extreme-aware sampler...")
    weights = []
    seq_len = config['data']['sequence_length']
    min_thresh = config['data']['min_rain_threshold']
    crop_reg = config['data']['crop_region']
    
    if crop_reg is not None:
        r_start, r_end, c_start, c_end = crop_reg
        crop_mask = mask[r_start:r_end, c_start:c_end]
    else:
        crop_mask = mask
        
    for idx in range(len(dataset)):
        target_idx = idx + seq_len
        
        if not dataset.lazy:
            target_raw_rain = dataset.raw_rain[target_idx]
        else:
            # Lazy mapping: index correct binary file
            global_day = target_idx
            target_raw_rain = None
            for y_idx in range(len(dataset.cum_days) - 1):
                if dataset.cum_days[y_idx] <= global_day < dataset.cum_days[y_idx + 1]:
                    local_day = global_day - dataset.cum_days[y_idx]
                    target_raw_rain = torch.FloatTensor(dataset.rain_memmaps[y_idx][local_day])
                    break
                    
        ext_thresh = dataset.extreme_threshold
        
        # Crop checks
        if crop_reg is not None:
            if dataset.lazy:
                r_start, r_end, c_start, c_end = crop_reg
                target_raw_rain_cropped = target_raw_rain[r_start:r_end, c_start:c_end]
                ext_thresh_cropped = ext_thresh[r_start:r_end, c_start:c_end]
            else:
                target_raw_rain_cropped = target_raw_rain
                ext_thresh_cropped = ext_thresh
        else:
            target_raw_rain_cropped = target_raw_rain
            ext_thresh_cropped = ext_thresh
            
        is_ext = (target_raw_rain_cropped > ext_thresh_cropped) & (target_raw_rain_cropped >= min_thresh)
        has_extreme = np.any(is_ext.numpy()[crop_mask == 1])
        
        if has_extreme:
            weights.append(15.0) # 15x higher probability for extreme events (oversampling)
        else:
            weights.append(1.0)
            
    sampler = WeightedRandomSampler(
        weights=weights,
        num_samples=len(weights),
        replacement=True
    )
    return sampler

def evaluate_baselines(train_rain, train_tmax, train_tmin, val_rain, val_tmax, val_tmin, mask, seq_length=7, extreme_threshold_grid=None, min_rain_threshold=5.0, crop_region=None):
    """
    Evaluates Persistence and Seasonal Mean baseline models.
    """
    if crop_region is not None:
        r_start, r_end, c_start, c_end = crop_region
        train_rain = train_rain[:, r_start:r_end, c_start:c_end]
        train_tmax = train_tmax[:, r_start:r_end, c_start:c_end]
        train_tmin = train_tmin[:, r_start:r_end, c_start:c_end]
        
        val_rain = val_rain[:, r_start:r_end, c_start:c_end]
        val_tmax = val_tmax[:, r_start:r_end, c_start:c_end]
        val_tmin = val_tmin[:, r_start:r_end, c_start:c_end]
        
        mask = mask[r_start:r_end, c_start:c_end]
        if extreme_threshold_grid is not None:
            extreme_threshold_grid = extreme_threshold_grid[r_start:r_end, c_start:c_end]
            
    valid_mask = mask == 1
    num_samples = val_rain.shape[0] - seq_length
    
    targets_rain = val_rain[seq_length:]
    targets_tmax = val_tmax[seq_length:]
    targets_tmin = val_tmin[seq_length:]
    
    # 1. Persistence Model
    persist_rain = val_rain[seq_length-1:-1]
    persist_tmax = val_tmax[seq_length-1:-1]
    persist_tmin = val_tmin[seq_length-1:-1]
    
    # 2. Seasonal Mean Model
    days_in_train = train_rain.shape[0]
    if days_in_train >= 365:
        num_years = days_in_train // 365
        seasonal_rain_profile = np.zeros((365, train_rain.shape[1], train_rain.shape[2]))
        seasonal_tmax_profile = np.zeros((365, train_tmax.shape[1], train_tmax.shape[2]))
        seasonal_tmin_profile = np.zeros((365, train_tmin.shape[1], train_tmin.shape[2]))
        for d in range(365):
            indices = [d + 365 * y for y in range(num_years) if d + 365 * y < days_in_train]
            seasonal_rain_profile[d] = np.nanmean(train_rain[indices], axis=0)
            seasonal_tmax_profile[d] = np.nanmean(train_tmax[indices], axis=0)
            seasonal_tmin_profile[d] = np.nanmean(train_tmin[indices], axis=0)
    else:
        seasonal_rain_profile = np.nanmean(train_rain, axis=0, keepdims=True).repeat(365, axis=0)
        seasonal_tmax_profile = np.nanmean(train_tmax, axis=0, keepdims=True).repeat(365, axis=0)
        seasonal_tmin_profile = np.nanmean(train_tmin, axis=0, keepdims=True).repeat(365, axis=0)
        
    seasonal_rain = np.zeros_like(targets_rain)
    seasonal_tmax = np.zeros_like(targets_tmax)
    seasonal_tmin = np.zeros_like(targets_tmin)
    
    for idx in range(num_samples):
        val_day_idx = (idx + seq_length) % 365
        seasonal_rain[idx] = seasonal_rain_profile[val_day_idx]
        seasonal_tmax[idx] = seasonal_tmax_profile[val_day_idx]
        seasonal_tmin[idx] = seasonal_tmin_profile[val_day_idx]
        
    def calc_baseline_metrics(pred_r, pred_tx, pred_tn, label):
        flat_pred_r = np.nan_to_num(pred_r[:, valid_mask], nan=0.0)
        flat_targ_r = np.nan_to_num(targets_rain[:, valid_mask], nan=0.0)
        
        rmse_r = np.sqrt(np.mean((flat_pred_r - flat_targ_r)**2))
        mae_r = np.mean(np.abs(flat_pred_r - flat_targ_r))
        
        flat_pred_tx = pred_tx[:, valid_mask]
        flat_targ_tx = targets_tmax[:, valid_mask]
        rmse_tx = np.sqrt(np.nanmean((flat_pred_tx - flat_targ_tx)**2))
        
        flat_targ_ext = (flat_targ_r > extreme_threshold_grid[valid_mask]) & (flat_targ_r >= min_rain_threshold)
        flat_pred_ext = (flat_pred_r > extreme_threshold_grid[valid_mask]) & (flat_pred_r >= min_rain_threshold)
        
        prec = precision_score(flat_targ_ext.flatten(), flat_pred_ext.flatten(), zero_division=0)
        rec = recall_score(flat_targ_ext.flatten(), flat_pred_ext.flatten(), zero_division=0)
        f1_val = f1_score(flat_targ_ext.flatten(), flat_pred_ext.flatten(), zero_division=0)
        
        logger.info(f"\n--- {label} Baseline ---")
        logger.info(f"Rainfall RMSE: {rmse_r:.4f} | Rainfall MAE: {mae_r:.4f}")
        logger.info(f"Tmax RMSE:     {rmse_tx:.4f}")
        logger.info(f"Extreme classification | Precision: {prec:.4f} | Recall: {rec:.4f} | F1: {f1_val:.4f}")
        
    calc_baseline_metrics(persist_rain, persist_tmax, persist_tmin, "Persistence")
    calc_baseline_metrics(seasonal_rain, seasonal_tmax, seasonal_tmin, "Seasonal Mean")

def train_twin(model, train_loader, val_loader, criterion, mask, preprocessor, config, epochs=50, device='cpu', lr=1e-3, patience=10, grad_clip=1.0, start_epoch=0, best_loss=float('inf'), use_amp=False):
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)
    early_stopping = EarlyStopping(patience=patience)
    early_stopping.best_loss = best_loss if best_loss != float('inf') else None
    
    os.makedirs('checkpoints', exist_ok=True)
    best_model_wts = copy.deepcopy(model.state_dict())
    
    # Initialize AMP GradScaler
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    
    log_interval = config['training'].get('logging', {}).get('log_interval', 10)
    
    for epoch in range(start_epoch, epochs):
        # --- TRAINING ---
        model.train()
        t_total, t_rain, t_temp, t_ext = 0.0, 0.0, 0.0, 0.0
        
        batch_idx = 0
        for x, y_rain, y_temp, y_extreme in train_loader:
            x, y_rain, y_temp, y_extreme = x.to(device), y_rain.to(device), y_temp.to(device), y_extreme.to(device)
            
            optimizer.zero_grad()
            
            # Forward pass with AMP autocast if enabled
            with torch.cuda.amp.autocast(enabled=use_amp):
                pred_rain, pred_temp, pred_extreme_logits = model(x)
                loss, l_rain, l_temp, l_ext = criterion(
                    pred_rain, pred_temp, pred_extreme_logits, 
                    y_rain, y_temp, y_extreme
                )
            
            # Backward pass with scaled loss
            scaler.scale(loss).backward()
            
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
                
            scaler.step(optimizer)
            scaler.update()
            
            t_total += loss.item()
            t_rain += l_rain.item()
            t_temp += l_temp.item()
            t_ext += l_ext.item()
            
            if batch_idx % log_interval == 0:
                logger.info(f"  [Epoch {epoch+1}/{epochs}, Batch {batch_idx}/{len(train_loader)}] Loss: {loss.item():.4f} (Rain: {l_rain.item():.4f}, Temp: {l_temp.item():.4f}, Ext: {l_ext.item():.4f})")
            batch_idx += 1

        # --- VALIDATION ---
        model.eval()
        v_total, v_rain, v_temp, v_ext = 0.0, 0.0, 0.0, 0.0
        all_val_logits = []
        all_val_extremes = []
        all_val_pred_rain = []
        all_val_targ_rain = []
        all_val_pred_temp = []
        all_val_targ_temp = []
        
        with torch.no_grad():
            for x, y_rain, y_temp, y_extreme in val_loader:
                x, y_rain, y_temp, y_extreme = x.to(device), y_rain.to(device), y_temp.to(device), y_extreme.to(device)
                
                with torch.cuda.amp.autocast(enabled=use_amp):
                    pred_rain, pred_temp, pred_extreme_logits = model(x)
                    loss, l_rain, l_temp, l_ext = criterion(
                        pred_rain, pred_temp, pred_extreme_logits, 
                        y_rain, y_temp, y_extreme
                    )
                
                v_total += loss.item()
                v_rain += l_rain.item()
                v_temp += l_temp.item()
                v_ext += l_ext.item()
                
                all_val_logits.append(pred_extreme_logits.cpu().numpy())
                all_val_extremes.append(y_extreme.cpu().numpy())
                all_val_pred_rain.append(pred_rain.cpu().numpy())
                all_val_targ_rain.append(y_rain.cpu().numpy())
                all_val_pred_temp.append(pred_temp.cpu().numpy())
                all_val_targ_temp.append(y_temp.cpu().numpy())
                
        # Epoch averages
        t_total /= len(train_loader)
        t_rain /= len(train_loader)
        t_temp /= len(train_loader)
        t_ext /= len(train_loader)
        
        v_total /= len(val_loader)
        v_rain /= len(val_loader)
        v_temp /= len(val_loader)
        v_ext /= len(val_loader)
        
        # Diagnostics & Metrics
        val_logits_concat = np.concatenate(all_val_logits, axis=0)
        val_extremes_concat = np.concatenate(all_val_extremes, axis=0)
        prec, rec, f1_val, auc, diag = compute_evaluation_metrics(
            val_logits_concat, val_extremes_concat, mask
        )
        
        val_pred_rain_concat = np.concatenate(all_val_pred_rain, axis=0)
        val_targ_rain_concat = np.concatenate(all_val_targ_rain, axis=0)
        val_pred_temp_concat = np.concatenate(all_val_pred_temp, axis=0)
        val_targ_temp_concat = np.concatenate(all_val_targ_temp, axis=0)
        
        reg_metrics = compute_detailed_val_metrics(
            val_pred_rain_concat, val_targ_rain_concat,
            val_pred_temp_concat, val_targ_temp_concat,
            mask, preprocessor
        )
        
        logger.info(f"Epoch {epoch+1:02d}/{epochs}")
        logger.info(f"  Train Loss: {t_total:.4f} (Rain: {t_rain:.4f}, Temp: {t_temp:.4f}, Ext: {t_ext:.4f})")
        logger.info(f"  Val Loss:   {v_total:.4f} (Rain: {v_rain:.4f}, Temp: {v_temp:.4f}, Ext: {v_ext:.4f})")
        logger.info(f"  Rain Metrics - RMSE: {reg_metrics['rain_rmse']:.4f} | MAE: {reg_metrics['rain_mae']:.4f} | Corr: {reg_metrics['rain_corr']:.4f}")
        logger.info(f"  Temp Metrics - Tmax RMSE: {reg_metrics['tmax_rmse']:.4f} | Tmax MAE: {reg_metrics['tmax_mae']:.4f}")
        logger.info(f"  Extreme head - Precision: {prec:.4f} | Recall: {rec:.4f} | F1: {f1_val:.4f} | AUC: {auc:.4f} | Thresh: {diag['best_threshold']:.1f}")
        logger.info(f"  Diagnostics  - Avg Prob: {diag['mean_prob']:.4f} | Pct Pred Ext: {diag['pct_above_threshold']:.2f}% | Pct Act Ext: {diag['pct_actual_extreme']:.2f}%")
        
        scheduler.step(v_total)
        early_stopping(v_total)
        
        # Save checkpoints
        if early_stopping.counter == 0:
            logger.info("  Validation loss improved. Saving checkpoint weights...")
            best_model_wts = copy.deepcopy(model.state_dict())
            torch.save(model.state_dict(), 'checkpoints/best_climate_twin.pth')
            
            # Save trainer state for resuming
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_loss': early_stopping.best_loss,
                'config': config
            }
            torch.save(checkpoint, 'checkpoints/trainer_checkpoint.pth')
            
        if early_stopping.early_stop:
            logger.info("Early stopping triggered.")
            break
            
    model.load_state_dict(best_model_wts)
    return model, early_stopping.best_loss

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="AI Climate Digital Twin Stable Training Pipeline")
    parser.add_argument('--config', type=str, default='config.yaml', help="Path to config.yaml file")
    parser.add_argument('--run-tests-only', action='store_true', help="Only run pre-training verification tests and exit")
    parser.add_argument('--skip-tests', action='store_true', help="Skip verification tests before training")
    parser.add_argument('--lr', type=float, help="Override learning rate")
    parser.add_argument('--w_extreme', type=float, help="Override extreme loss weight")
    parser.add_argument('--epochs', type=int, help="Override number of training epochs")
    parser.add_argument('--run-experiments', action='store_true', help="Automatically run grid-search learning experiments")
    
    args = parser.parse_args()
    
    # Load config file
    if os.path.exists(args.config):
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)
    else:
        print(f"Config file {args.config} not found! Exiting.")
        exit(1)
        
    # Configure logging
    log_dir = config['training'].get('logging', {}).get('log_dir', 'logs')
    os.makedirs(log_dir, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(message)s',
        handlers=[
            logging.FileHandler(os.path.join(log_dir, 'training.log')),
            logging.StreamHandler(sys.stdout)
        ]
    )
    
    device = 'cpu'
    logger.info(f"Running on device: {device}")
    
    # 1. Run Verification Tests
    if not args.skip_tests:
        # Resolve test paths (from 2025 config files)
        rain_p = config['files']['rainfall'][2025]
        tmax_p = config['files']['tmax'][2025]
        tmin_p = config['files']['tmin'][2025]
        
        test1_passed = run_synthetic_overfit_test(device)
        test2_passed = run_real_overfit_test(rain_p, tmax_p, tmin_p, device)
        
        if args.run_tests_only:
            logger.info("\nVerification tests completed successfully. Exiting since --run-tests-only was set.")
            exit(0)
            
    # Parse dynamic dimensions using IMDDataParser
    parser_imd = IMDDataParser()
    
    # Determine land mask from the first training year dynamically
    first_train_year = config['data']['train_years'][0]
    first_rain_path = config['files']['rainfall'][first_train_year]
    first_tmax_path = config['files']['tmax'][first_train_year]
    first_tmin_path = config['files']['tmin'][first_train_year]
    
    logger.info(f"Inferring grid size dynamically from IMD files of year {first_train_year}...")
    rain_grid = parser_imd.read_binary_grd(first_rain_path)
    tmax_grid = parser_imd.read_binary_grd(first_tmax_path)
    tmin_grid = parser_imd.read_binary_grd(first_tmin_path)
    
    rain_aligned, _, _ = parser_imd.align_grids(rain_grid, tmax_grid, tmin_grid)
    mask = parser_imd.create_land_mask(rain_aligned)
    
    # 2. Consolidate and Load Datasets
    lazy_loading = config['data'].get('lazy_loading', False)
    
    if lazy_loading:
        logger.info("Initializing preprocessor memory-efficiently...")
        # Check if preprocessor has already been saved to skip recalculations
        if os.path.exists('checkpoints/preprocessor.pkl'):
            logger.info("Loading pre-trained preprocessor checkpoint...")
            preprocessor = ClimatePreprocessor.load('checkpoints/preprocessor.pkl')
        else:
            preprocessor = fit_preprocessor_memory_efficiently(config, parser_imd, mask)
            os.makedirs('checkpoints', exist_ok=True)
            preprocessor.save('checkpoints/preprocessor.pkl')
            
        crop_reg = config['data']['crop_region']
        train_dataset = ClimateSequenceDataset(
            seq_length=config['data']['sequence_length'],
            min_rain_threshold=config['data']['min_rain_threshold'],
            crop_region=crop_reg,
            lazy=True,
            rain_filepaths=[config['files']['rainfall'][y] for y in config['data']['train_years']],
            tmax_filepaths=[config['files']['tmax'][y] for y in config['data']['train_years']],
            tmin_filepaths=[config['files']['tmin'][y] for y in config['data']['train_years']],
            preprocessor=preprocessor,
            parser=parser_imd,
            mask=mask
        )
        
        val_dataset = ClimateSequenceDataset(
            seq_length=config['data']['sequence_length'],
            min_rain_threshold=config['data']['min_rain_threshold'],
            crop_region=crop_reg,
            lazy=True,
            rain_filepaths=[config['files']['rainfall'][y] for y in config['data']['val_years']],
            tmax_filepaths=[config['files']['tmax'][y] for y in config['data']['val_years']],
            tmin_filepaths=[config['files']['tmin'][y] for y in config['data']['val_years']],
            preprocessor=preprocessor,
            parser=parser_imd,
            mask=mask
        )
        
        # Verify sizes
        logger.info(f"Lazy Dataset Initialized | Train samples: {len(train_dataset)} | Val samples: {len(val_dataset)}")
        
    else:
        # Legacy In-Memory Loading
        train_rain, train_tmax, train_tmin, val_rain, val_tmax, val_tmin, mask = load_consolidated_dataset(
            parser_imd, config
        )
        report_distribution_stats(train_rain, train_tmax, train_tmin, mask, "Training Set")
        report_distribution_stats(val_rain, val_tmax, val_tmin, mask, "Validation Set")
        
        preprocessor = ClimatePreprocessor(min_rain_threshold=config['data']['min_rain_threshold'])
        train_tensor = preprocessor.fit_transform(train_rain, train_tmax, train_tmin, mask)
        val_tensor = preprocessor.transform(val_rain, val_tmax, val_tmin)
        
        os.makedirs('checkpoints', exist_ok=True)
        preprocessor.save('checkpoints/preprocessor.pkl')
        
        crop_reg = config['data']['crop_region']
        train_dataset = ClimateSequenceDataset(
            data_tensor=train_tensor,
            raw_rain_tensor=train_rain,
            extreme_threshold_grid=preprocessor.extreme_threshold,
            seq_length=config['data']['sequence_length'],
            min_rain_threshold=config['data']['min_rain_threshold'],
            crop_region=crop_reg
        )
        
        val_dataset = ClimateSequenceDataset(
            data_tensor=val_tensor,
            raw_rain_tensor=val_rain,
            extreme_threshold_grid=preprocessor.extreme_threshold,
            seq_length=config['data']['sequence_length'],
            min_rain_threshold=config['data']['min_rain_threshold'],
            crop_region=crop_reg
        )
        
        # Evaluate Baselines (In-memory mode only)
        evaluate_baselines(
            train_rain=train_rain,
            train_tmax=train_tmax,
            train_tmin=train_tmin,
            val_rain=val_rain,
            val_tmax=val_tmax,
            val_tmin=val_tmin,
            mask=mask,
            seq_length=config['data']['sequence_length'],
            extreme_threshold_grid=preprocessor.extreme_threshold,
            min_rain_threshold=config['data']['min_rain_threshold'],
            crop_region=config['data']['crop_region']
        )
        
    # Create Dataloaders
    num_workers = config['training'].get('num_workers', 0)
    train_sampler = create_weighted_sampler(train_dataset, config, mask)
    train_loader = DataLoader(
        train_dataset, 
        batch_size=config['training']['batch_size'], 
        sampler=train_sampler, 
        shuffle=False, 
        num_workers=num_workers,
        pin_memory=(device == 'cuda')
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=config['training']['batch_size'], 
        shuffle=False, 
        num_workers=num_workers,
        pin_memory=(device == 'cuda')
    )
    
    # 4. Check if we should run the controlled experiments loop
    if args.run_experiments:
        logger.info("\n==========================================")
        logger.info("RUNNING STABILITY EXPERIMENTS...")
        logger.info("==========================================")
        
        lrs = [0.005, 0.001, 0.0005]
        w_extremes = [0.0, 0.25, 0.5, 1.0]
        results_grid = []
        
        for lr_test in lrs:
            for w_ext_test in w_extremes:
                logger.info(f"\n>>> Experiment: LR={lr_test} | w_extreme={w_ext_test}")
                
                model = ClimateDigitalTwinV1(in_channels=3, hidden_dim=config['model']['hidden_dim']).to(device)
                criterion = MultiTaskClimateLoss(
                    w_rain=config['training']['loss_weights']['w_rain'],
                    w_temp=config['training']['loss_weights']['w_temp'],
                    w_extreme=w_ext_test,
                    pos_weight=config['training']['loss_weights']['pos_weight']
                ).to(device)
                
                crop_reg = config['data']['crop_region']
                if crop_reg is not None:
                    r_start, r_end, c_start, c_end = crop_reg
                    crop_mask = mask[r_start:r_end, c_start:c_end]
                else:
                    crop_mask = mask
                    
                _, best_val_loss = train_twin(
                    model=model,
                    train_loader=train_loader,
                    val_loader=val_loader,
                    criterion=criterion,
                    mask=crop_mask,
                    preprocessor=preprocessor,
                    config=config,
                    epochs=4,
                    device=device,
                    lr=lr_test,
                    patience=3,
                    grad_clip=config['training']['grad_clip']
                )
                
                results_grid.append({
                    'LR': lr_test,
                    'w_extreme': w_ext_test,
                    'best_val_loss': best_val_loss
                })
                
        logger.info("\n==========================================")
        logger.info("EXPERIMENT RESULTS COMPARISON SUMMARY:")
        logger.info("==========================================")
        logger.info(f"| Learning Rate | w_extreme | Best Val Loss |")
        logger.info(f"|---------------|-----------|---------------|")
        for res in results_grid:
            logger.info(f"| {res['LR']:<13} | {res['w_extreme']:<9} | {res['best_val_loss']:<13.4f} |")
        logger.info("==========================================")
        exit(0)
        
    # Main training execution
    logger.info("\n==========================================")
    logger.info("STARTING MAIN MODEL TRAINING...")
    logger.info("==========================================")
    
    epochs = args.epochs if args.epochs is not None else config['training']['epochs']
    lr = args.lr if args.lr is not None else config['training']['learning_rate']
    w_ext = args.w_extreme if args.w_extreme is not None else config['training']['loss_weights']['w_extreme']
    
    model = ClimateDigitalTwinV1(in_channels=3, hidden_dim=config['model']['hidden_dim']).to(device)
    criterion = MultiTaskClimateLoss(
        w_rain=config['training']['loss_weights']['w_rain'],
        w_temp=config['training']['loss_weights']['w_temp'],
        w_extreme=w_ext,
        pos_weight=config['training']['loss_weights']['pos_weight']
    ).to(device)
    
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    
    # Checkpoint Resume Setup
    start_epoch = 0
    best_loss = float('inf')
    resume_path = config['training'].get('resume_checkpoint')
    
    if resume_path:
        if isinstance(resume_path, bool) and resume_path:
            resume_path = 'checkpoints/trainer_checkpoint.pth'
            
        if os.path.exists(resume_path):
            logger.info(f"Loading checkpoint from: {resume_path}")
            checkpoint = torch.load(resume_path, map_location=device)
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
                optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                start_epoch = checkpoint['epoch'] + 1
                best_loss = checkpoint.get('best_loss', float('inf'))
                logger.info(f"Resumed training from epoch {start_epoch} (Best Loss: {best_loss:.4f})")
            else:
                model.load_state_dict(checkpoint)
                logger.info("Loaded state dictionary weights only. Starting from epoch 0.")
        else:
            logger.warning(f"Resume checkpoint path '{resume_path}' does not exist. Starting training from scratch.")
            
    crop_reg = config['data']['crop_region']
    if crop_reg is not None:
        r_start, r_end, c_start, c_end = crop_reg
        crop_mask = mask[r_start:r_end, c_start:c_end]
    else:
        crop_mask = mask
        
    logger.info(f"Training parameters: epochs={epochs}, lr={lr}, w_extreme={w_ext}, crop={crop_reg}")
    
    use_amp = config['training'].get('mixed_precision', False)
    
    trained_model, best_loss = train_twin(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        mask=crop_mask,
        preprocessor=preprocessor,
        config=config,
        epochs=epochs,
        device=device,
        lr=lr,
        patience=config['training']['patience'] if 'patience' in config['training'] else 5,
        grad_clip=config['training']['grad_clip'],
        start_epoch=start_epoch,
        best_loss=best_loss,
        use_amp=use_amp
    )
    
    logger.info("\nTraining completed successfully! Model checkpoint saved.")