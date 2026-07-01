# Changelog

All notable changes to the Climate Digital Twin codebase to prepare it for large-scale, memory-efficient training on the full India IMD dataset are documented below.

## [1.1.0] - 2026-07-01

### Summary
Transitioned the project from a hardcoded, pilot-region pipeline to a highly scalable, dynamic, and memory-efficient pipeline. The pipeline can now dynamically handle any spatial dimensions (including full-scale India IMD data), support multi-year runs without loading the entire datasets into RAM, and provide advanced training capabilities (AMP, resume checks, workers).

---

### Modified Files

#### 1. [config.yaml](file:///c:/Users/Kunal/OneDrive/Desktop/Digital%20Twin/climate-twin/config.yaml)
* **Change**: Added scalable configuration keys:
  - `data.lazy_loading`: Boolean to toggle memory-mapped lazy data loading.
  - `data.prediction_horizon` & `data.history_length`: Parameterize sequence length and prediction offset.
  - `training.num_workers`: Set DataLoader CPU workers.
  - `training.mixed_precision`: Toggle Automatic Mixed Precision (AMP).
  - `training.resume_checkpoint`: Enable resuming from previously saved epoch trainers.
  - `training.logging`: Log files destination and printing intervals.
* **Scalability Benefit**: Decouples parameters from python code, allowing seamless scaling of training runs across multiple workers and GPUs via configuration edits alone.

#### 2. [data/loaders/imd_parser.py](file:///c:/Users/Kunal/OneDrive/Desktop/Digital%20Twin/climate-twin/data/loaders/imd_parser.py)
* **Change**: 
  - Added `infer_grid_shape_and_days` to automatically detect grid shapes `(H, W)` and days (handling standard shapes, custom shapes, and leap years) from raw binary file sizes on disk.
  - Refactored `align_grids` to dynamically compute spatial zoom factors from input array dimensions rather than using hardcoded default shapes.
  - Added `memmap=True` option in `read_binary_grd` to read datasets using virtual disk memory mapping (`np.memmap`).
* **Scalability Benefit**: Removes all hardcoded spatial assumptions. Supports processing any years (even leap years) and custom resolutions dynamically.

#### 3. [data/loaders/twin_dataset.py](file:///c:/Users/Kunal/OneDrive/Desktop/Digital%20Twin/climate-twin/data/loaders/twin_dataset.py)
* **Change**:
  - Refactored `ClimateSequenceDataset` to support `lazy=True` mode.
  - In lazy mode, rather than storing full years in memory, it opens year-specific binary files using `np.memmap` (read-only) and dynamically maps global days to file indices.
  - Refactored `__getitem__` to load, align, scale, and crop only the requested sequence chunk (`seq_length + 1` days) on-the-fly.
* **Scalability Benefit**: Reduces RAM usage from gigabytes to negligible levels (~0 MB per dataset initialization), preventing out-of-memory (OOM) errors during large multi-year training runs.

#### 4. [twin/state_manager.py](file:///c:/Users/Kunal/OneDrive/Desktop/Digital%20Twin/climate-twin/twin/state_manager.py)
* **Change**: Removed hardcoded `h` and `w` dimensions from state initialization. Spatial dimensions are now automatically extracted from input observations or sequence tensors at runtime.
* **Scalability Benefit**: Ensures the digital twin state manager runs seamlessly on any crop size, full grid size, or resolution.

#### 5. [train.py](file:///c:/Users/Kunal/OneDrive/Desktop/Digital%20Twin/climate-twin/train.py)
* **Change**:
  - Integrated `lazy_loading` toggle.
  - Added `fit_preprocessor_memory_efficiently` to compute scaling parameters and extreme percentiles across training years without keeping pre-transformed stacks of grids in memory.
  - Updated `create_weighted_sampler` to scan target rainfall values directly from memmap files for oversampling extreme events.
  - Added full checkpoint resuming support (saves/loads trainer state under `checkpoints/trainer_checkpoint.pth` including optimizer states and epoch count).
  - Added Automatic Mixed Precision (AMP) training support using `torch.cuda.amp.autocast`.
  - Added Python's `logging` system to output run summaries to both a file (`logs/training.log`) and stdout, with customized printing intervals.
* **Scalability Benefit**: Maximizes GPU utility via AMP, facilitates long-running training jobs that can resume if interrupted, and manages system resources efficiently.

#### 6. [app.py](file:///c:/Users/Kunal/OneDrive/Desktop/Digital%20Twin/climate-twin/app.py) & [visualization/app.py](file:///c:/Users/Kunal/OneDrive/Desktop/Digital%20Twin/climate-twin/visualization/app.py)
* **Change**: Updated calls to `ClimateTwinState` to omit hardcoded size dimensions (`h=32, w=32`), allowing them to be dynamically determined.
* **Scalability Benefit**: Maintains full backward compatibility with the Streamlit dashboards and ensures they adjust automatically if different crop configurations are loaded.
