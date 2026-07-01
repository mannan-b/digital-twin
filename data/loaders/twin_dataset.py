import torch
from torch.utils.data import Dataset
import numpy as np

class ClimateSequenceDataset(Dataset):
    def __init__(self, 
                 data_tensor=None, 
                 raw_rain_tensor=None, 
                 extreme_threshold_grid=None, 
                 seq_length=7, 
                 min_rain_threshold=5.0, 
                 crop_region=None,
                 # Lazy loading parameters:
                 lazy=False,
                 rain_filepaths=None,
                 tmax_filepaths=None,
                 tmin_filepaths=None,
                 preprocessor=None,
                 parser=None,
                 mask=None):
        """
        data_tensor: (Time, Channels, Lat, Lon) - Normalized data for input
        raw_rain_tensor: (Time, Lat, Lon) - Raw rain for extreme event labeling
        extreme_threshold_grid: (Lat, Lon) - Spatial 95th percentile threshold grid
        min_rain_threshold: float - Minimum rainfall in mm to qualify as extreme (avoids arid false positives)
        crop_region: tuple of (r_start, r_end, c_start, c_end) - Configurable spatial cropping for CPU pilot regions
        """
        self.lazy = lazy
        self.seq_length = seq_length
        self.min_rain_threshold = min_rain_threshold
        self.crop_region = crop_region
        self.preprocessor = preprocessor
        self.parser = parser
        
        if not self.lazy:
            # Apply spatial cropping/pilot region if specified (In-memory mode)
            if crop_region is not None:
                r_start, r_end, c_start, c_end = crop_region
                data_tensor = data_tensor[:, :, r_start:r_end, c_start:c_end]
                raw_rain_tensor = raw_rain_tensor[:, r_start:r_end, c_start:c_end]
                extreme_threshold_grid = extreme_threshold_grid[r_start:r_end, c_start:c_end]
                
            self.data_tensor = torch.FloatTensor(data_tensor)
            self.raw_rain = torch.FloatTensor(raw_rain_tensor)
            self.extreme_threshold = torch.FloatTensor(extreme_threshold_grid)
            self.num_samples = self.data_tensor.shape[0] - self.seq_length
        else:
            # Lazy mode: memmap files
            self.rain_filepaths = rain_filepaths
            self.tmax_filepaths = tmax_filepaths
            self.tmin_filepaths = tmin_filepaths
            self.mask = mask
            
            self.rain_memmaps = []
            self.tmax_memmaps = []
            self.tmin_memmaps = []
            self.cum_days = [0]
            
            for r_path, tx_path, tn_path in zip(rain_filepaths, tmax_filepaths, tmin_filepaths):
                # Infer shapes and days dynamically
                r_shape, r_days = self.parser.infer_grid_shape_and_days(r_path)
                tx_shape, tx_days = self.parser.infer_grid_shape_and_days(tx_path)
                tn_shape, tn_days = self.parser.infer_grid_shape_and_days(tn_path)
                
                assert r_days == tx_days == tn_days, f"Temporal day mismatch in files: {r_path}"
                
                # Setup memmaps
                self.rain_memmaps.append(self.parser.read_binary_grd(r_path, r_shape, r_days, memmap=True))
                self.tmax_memmaps.append(self.parser.read_binary_grd(tx_path, tx_shape, tx_days, memmap=True))
                self.tmin_memmaps.append(self.parser.read_binary_grd(tn_path, tn_shape, tn_days, memmap=True))
                
                self.cum_days.append(self.cum_days[-1] + r_days)
                
            self.num_samples = self.cum_days[-1] - self.seq_length
            self.extreme_threshold = torch.FloatTensor(self.preprocessor.extreme_threshold)

    def _read_range(self, start_day, end_day):
        """Reads rain, tmax, tmin grids for a range of days [start_day, end_day) across year boundaries."""
        r_shape = self.rain_memmaps[0].shape[1:]
        tx_shape = self.tmax_memmaps[0].shape[1:]
        tn_shape = self.tmin_memmaps[0].shape[1:]
        
        num_days = end_day - start_day
        rain_slice = np.zeros((num_days, *r_shape), dtype=np.float32)
        tmax_slice = np.zeros((num_days, *tx_shape), dtype=np.float32)
        tmin_slice = np.zeros((num_days, *tn_shape), dtype=np.float32)
        
        for d_idx in range(num_days):
            global_day = start_day + d_idx
            for y_idx in range(len(self.cum_days) - 1):
                if self.cum_days[y_idx] <= global_day < self.cum_days[y_idx + 1]:
                    local_day = global_day - self.cum_days[y_idx]
                    rain_slice[d_idx] = self.rain_memmaps[y_idx][local_day]
                    tmax_slice[d_idx] = self.tmax_memmaps[y_idx][local_day]
                    tmin_slice[d_idx] = self.tmin_memmaps[y_idx][local_day]
                    break
        return rain_slice, tmax_slice, tmin_slice

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        if not self.lazy:
            # Input: Day t to t+seq_length (e.g., 7 days)
            # Shape: (Seq_Length, Channels, Lat, Lon)
            x = self.data_tensor[idx : idx + self.seq_length]
            
            # Target: Day t+seq_length (Next day)
            y_reg = self.data_tensor[idx + self.seq_length]
            
            # Separate rainfall and temperature targets
            target_rain = y_reg[0:1, :, :]  # Shape: (1, Lat, Lon)
            target_temp = y_reg[1:3, :, :]  # Shape: (2, Lat, Lon)
            
            # Extreme Event Target: Day t+seq_length
            next_day_raw_rain = self.raw_rain[idx + self.seq_length]
            
            # Combine spatial extreme threshold and minimum rainfall threshold
            is_extreme = (next_day_raw_rain > self.extreme_threshold) & (next_day_raw_rain >= self.min_rain_threshold)
            y_extreme = is_extreme.float().unsqueeze(0)
            
            return x, target_rain, target_temp, y_extreme
            
        # Lazy mode: read, align, transform, crop on-the-fly
        # We need seq_length + 1 days of data
        rain_raw, tmax_raw, tmin_raw = self._read_range(idx, idx + self.seq_length + 1)
        
        # Align grids
        rain_aligned, tmax_aligned, tmin_aligned = self.parser.align_grids(rain_raw, tmax_raw, tmin_raw)
        
        # Transform
        spatio_temporal_tensor = self.preprocessor.transform(rain_aligned, tmax_aligned, tmin_aligned)
        
        # Crop region if applicable
        if self.crop_region is not None:
            r_start, r_end, c_start, c_end = self.crop_region
            spatio_temporal_tensor = spatio_temporal_tensor[:, :, r_start:r_end, c_start:c_end]
            rain_raw = rain_raw[:, r_start:r_end, c_start:c_end]
            extreme_threshold = self.extreme_threshold[r_start:r_end, c_start:c_end]
        else:
            extreme_threshold = self.extreme_threshold
            
        # Convert to tensor
        data_tensor = torch.FloatTensor(spatio_temporal_tensor)
        
        x = data_tensor[:self.seq_length]
        y_reg = data_tensor[self.seq_length]
        
        target_rain = y_reg[0:1, :, :]
        target_temp = y_reg[1:3, :, :]
        
        # Extreme target
        next_day_raw_rain = torch.FloatTensor(rain_raw[self.seq_length])
        is_extreme = (next_day_raw_rain > extreme_threshold) & (next_day_raw_rain >= self.min_rain_threshold)
        y_extreme = is_extreme.float().unsqueeze(0)
        
        return x, target_rain, target_temp, y_extreme