import numpy as np
import torch
import scipy.ndimage
from scipy.ndimage import distance_transform_edt

class IMDDataParser:
    def __init__(self, rain_shape=(129, 135), temp_shape=(31, 31), rain_missing=-999.0, temp_missing=99.9):
        """
        Standard IMD grid shapes for India. 
        Rainfall 0.25 degree ~ (129, 135). Temp 1.0 degree ~ (31, 31).
        """
        self.rain_shape = rain_shape
        self.temp_shape = temp_shape
        self.rain_missing = rain_missing
        self.temp_missing = temp_missing

    def infer_grid_shape_and_days(self, filepath):
        """
        Dynamically infers grid dimensions (H, W) and total days from raw binary file size.
        Supports standard IMD shapes and custom resolutions.
        """
        import os
        file_size = os.path.getsize(filepath)
        total_floats = file_size // 4
        
        # Check standard IMD shapes first
        # Rainfall: 129 * 135 = 17415
        if total_floats % 17415 == 0:
            days = total_floats // 17415
            return (129, 135), days
        # Temperature: 31 * 31 = 961
        elif total_floats % 961 == 0:
            days = total_floats // 961
            return (31, 31), days
            
        # Try to infer shape assuming common annual day lengths (including leap years)
        for days in [365, 366, 360, 364]:
            if total_floats % days == 0:
                elements_per_day = total_floats // days
                side = int(np.sqrt(elements_per_day))
                if side * side == elements_per_day:
                    return (side, side), days
                for i in range(side, 0, -1):
                    if elements_per_day % i == 0:
                        return (i, elements_per_day // i), days
                        
        # Fallback to standard 365 days
        days = 365
        elements_per_day = total_floats // days
        return (1, elements_per_day), days

    def read_binary_grd(self, filepath, shape=None, days_in_year=None, memmap=False):
        """Reads flat binary .grd files into a spatio-temporal numpy or memmap array."""
        try:
            import os
            file_size = os.path.getsize(filepath)
            
            if shape is None or shape == 'infer':
                inferred_shape, days = self.infer_grid_shape_and_days(filepath)
                shape = inferred_shape
            else:
                elements_per_day = shape[0] * shape[1]
                if days_in_year is None:
                    days = int(file_size // (elements_per_day * 4))
                else:
                    days = days_in_year
                    
            expected_size = days * shape[0] * shape[1]
            
            if memmap:
                data = np.memmap(filepath, dtype=np.float32, mode='r', shape=(days, shape[0], shape[1]))
                return data
                
            data = np.fromfile(filepath, dtype=np.float32)
            if data.size != expected_size:
                raise ValueError(f"Size mismatch in {filepath}. Expected {expected_size}, got {data.size}")
                
            data = data.reshape(days, shape[0], shape[1])
            return data
        except Exception as e:
            print(f"Error parsing {filepath}: {e}")
            return None

    def create_land_mask(self, data_array):
        """Creates a boolean mask where 1 is land, 0 is invalid/ocean."""
        # A pixel is land if it is never missing (-999.0 or NaN) across all time steps
        mask = np.all((data_array != self.rain_missing) & (~np.isnan(data_array)), axis=0).astype(np.float32)
        return mask

    def fill_missing_temp(self, temp_grid):
        """Temporarily fills missing temperature values (99.9 or NaN) using nearest neighbor."""
        valid_mask = ~np.isclose(temp_grid, self.temp_missing, atol=1e-2) & ~np.isnan(temp_grid)
        if not np.any(valid_mask):
            return temp_grid
        indices = distance_transform_edt(~valid_mask, return_distances=False, return_indices=True)
        return temp_grid[tuple(indices)]

    def align_grids(self, rain_data, tmax_data, tmin_data):
        """
        Upsamples temperature data to match rainfall resolution dynamically.
        """
        days = rain_data.shape[0]
        
        # Calculate spatial shapes dynamically from input dimensions
        rain_shape = rain_data.shape[1:]
        temp_shape = tmax_data.shape[1:]
        
        zoom_y = rain_shape[0] / temp_shape[0]
        zoom_x = rain_shape[1] / temp_shape[1]
        
        aligned_tmax = np.zeros_like(rain_data)
        aligned_tmin = np.zeros_like(rain_data)
        
        # Create high-resolution land mask from rainfall
        land_mask = self.create_land_mask(rain_data)

        for t in range(days):
            # 1. Temporarily fill missing temperature values to avoid NaN/missing-value smearing
            filled_tmax = self.fill_missing_temp(tmax_data[t])
            filled_tmin = self.fill_missing_temp(tmin_data[t])
            
            # 2. Zoom/interpolate the filled temperature grids
            zoomed_tmax = scipy.ndimage.zoom(filled_tmax, (zoom_y, zoom_x), order=1)
            zoomed_tmin = scipy.ndimage.zoom(filled_tmin, (zoom_y, zoom_x), order=1)
            
            # 3. Restore the spatial mask (invalid/ocean regions should be restored to NaN)
            zoomed_tmax[land_mask == 0] = np.nan
            zoomed_tmin[land_mask == 0] = np.nan
            
            aligned_tmax[t] = zoomed_tmax
            aligned_tmin[t] = zoomed_tmin
            
        return rain_data, aligned_tmax, aligned_tmin