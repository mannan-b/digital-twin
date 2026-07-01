import numpy as np
import pickle
from sklearn.preprocessing import StandardScaler

class ClimatePreprocessor:
    def __init__(self, min_rain_threshold=5.0):
        # Using StandardScaler on Log1p values to resolve zero-inflation threshold mapping issues
        self.rain_transformer = StandardScaler()
        self.tmax_scaler = StandardScaler()
        self.tmin_scaler = StandardScaler()
        self.land_mask = None
        self.extreme_threshold = None
        self.min_rain_threshold = min_rain_threshold

    def fit_transform(self, rain_data, tmax_data, tmin_data, mask):
        self.land_mask = mask
        days = rain_data.shape[0]
        
        # Flatten valid spatial data across time for fitting
        valid_rain = rain_data[:, mask == 1].reshape(-1, 1)
        valid_tmax = tmax_data[:, mask == 1].reshape(-1, 1)
        valid_tmin = tmin_data[:, mask == 1].reshape(-1, 1)

        # 1. Log1p + Standard Scaling for Rainfall to handle zero-inflation continuously
        transformed_rain = self.rain_transformer.fit_transform(np.log1p(valid_rain))
        
        # 2. Extract 95th Percentile per grid cell for Extreme Event Classification
        # We calculate this on the raw rain data over the time axis
        self.extreme_threshold = np.percentile(rain_data, 95, axis=0)
        
        # 3. Standard Scaling for Temperatures
        transformed_tmax = self.tmax_scaler.fit_transform(valid_tmax)
        transformed_tmin = self.tmin_scaler.fit_transform(valid_tmin)
        
        # Reconstruct spatial grids
        out_rain = np.zeros_like(rain_data)
        out_tmax = np.zeros_like(tmax_data)
        out_tmin = np.zeros_like(tmin_data)
        
        # Reshape to (days, land_pixels) before assigning to index
        out_rain[:, mask == 1] = transformed_rain.reshape(days, -1)
        out_tmax[:, mask == 1] = transformed_tmax.reshape(days, -1)
        out_tmin[:, mask == 1] = transformed_tmin.reshape(days, -1)
        
        # Stack into (Time, Channels, Lat, Lon)
        spatio_temporal_tensor = np.stack([out_rain, out_tmax, out_tmin], axis=1)
        
        return spatio_temporal_tensor

    def transform(self, rain_data, tmax_data, tmin_data):
        """Transforms raw input data using already fitted transformers."""
        mask = self.land_mask
        days = rain_data.shape[0]
        
        # Flatten valid spatial data
        valid_rain = rain_data[:, mask == 1].reshape(-1, 1)
        valid_tmax = tmax_data[:, mask == 1].reshape(-1, 1)
        valid_tmin = tmin_data[:, mask == 1].reshape(-1, 1)
        
        # Transform
        transformed_rain = self.rain_transformer.transform(np.log1p(valid_rain))
        transformed_tmax = self.tmax_scaler.transform(valid_tmax)
        transformed_tmin = self.tmin_scaler.transform(valid_tmin)
        
        # Reconstruct
        out_rain = np.zeros_like(rain_data)
        out_tmax = np.zeros_like(tmax_data)
        out_tmin = np.zeros_like(tmin_data)
        
        out_rain[:, mask == 1] = transformed_rain.reshape(days, -1)
        out_tmax[:, mask == 1] = transformed_tmax.reshape(days, -1)
        out_tmin[:, mask == 1] = transformed_tmin.reshape(days, -1)
        
        spatio_temporal_tensor = np.stack([out_rain, out_tmax, out_tmin], axis=1)
        return spatio_temporal_tensor

    def inverse_transform_rain(self, predicted_rain_normalized, mask):
        """Converts network output back to mm/day for evaluation and twin state"""
        flat_pred = predicted_rain_normalized[mask == 1].reshape(-1, 1)
        raw_log_rain = self.rain_transformer.inverse_transform(flat_pred)
        raw_rain = np.expm1(raw_log_rain)
        
        out = np.zeros_like(predicted_rain_normalized)
        out[mask == 1] = np.maximum(raw_rain.flatten(), 0) # Physical constraint: no negative rain
        return out

    def save(self, filepath):
        """Saves the preprocessor object as a pickle file."""
        with open(filepath, 'wb') as f:
            pickle.dump(self, f)

    @staticmethod
    def load(filepath):
        """Loads a preprocessor object from a pickle file."""
        with open(filepath, 'rb') as f:
            return pickle.load(f)