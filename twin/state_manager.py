import torch
import torch.nn as nn
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
from inference import enable_dropout

@dataclass
class ClimateState:
    """
    Represents the complete state of the Climate Digital Twin at a specific time step.
    """
    rainfall: np.ndarray             # Rainfall grid (H, W) in mm/day (NaN for ocean/invalid pixels)
    tmax: np.ndarray                 # Maximum temperature grid (H, W) in Celsius (NaN for ocean)
    tmin: np.ndarray                 # Minimum temperature grid (H, W) in Celsius (NaN for ocean)
    extreme_probability: np.ndarray  # Extreme event probability index grid (H, W) [0.0 - 1.0] (NaN for ocean)
    timestamp: str                   # Timestamp (e.g. "08 Jan 2025")
    metadata: Dict[str, Any] = field(default_factory=dict)  # Metadata: crop_region, uncertainty_maps, etc.
    history_buffer: List['ClimateState'] = field(default_factory=list)  # History buffer up to this state
    latent_hidden_state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None  # Recurrent hidden/cell state snapshot

class ClimateTwinEngine:
    """
    Main Digital Twin Engine that maintains an evolving persistent Climate Twin State,
    stores previous states, predictions, and history buffers, and communicates with the model.
    """
    def __init__(self, model: nn.Module, device: str, preprocessor: Any, parser: Any):
        self.model = model.to(device)
        self.device = device
        self.preprocessor = preprocessor
        self.parser = parser
        
        self.current_state: Optional[ClimateState] = None
        self.previous_state: Optional[ClimateState] = None
        self.forecast_state: Optional[ClimateState] = None
        self.history: List[ClimateState] = []
        self.simulation_timeline: List[ClimateState] = []
        
        # ConvLSTM cell recurrent state: Tuple of (hidden_state, cell_state)
        self.hidden_state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        
    def _reconstruct_state(self, h_t: torch.Tensor, normalized_obs: torch.Tensor, timestamp: str, crop_region: Optional[Tuple[int, int, int, int]] = None) -> ClimateState:
        """
        Reconstructs a ClimateState using the actual observations (denormalized) and the latent hidden state's decoded risk map.
        """
        if normalized_obs.dim() == 4:
            normalized_obs = normalized_obs[0]
            
        obs_np = normalized_obs.cpu().numpy()
        
        # Decode h_t to obtain extreme probability
        self.model.eval()
        with torch.no_grad():
            shared_features = self.model.shared_decoder(h_t)
            pred_extreme_logits = self.model.extreme_head(shared_features)
            extreme_prob = torch.sigmoid(pred_extreme_logits).cpu().numpy()[0, 0] # Shape: (H, W)
            
        # Obtain spatial mask
        if crop_region is not None:
            r_start, r_end, c_start, c_end = crop_region
            mask = self.preprocessor.land_mask[r_start:r_end, c_start:c_end]
        else:
            mask = self.preprocessor.land_mask
            
        valid_mask = mask == 1
        
        # Initialize grids with NaNs
        rain_mm = np.full(mask.shape, np.nan)
        tmax_c = np.full(mask.shape, np.nan)
        tmin_c = np.full(mask.shape, np.nan)
        extreme_p = np.full(mask.shape, np.nan)
        
        if np.any(valid_mask):
            # Denormalize actual observations
            raw_rain = self.preprocessor.inverse_transform_rain(obs_np[0], mask)
            rain_mm[valid_mask] = raw_rain[valid_mask]
            
            flat_tmax = obs_np[1][valid_mask].reshape(-1, 1)
            flat_tmin = obs_np[2][valid_mask].reshape(-1, 1)
            tmax_c[valid_mask] = self.preprocessor.tmax_scaler.inverse_transform(flat_tmax).flatten()
            tmin_c[valid_mask] = self.preprocessor.tmin_scaler.inverse_transform(flat_tmin).flatten()
            
            # Populate extreme probability from ConvLSTM decoder
            extreme_p[valid_mask] = extreme_prob[valid_mask]
            
        return ClimateState(
            rainfall=rain_mm,
            tmax=tmax_c,
            tmin=tmin_c,
            extreme_probability=extreme_p,
            timestamp=timestamp,
            metadata={"crop_region": crop_region},
            latent_hidden_state=self.hidden_state
        )

    def initialize(self, historical_sequence: torch.Tensor, timestamp_seq: List[str], crop_region: Optional[Tuple[int, int, int, int]] = None) -> ClimateState:
        """
        Warms up the recurrent states of the twin using a sequence of historical observations,
        populates the history buffer, and establishes the initial current state.
        """
        self.reset()
        b, seq_len, _, H, W = historical_sequence.size()
        
        # Initialize model hidden cells
        h_t, c_t = self.model.encoder_cell.init_hidden(batch_size=b, image_size=(H, W))
        
        for t in range(seq_len):
            obs = historical_sequence[:, t]
            h_t, c_t = self.model.encoder_cell(obs.to(self.device), (h_t, c_t))
            
            # Build and append state to history
            state = self._reconstruct_state(h_t, obs, timestamp_seq[t], crop_region=crop_region)
            state.latent_hidden_state = (h_t.clone(), c_t.clone())
            state.history_buffer = list(self.history)
            self.history.append(state)
            
        self.hidden_state = (h_t, c_t)
        self.current_state = self.history[-1]
        
        if len(self.history) > 1:
            self.previous_state = self.history[-2]
            
        return self.current_state

    def update(self, daily_observation: torch.Tensor, timestamp: str, crop_region: Optional[Tuple[int, int, int, int]] = None) -> ClimateState:
        """
        Updates the Digital Twin state with today's new observation, stepping the latent recurrent ConvLSTM cell,
        shifting current state to previous state, and updating the history.
        """
        if self.hidden_state is None:
            raise ValueError("Twin state must be initialized before calling update().")
            
        h_cur, c_cur = self.hidden_state
        
        # Step latent state
        with torch.no_grad():
            h_next, c_next = self.model.encoder_cell(daily_observation.to(self.device), (h_cur.to(self.device), c_cur.to(self.device)))
            self.hidden_state = (h_next, c_next)
            
        # Reconstruct updated state
        new_state = self._reconstruct_state(h_next, daily_observation, timestamp, crop_region=crop_region)
        new_state.latent_hidden_state = (h_next.clone(), c_next.clone())
        new_state.history_buffer = list(self.history)
        
        # Shift pointers and save in history
        self.previous_state = self.current_state
        self.history.append(new_state)
        self.current_state = new_state
        
        # Clear forecast state since actual observation is updated
        self.forecast_state = None
        self.simulation_timeline = []
        
        return self.current_state

    def simulate(self, days: int, crop_region: Optional[Tuple[int, int, int, int]] = None, num_samples: int = 15) -> List[ClimateState]:
        """
        Runs an autonomous multi-day simulation starting from the current twin state.
        The predicted outputs are recursively fed back as the next inputs.
        """
        if self.hidden_state is None or self.current_state is None:
            raise ValueError("Twin state must be initialized before calling simulate().")
            
        self.simulation_timeline = []
        
        import datetime
        def increment_date_str(date_str: str, offset: int) -> str:
            try:
                dt = datetime.datetime.strptime(date_str, "%d %b %Y")
                new_dt = dt + datetime.timedelta(days=offset)
                return new_dt.strftime("%d %b %Y")
            except Exception:
                return f"{date_str} + {offset}d"
                
        h_t, c_t = self.hidden_state
        current_date_str = self.current_state.timestamp
        
        # Force dropout layers to remain active
        self.model.eval()
        enable_dropout(self.model)
        
        for step in range(1, days + 1):
            mc_rain_preds = []
            mc_tmax_preds = []
            mc_tmin_preds = []
            mc_extreme_probs = []
            
            with torch.no_grad():
                for _ in range(num_samples):
                    shared_features = self.model.shared_decoder(h_t)
                    pred_rain = self.model.rain_head(shared_features).cpu().numpy()
                    pred_temp = self.model.temp_head(shared_features).cpu().numpy()
                    pred_extreme_logits = self.model.extreme_head(shared_features)
                    pred_extreme_prob = torch.sigmoid(pred_extreme_logits).cpu().numpy()
                    
                    mc_rain_preds.append(pred_rain)
                    mc_tmax_preds.append(pred_temp[:, 0:1])
                    mc_tmin_preds.append(pred_temp[:, 1:2])
                    mc_extreme_probs.append(pred_extreme_prob)
                    
            mc_rain_preds = np.stack(mc_rain_preds)
            mc_tmax_preds = np.stack(mc_tmax_preds)
            mc_tmin_preds = np.stack(mc_tmin_preds)
            mc_extreme_probs = np.stack(mc_extreme_probs)
            
            mean_rain_norm = np.mean(mc_rain_preds, axis=0)
            mean_tmax_norm = np.mean(mc_tmax_preds, axis=0)
            mean_tmin_norm = np.mean(mc_tmin_preds, axis=0)
            mean_extreme_prob = np.mean(mc_extreme_probs, axis=0)
            var_rain = np.var(mc_rain_preds, axis=0)
            
            if crop_region is not None:
                r_start, r_end, c_start, c_end = crop_region
                mask = self.preprocessor.land_mask[r_start:r_end, c_start:c_end]
            else:
                mask = self.preprocessor.land_mask
                
            valid_mask = mask == 1
            
            rain_mm = np.full(mask.shape, np.nan)
            tmax_c = np.full(mask.shape, np.nan)
            tmin_c = np.full(mask.shape, np.nan)
            extreme_p = np.full(mask.shape, np.nan)
            rain_uncertainty = np.full(mask.shape, np.nan)
            
            if np.any(valid_mask):
                raw_rain = self.preprocessor.inverse_transform_rain(mean_rain_norm[0, 0], mask)
                rain_mm[valid_mask] = raw_rain[valid_mask]
                
                flat_tmax = mean_tmax_norm[0, 0][valid_mask].reshape(-1, 1)
                flat_tmin = mean_tmin_norm[0, 0][valid_mask].reshape(-1, 1)
                tmax_c[valid_mask] = self.preprocessor.tmax_scaler.inverse_transform(flat_tmax).flatten()
                tmin_c[valid_mask] = self.preprocessor.tmin_scaler.inverse_transform(flat_tmin).flatten()
                
                extreme_p[valid_mask] = mean_extreme_prob[0, 0][valid_mask]
                rain_uncertainty[valid_mask] = var_rain[0, 0][valid_mask]
                
            # Construct input tensor for the next step by concatenating normalized channels
            next_input_np = np.concatenate([mean_rain_norm, mean_tmax_norm, mean_tmin_norm], axis=1) # shape (1, 3, H, W)
            next_input = torch.FloatTensor(next_input_np).to(self.device)
            
            # Step latent cell state
            with torch.no_grad():
                h_next, c_next = self.model.encoder_cell(next_input, (h_t, c_t))
                
            sim_timestamp = increment_date_str(current_date_str, step)
            
            metadata = {
                "crop_region": crop_region,
                "num_samples": num_samples,
                "rainfall_uncertainty": rain_uncertainty,
                "simulated": True,
                "sim_step": step
            }
            
            sim_state = ClimateState(
                rainfall=rain_mm,
                tmax=tmax_c,
                tmin=tmin_c,
                extreme_probability=extreme_p,
                timestamp=sim_timestamp,
                metadata=metadata,
                history_buffer=list(self.history) + list(self.simulation_timeline),
                latent_hidden_state=(h_next.clone(), c_next.clone())
            )
            
            self.simulation_timeline.append(sim_state)
            h_t, c_t = h_next, c_next
            
        return self.simulation_timeline

    def forecast(self, days: int, crop_region: Optional[Tuple[int, int, int, int]] = None, num_samples: int = 15) -> ClimateState:
        """
        Generates and returns tomorrow's or future target day's forecast state using simulate.
        """
        timeline = self.simulate(days=days, crop_region=crop_region, num_samples=num_samples)
        self.forecast_state = timeline[-1]
        return self.forecast_state

    def advance(self) -> ClimateState:
        """
        Advances the twin's current state to the first simulated future state in the timeline.
        """
        if not self.simulation_timeline:
            raise ValueError("No simulated timeline available to advance.")
            
        next_state = self.simulation_timeline.pop(0)
        self.previous_state = self.current_state
        self.current_state = next_state
        self.hidden_state = next_state.latent_hidden_state
        self.history.append(next_state)
        
        # Correct sim steps of the remaining timeline
        for state in self.simulation_timeline:
            if "sim_step" in state.metadata:
                state.metadata["sim_step"] -= 1
                
        return self.current_state

    def get_current_state(self) -> Optional[ClimateState]:
        return self.current_state

    def get_history(self) -> List[ClimateState]:
        return self.history

    def reset(self) -> None:
        self.current_state = None
        self.previous_state = None
        self.forecast_state = None
        self.history = []
        self.simulation_timeline = []
        self.hidden_state = None


class ClimateTwinState:
    """
    Legacy wrapper class maintained for strict backward compatibility.
    Internally delegates state updates and predictions to ClimateTwinEngine.
    """
    def __init__(self, model, device, h=None, w=None):
        self.model = model
        self.device = device
        self.h = h
        self.w = w
        self.hidden_state = None
        
    def initialize_state(self, historical_sequence):
        self.model.eval()
        with torch.no_grad():
            b, seq_len, _, H, W = historical_sequence.size()
            if self.h is None or self.w is None:
                self.h = H
                self.w = W
            h_t, c_t = self.model.encoder_cell.init_hidden(batch_size=b, image_size=(self.h, self.w))
            
            for t in range(seq_len):
                h_t, c_t = self.model.encoder_cell(historical_sequence[:, t].to(self.device), (h_t, c_t))
                
            self.hidden_state = (h_t, c_t)
            
    def update(self, daily_observation):
        if self.h is None or self.w is None:
            _, _, H, W = daily_observation.size()
            self.h = H
            self.w = W
            
        if self.hidden_state is None:
            self.hidden_state = self.model.encoder_cell.init_hidden(batch_size=1, image_size=(self.h, self.w))
            
        h_cur, c_cur = self.hidden_state
        with torch.no_grad():
            h_next, c_next = self.model.encoder_cell(daily_observation.to(self.device), (h_cur.to(self.device), c_cur.to(self.device)))
            self.hidden_state = (h_next, c_next)
            
    def predict(self, preprocessor, num_samples=15, crop_region=None):
        if self.hidden_state is None:
            raise ValueError("Twin state uninitialized.")
            
        self.model.eval()
        enable_dropout(self.model)
        
        h_t, c_t = self.hidden_state
        
        mc_rain_preds = []
        mc_tmax_preds = []
        mc_tmin_preds = []
        mc_extreme_probs = []
        
        with torch.no_grad():
            for _ in range(num_samples):
                shared_features = self.model.shared_decoder(h_t)
                pred_rain = self.model.rain_head(shared_features).cpu().numpy()
                pred_temp = self.model.temp_head(shared_features).cpu().numpy()
                pred_extreme_logits = self.model.extreme_head(shared_features)
                pred_extreme_prob = torch.sigmoid(pred_extreme_logits).cpu().numpy()
                
                mc_rain_preds.append(pred_rain)
                mc_tmax_preds.append(pred_temp[:, 0:1])
                mc_tmin_preds.append(pred_temp[:, 1:2])
                mc_extreme_probs.append(pred_extreme_prob)
                
        mc_rain_preds = np.stack(mc_rain_preds)
        mc_tmax_preds = np.stack(mc_tmax_preds)
        mc_tmin_preds = np.stack(mc_tmin_preds)
        mc_extreme_probs = np.stack(mc_extreme_probs)
        
        mean_rain_norm = np.mean(mc_rain_preds, axis=0)
        mean_tmax_norm = np.mean(mc_tmax_preds, axis=0)
        mean_tmin_norm = np.mean(mc_tmin_preds, axis=0)
        mean_extreme_prob = np.mean(mc_extreme_probs, axis=0)
        var_rain = np.var(mc_rain_preds, axis=0)
        
        if crop_region is not None:
            r_start, r_end, c_start, c_end = crop_region
            mask = preprocessor.land_mask[r_start:r_end, c_start:c_end]
        else:
            mask = preprocessor.land_mask
            
        valid_mask = mask == 1
        
        rain_mm = np.full(mask.shape, np.nan)
        rain_uncertainty = np.full(mask.shape, np.nan)
        tmax_celsius = np.full(mask.shape, np.nan)
        tmin_celsius = np.full(mask.shape, np.nan)
        extreme_probability = np.full(mask.shape, np.nan)
        
        if np.any(valid_mask):
            raw_rain = preprocessor.inverse_transform_rain(mean_rain_norm[0, 0], mask)
            rain_mm[valid_mask] = raw_rain[valid_mask]
            rain_uncertainty[valid_mask] = var_rain[0, 0][valid_mask]
            
            flat_tmax = mean_tmax_norm[0, 0][valid_mask].reshape(-1, 1)
            flat_tmin = mean_tmin_norm[0, 0][valid_mask].reshape(-1, 1)
            tmax_celsius[valid_mask] = preprocessor.tmax_scaler.inverse_transform(flat_tmax).flatten()
            tmin_celsius[valid_mask] = preprocessor.tmin_scaler.inverse_transform(flat_tmin).flatten()
            
            extreme_probability[valid_mask] = mean_extreme_prob[0, 0][valid_mask]
            
        return {
            'rainfall_mm': rain_mm,
            'rainfall_uncertainty': rain_uncertainty,
            'tmax_celsius': tmax_celsius,
            'tmin_celsius': tmin_celsius,
            'extreme_probability': extreme_probability
        }
        
    def get_state_vector(self, date_str, forecast_results):
        if self.hidden_state is None:
            raise ValueError("Twin state uninitialized.")
            
        h_t, c_t = self.hidden_state
        embedding = h_t[0].cpu().detach().numpy()
        extreme_map = forecast_results['extreme_probability']
        avg_risk = float(np.nanmean(extreme_map)) if np.any(~np.isnan(extreme_map)) else 0.0
        uncertainty_map = forecast_results['rainfall_uncertainty']
        avg_uncertainty = float(np.nanmean(uncertainty_map)) if np.any(~np.isnan(uncertainty_map)) else 0.0
        
        return {
            'date': date_str,
            'embedding': embedding,
            'extreme_risk': avg_risk,
            'uncertainty': avg_uncertainty
        }