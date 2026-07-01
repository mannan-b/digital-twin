import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiTaskClimateLoss(nn.Module):
    def __init__(self, w_rain=1.0, w_temp=1.0, w_extreme=2.5, pos_weight=15.0):
        super(MultiTaskClimateLoss, self).__init__()
        self.w_rain = w_rain
        self.w_temp = w_temp
        self.w_extreme = w_extreme
        self.pos_weight_val = pos_weight
        
        self.mse = nn.MSELoss()
        # BCEWithLogits combines Sigmoid and BCELoss safely
        # We pass pos_weight to address the 95th percentile imbalance (positive events are ~5-6%)
        self.bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight])) 

    def forward(self, pred_rain, pred_temp, pred_extreme, target_rain, target_temp, target_extreme):
        # 1. Rainfall Loss: Weighted Huber Loss (Task 2)
        # Huber loss robustly handles extreme rainfall outliers, and relu(target_rain) increases penalty for high rainfall pixels
        huber = F.huber_loss(pred_rain, target_rain, reduction='none', delta=1.5)
        loss_weight = 1.0 + 3.0 * torch.relu(target_rain)
        loss_rain = torch.mean(loss_weight * huber)
        
        # 2. Temperature Loss
        loss_temp = self.mse(pred_temp, target_temp)
        
        # 3. Extreme Classification Loss
        # Ensure pos_weight is on the correct device if needed
        if self.bce.pos_weight.device != pred_extreme.device:
            self.bce.pos_weight = self.bce.pos_weight.to(pred_extreme.device)
            
        loss_extreme = self.bce(pred_extreme, target_extreme)
        
        # Combined objective
        total_loss = (self.w_rain * loss_rain) + (self.w_temp * loss_temp) + (self.w_extreme * loss_extreme)
        
        return total_loss, loss_rain, loss_temp, loss_extreme