import torch
import torch.nn as nn
from models.convlstm import ConvLSTMCell

class ClimateDigitalTwinV1(nn.Module):
    def __init__(self, in_channels=3, hidden_dim=32, kernel_size=(3, 3), dropout_prob=0.2):
        """
        AI-powered Extreme Event-Aware Climate Digital Twin.
        Lightweight ConvLSTM encoder and multi-task prediction heads optimized for CPU.
        """
        super(ClimateDigitalTwinV1, self).__init__()
        self.in_channels = in_channels
        self.hidden_dim = hidden_dim
        
        # Spatio-temporal encoder (ConvLSTM)
        self.encoder_cell = ConvLSTMCell(in_channels, hidden_dim, kernel_size)
        
        # Shared Decoder (Feature extraction from the twin state)
        self.shared_decoder = nn.Sequential(
            nn.Conv2d(hidden_dim, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Dropout2d(dropout_prob)  # Active during training, and forced active during MC Dropout inference
        )
        
        # Multi-Task Heads
        # Head 1: Rainfall Regression
        self.rain_head = nn.Sequential(
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 1, kernel_size=1)
        )
        
        # Head 2: Temperature Regression (Tmax, Tmin)
        self.temp_head = nn.Sequential(
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 2, kernel_size=1)
        )
        
        # Head 3: Extreme Event Classification (Binary Probability Logits)
        self.extreme_head = nn.Sequential(
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 1, kernel_size=1)
            # Note: No Sigmoid here. We will use BCEWithLogitsLoss for numerical stability.
        )

    def forward(self, x):
        # x shape: (Batch, Seq_Len, Channels, H, W)
        b, seq_len, _, h, w = x.size()
        
        # Initialize twin hidden state on the correct device
        h_t, c_t = self.encoder_cell.init_hidden(batch_size=b, image_size=(h, w))
        
        # Unroll sequence
        for t in range(seq_len):
            h_t, c_t = self.encoder_cell(x[:, t, :, :, :], (h_t, c_t))
            
        # h_t is the encoded climate state representing day N
        shared_features = self.shared_decoder(h_t)
        
        pred_rain = self.rain_head(shared_features)
        pred_temp = self.temp_head(shared_features)
        pred_extreme_logits = self.extreme_head(shared_features)
        
        return pred_rain, pred_temp, pred_extreme_logits