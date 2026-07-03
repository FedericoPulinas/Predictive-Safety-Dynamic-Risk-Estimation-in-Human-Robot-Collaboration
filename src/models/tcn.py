import torch
import torch.nn as nn
import torch.nn.functional as F

class CausalConv1d(nn.Module):
    """
    Causal (unidirectional) 1D convolution that only uses past information

    Key property: Output at time t only depends on inputs at times t, t-1, t-2, ...
    Never uses future information (times t+1, t+2, ...)
    """

    def __init__(self, in_channels, out_channels, kernel_size, dilation=1):
        """
        Args:
            in_channels: Number of input channels (features)
            out_channels: Number of output channels (filters)
            kernel_size: Size of convolutional kernel
            dilation: Dilation factor (1=no dilation, 2=skip every other, etc.)
        """
        super().__init__()

        # Calculate padding needed for causal convolution
        # Padding = (kernel_size - 1) * dilation ensures we only see the past
        self.padding = (kernel_size - 1) * dilation

        self.conv = nn.Conv1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            padding=self.padding,
            dilation=dilation
        )

    def forward(self, x):
        """
        Forward pass with causal masking

        Args:
            x: (batch, channels, time) tensor

        Returns:
            (batch, channels, time) tensor
        """
        # Apply convolution (this adds padding on both sides)
        x = self.conv(x)

        # Remove future information by chopping off right padding
        if self.padding > 0:
            x = x[:, :, :-self.padding]

        return x


class ResidualBlock(nn.Module):
    """
    Residual block with two causal conv layers, batch norm, and dropout

    Architecture:
        x → CausalConv → BatchNorm → ReLU → Dropout →
            CausalConv → BatchNorm → (+residual) → ReLU → Dropout → output
    """

    def __init__(self, n_channels, kernel_size, dilation, dropout=0.2):
        """
        Args:
            n_channels: Number of channels (same for input and output)
            kernel_size: Kernel size for convolutions
            dilation: Dilation factor for this block
            dropout: Dropout probability
        """
        super().__init__()

        # First conv layer
        self.conv1 = CausalConv1d(
            in_channels=n_channels,
            out_channels=n_channels,
            kernel_size=kernel_size,
            dilation=dilation
        )
        self.bn1 = nn.BatchNorm1d(n_channels)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)

        # Second conv layer
        self.conv2 = CausalConv1d(
            in_channels=n_channels,
            out_channels=n_channels,
            kernel_size=kernel_size,
            dilation=dilation
        )
        self.bn2 = nn.BatchNorm1d(n_channels)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x):
        """
        Forward pass with residual connection

        Args:
            x: (batch, n_channels, time) tensor

        Returns:
            (batch, n_channels, time) tensor
        """
        # Save residual
        residual = x

        # First conv block
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu1(out)
        out = self.dropout1(out)

        # Second conv block
        out = self.conv2(out)
        out = self.bn2(out)

        # Add residual connection (helps gradient flow)
        out = out + residual
        out = self.relu2(out)
        out = self.dropout2(out)

        return out


class TemporalConvNet(nn.Module):
    """
    Temporal Convolutional Network for safety prediction

    Architecture:
        Input → Projection → Block1(d=1) → Block2(d=2) → Block3(d=4) →
        GlobalAvgPool → FC → Output

    Key features:
        - Dilated causal convolutions capture multiple timescales
        - Residual connections enable deep networks
        - Batch normalization stabilizes training
        - Dropout prevents overfitting
    """

    def __init__(self,
                 n_features,
                 n_classes=3,
                 n_channels=64,
                 kernel_size=3,
                 num_levels=3,
                 dropout=0.2):
        """
        Args:
            n_features: Number of input features per timestep
            n_classes: Number of output classes (3: Safe/Warning/Critical)
            n_channels: Number of convolutional filters
            kernel_size: Kernel size for all convolutions
            num_levels: Number of residual blocks with exponentially increasing dilation
            dropout: Dropout probability
        """
        super().__init__()

        self.n_features = n_features
        self.n_classes = n_classes
        self.n_channels = n_channels
        self.num_levels = num_levels
        self.kernel_size = kernel_size

        # Input projection: map features to hidden dimension
        # (batch, n_features, time) → (batch, n_channels, time)
        self.input_proj = nn.Conv1d(
            in_channels=n_features,
            out_channels=n_channels,
            kernel_size=1  # 1x1 conv = pointwise projection
        )

        # Create residual blocks with exponentially increasing dilation
        # num_levels=3: dilations=[1, 2, 4]
        # num_levels=4: dilations=[1, 2, 4, 8]
        # num_levels=5: dilations=[1, 2, 4, 8, 16]
        self.blocks = nn.ModuleList()
        for i in range(num_levels):
            dilation = 2 ** i  # Exponential dilation: 1, 2, 4, 8, ...
            self.blocks.append(
                ResidualBlock(
                    n_channels=n_channels,
                    kernel_size=kernel_size,
                    dilation=dilation,
                    dropout=dropout
                )
            )

        # Global average pooling: aggregate temporal information
        self.gap = nn.AdaptiveAvgPool1d(1)

        # Classification head
        self.fc = nn.Linear(n_channels, n_classes)

    def forward(self, x):
        """
        Forward pass

        Args:
            x: (batch, sequence_length, n_features) tensor
               Example: (32, 10, 35) = 32 samples, 10 timesteps, 35 features

        Returns:
            logits: (batch, n_classes) tensor
                   Example: (32, 3) = 32 samples, 3 class scores
        """
        # Transpose to channels-first format for Conv1d
        # (batch, sequence_length, n_features) → (batch, n_features, sequence_length)
        x = x.transpose(1, 2)  # (32, 35, 10)

        # Input projection
        x = self.input_proj(x)  # (32, 64, 10)

        # Pass through all residual blocks
        for block in self.blocks:
            x = block(x)  # (32, 64, 10)

        # Global average pooling: (32, 64, 10) → (32, 64, 1)
        x = self.gap(x)

        # Remove time dimension: (32, 64, 1) → (32, 64)
        x = x.squeeze(-1)

        # Classification: (32, 64) → (32, 3)
        logits = self.fc(x)

        return logits

    def get_receptive_field(self):
        """
        Calculate theoretical receptive field

        Receptive field = number of timesteps the network can see

        Formula: RF = 1 + sum(2 * dilation * (kernel_size - 1)) for all blocks

        Example with num_levels=3, kernel_size=3:
        - Block 1 (d=1): adds 2*1*(3-1) = 4 timesteps
        - Block 2 (d=2): adds 2*2*(3-1) = 8 timesteps
        - Block 3 (d=4): adds 2*4*(3-1) = 16 timesteps
        - Total: 1 + 4 + 8 + 16 = 29 timesteps

        But with sequence_length=10, effective receptive field = min(29, 10) = 10
        """
        receptive_field = 1
        for i in range(self.num_levels):
            dilation = 2 ** i
            receptive_field += 2 * dilation * (self.kernel_size - 1)
        return receptive_field


def create_tcn_model(n_features, n_classes=3, n_channels=64, kernel_size=3, num_levels=3, dropout=0.2):
    """
    Factory function to create TCN model

    Args:
        n_features: Number of input features
        n_classes: Number of output classes (default: 3)
        n_channels: Number of convolutional filters (default: 64)
        kernel_size: Kernel size for convolutions (default: 3)
        num_levels: Number of residual blocks (default: 3)
        dropout: Dropout probability (default: 0.2)

    Returns:
        TemporalConvNet model
    """
    model = TemporalConvNet(
        n_features=n_features,
        n_classes=n_classes,
        n_channels=n_channels,
        kernel_size=kernel_size,
        num_levels=num_levels,
        dropout=dropout
    )

    # Print model summary
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\nTCN Model Summary:")
    print(f"  Input features: {n_features}")
    print(f"  Output classes: {n_classes}")
    print(f"  Hidden channels: {n_channels}")
    print(f"  Kernel size: {kernel_size}")
    print(f"  Number of levels: {num_levels}")
    print(f"  Total parameters: {n_params:,}")
    print(f"  Receptive field: {model.get_receptive_field()} timesteps")

    return model