import torch.nn as nn
from pytorch_tcn import TCN


class TCNBlocks(nn.Module):
    """
    TCN model for time series forecasting.

    Args:
        num_channels (list): Number of filters in each TCN layer, e.g. [25, 25, 25]
        kernel_size (int): Size of convolution kernel
        dropout (float): Dropout rate for regularization

    Input: [batch_size, seq_len, 1]
    Output: [batch_size, 1]
    """

    def __init__(self, num_channels, kernel_size, dropout):
        super().__init__()
        # Initialize TCN layer
        self.num_channels = num_channels
        self.kernel_size = kernel_size
        self.dropout = dropout
        self.tcn = TCN(
            num_inputs=1,  # univariate time series
            num_channels=self.num_channels,
            kernel_size=self.kernel_size,
            dropout=self.dropout,
        )

        self.fc = nn.Linear(self.num_channels[-1], 1)  # Final fully connected layer

    def forward(self, x):

        # Args:
        #     x: Input tensor of shape [batch_size, seq_len, features]
        #         or [batch_size, features, seq_len] for TCN
        # Returns:
        #     One-step ahead forecast: [batch_size, 1]

        if x.dim() == 3 and x.size(1) != 1:
            x = x.transpose(1, 2)

        # Apply TCN
        output = self.tcn(x)  # Shape: [batch_size, num_channels[-1], seq_len]

        # Transpose to get [batch_size, seq_len, num_channels[-1]]
        output = output.transpose(1, 2)

        # Apply linear layer to reduce the feature dimension
        output = self.fc(output)  # Shape: [batch_size, seq_len, 1]

        # Get last time step prediction
        output = output[:, -1, :]  # Shape: [batch_size, 1]

        return output
