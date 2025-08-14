import torch
import torch.nn as nn


class RecurrentForward(nn.Module):
    """
    Unified recurrent neural network model that supports different cell types.

    Parameters:
    -----------
    cell_type : str
        Type of recurrent cell to use ('rnn', 'lstm', or 'gru')
    hidden_size : int
        Number of features in the hidden state
    num_layers : int
        Number of recurrent layers
    input_size : int
        Number of features in input (default: 1 for univariate time series)
    output_size : int
        Number of output features (default: 1 for single-step prediction)
    dropout : float
        Dropout rate between recurrent layers (if num_layers > 1)
    """

    def __init__(
        self,
        cell_type="rnn",
        hidden_size=64,
        num_layers=2,
        input_size=1,
        output_size=1,
        dropout=0.2,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.cell_type = cell_type.lower()
        self.input_size = input_size
        self.dropout = dropout

        # select recurrent cell type
        if self.cell_type == "lstm":
            self.rnn_cell = nn.LSTM(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout if num_layers > 1 else 0,
            )
        else:  # default to vanilla RNN
            self.rnn_cell = nn.RNN(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout if num_layers > 1 else 0,
            )

        # Output layer
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        batch_size = x.size(0)

        # Initialize hidden states based on cell type
        if self.cell_type == "lstm":
            # LSTM requires both hidden state and cell state
            h0 = torch.zeros(self.num_layers, batch_size, self.hidden_size).to(x.device)
            c0 = torch.zeros(self.num_layers, batch_size, self.hidden_size).to(x.device)
            hidden = (h0, c0)
        else:
            # RNN and GRU only require a single hidden state
            h0 = torch.zeros(self.num_layers, batch_size, self.hidden_size).to(x.device)
            hidden = h0

        # Forward pass through recurrent layer
        if self.cell_type == "lstm":
            output, (hn, cn) = self.rnn_cell(x, hidden)
        else:
            output, hn = self.rnn_cell(x, hidden)

        # Use last time step output for prediction
        output = self.fc(output[:, -1, :])

        return output
