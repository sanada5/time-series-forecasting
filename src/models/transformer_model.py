import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    """Implementation of the positional encoding relations"""

    def __init__(self, d_model, seq_len):
        super(PositionalEncoding, self).__init__()
        # Create positional encoding matrix
        pe = torch.zeros(seq_len, d_model)
        pos = torch.arange(0, seq_len, dtype=torch.float).unsqueeze(0).transpose(0, 1)
        denominator = 1 / (10000 ** ((2 * torch.arange(d_model)) / d_model)).unsqueeze(
            0
        )
        position_dmodel = pos * denominator

        # Calculate sin/cos values
        pe[:, 0::2] = torch.sin(position_dmodel[:, 0::2])
        pe[:, 1::2] = torch.cos(position_dmodel[:, 1::2])

        # Add batch dimension
        pe = pe.unsqueeze(0)  # Shape: [1, seq_len, d_model]

        # Register buffer with same name as used in forward
        self.register_buffer("pe", pe)  # Using 'pe' instead of 'pos_encoding'

    def forward(self, x):
        """
        Args:
            x: Input tensor of shape [batch_size, seq_len, *]
        Returns:
            Positional encoding of shape [batch_size, seq_len, d_model]
        """
        return self.pe.repeat(x.size(0), 1, 1)


class Transformer(nn.Module):
    """
    Transformer model for univariate time series forecasting.


    Args:
        seq_len: Length of input sequence (needed for positional encoding)
        d_model: Model hidden dimension size.
        nhead: Number of attention heads in multi-head attention.
        dropout: Dropout probability for regularization.
        nblocks: Number of transformer encoder blocks.
        ff_multiplier: Multiplier for feedforward network dimension.
        dim_forward: Hidden dimension in the output decoder.
    """

    def __init__(
        self,
        seq_len,
        d_model=2,
        n_heads=2,
        dropout=0.1,
        n_layers=1,
        ff_multiplier=1,
        # dim_forward=1,
        decoder_multiplier=1,
    ):
        super(Transformer, self).__init__()

        # Input embedding: map univariate time series to higher dimensional space
        self.input_embed = nn.Linear(1, d_model, bias=False)

        # Positional encoding
        self.pos_embed = PositionalEncoding(d_model, seq_len)

        # Transformer encoder layers
        self.encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dropout=dropout,
            dim_feedforward=int(d_model * ff_multiplier),
            batch_first=True,
        )

        # Transformer encoder
        self.transformer_encoder = nn.TransformerEncoder(
            self.encoder_layer, num_layers=n_layers
        )

        # Decoder for one-step ahead prediction

        self.decoder = nn.Sequential(
            nn.Linear(d_model, int(decoder_multiplier * d_model)),
            nn.ReLU(),
            nn.Linear(int(decoder_multiplier * d_model), 1),
        )

    def _generate_square_subsequent_mask(self, sz):
        mask = (torch.triu(torch.ones(sz, sz)) == 1).transpose(0, 1)
        mask = (
            mask.float()
            .masked_fill(mask == 0, float("-inf"))
            .masked_fill(mask == 1, float(0.0))
        )
        return mask

    def forward(self, x):
        # x shape should be [batch_size, seq_len, 1]
        # Generate mask for causal attention
        src_mask = self._generate_square_subsequent_mask(x.shape[1]).to(x.device)

        # Input embedding
        x = self.input_embed(x)  # [batch_size, seq_len, d_model]

        # Add positional encoding
        x = x + self.pos_embed(x)  # [batch_size, seq_len, d_model]

        # Apply transformer encoder with causal mask
        x = self.transformer_encoder(x, src_mask)  # [batch_size, seq_len, d_model]

        # Take final time step's representation for one-step ahead prediction
        y_hat = self.decoder(x[:, -1, :])  # [batch_size, 1]

        return y_hat
