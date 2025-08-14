import torch
from torch.utils.data import TensorDataset, DataLoader
import torch.nn as nn
import torch.optim as optim
import sys

import sys
import os

# Add src directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.rnn_models import RecurrentForward
from models.tcn_model import TCNBlocks
from models.transformer_model import Transformer

# from ..models.rnn_models import RecurrentForward
# from ..models.tcn_model import TCNBlocks
# from ..models.transformer_model import Transformer


def RNN(**kwargs):
    return RecurrentForward(**kwargs)


def TCN(**kwargs):
    return TCNBlocks(**kwargs)


def TransformerModel(**kwargs):
    return Transformer(**kwargs)


def get_model(model, **kwargs):
    return model(**kwargs)


class ForecastingModel:
    def __init__(self, model, batch_size, epochs, learning_rate, **kwargs):
        self.learning_rate = learning_rate
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # Create model and move to device (GPU or CPU)
        self.model = get_model(model, **kwargs)
        self.model = self.model.to(self.device)
        self.criterion = nn.MSELoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)
        self.batch_size = batch_size
        self.epochs = epochs

    def train(self, train_input, train_output):
        train_dataset = TensorDataset(train_input, train_output)
        train_loader = DataLoader(
            train_dataset, batch_size=self.batch_size, shuffle=False
        )
        losses_per_epoch = []
        num_batches = len(train_loader)
        for epoch in range(self.epochs):
            self.model.train()
            total_loss = 0  # the loss at the end of one epoch

            for inputs, targets in train_loader:
                # Move batch to device
                inputs = inputs.to(self.device)
                targets = targets.to(self.device)

                # Forward pass
                self.optimizer.zero_grad()
                outputs = self.model(inputs)
                loss = self.criterion(outputs, targets)

                # Backward pass
                loss.backward()
                self.optimizer.step()

                # Accumulate loss
                total_loss += loss.item()  # for a single batch

            losses_per_epoch.append(total_loss / num_batches)

        return losses_per_epoch  # the loss over all batches for each epoch
        # losses_per_epoch

    def evaluate(self, test_input, test_output):
        self.model.eval()
        with torch.no_grad():
            inputs = test_input.to(self.device)
            targets = test_output.to(self.device)
            # Forward pass
            outputs = self.model(inputs)
            loss = self.criterion(outputs, targets)
            # Get results
            test_outputs = outputs.cpu()
            test_loss = loss.item()

        return test_outputs, test_loss

    def predict(self, input_data):
        # Move to device
        input_data = input_data.to(self.device)

        # Set model to evaluation mode
        self.model.eval()

        # Make prediction
        with torch.no_grad():
            prediction = self.model(input_data)
        # Return result on CPU for further processing
        return prediction.cpu()
