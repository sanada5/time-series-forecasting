import numpy as np
import torch
from sklearn.model_selection import KFold
import optuna
from .trainer import get_model, RNN, TCN, TransformerModel, ForecastingModel


class DataPreprocessing:
    def __init__(self, data, train_size=10000, test_size=4000):
        self.data = data
        self.train_size = train_size
        self.test_size = test_size

    def splitting_into_arrays(self, window_size):
        """
        Split the time series into training (10.000) and testing sets (4.000)
        """
        train_data = self.data[: self.train_size]
        test_data = self.data[self.train_size : self.train_size + self.test_size]
        train_input, train_output, test_input, test_output = [], [], [], []
        for i in range(self.train_size - window_size):
            train_input.append(self.data[i : i + window_size])
            train_output.append(self.data[i + window_size])
        for i in range(
            self.train_size - window_size,
            self.train_size + self.test_size - window_size,
        ):
            test_input.append(self.data[i : i + window_size])
            test_output.append(self.data[i + window_size])
        return [
            np.array(train_input),
            np.array(train_output),
            np.array(test_input),
            np.array(test_output),
        ]

    @staticmethod
    def splitting_into_arrays_train_test(train, test, window_size):
        train_input, train_output, test_input, test_output = [], [], [], []
        train_size = len(train)
        test_size = len(test)
        data = np.concatenate([train, test])
        for i in range(train_size - window_size):
            train_input.append(data[i : i + window_size])
            train_output.append(data[i + window_size])
        for i in range(train_size - window_size, train_size + test_size - window_size):
            test_input.append(data[i : i + window_size])
            test_output.append(data[i + window_size])
        return [
            np.array(train_input),
            np.array(train_output),
            np.array(test_input),
            np.array(test_output),
        ]


def create_objective(time_series):
    def objective(trial):
        # Define hyperparameter space for RNN/LSTM model

        window_size = trial.suggest_int("window_size", 2, 100)
        batch_size = trial.suggest_int("batch_size", 32, 356, log=True)
        hidden_size = trial.suggest_int("hidden_size", 16, 128, log=True)
        num_layers = trial.suggest_int("num_layers", 1, 5)
        dropout = trial.suggest_float("dropout", 0.0, 0.3)
        learning_rate = trial.suggest_float("learning_rate", 5e-4, 1e-2, log=True)
        epochs = trial.suggest_int("epochs", 30, 200, log=True)

        """
        For TCN, I have considered the following hyperparameter space:

        learning_rate = trial.suggest_float('learning_rate', 1e-4, 5e-2, log=True)
        batch_size = trial.suggest_int('batch_size', 32, 400, log=True)
        window_size = trial.suggest_int('window_size', 2, 100, log=True)
        epochs = trial.suggest_int('epochs', 30, 300, log=True)
        channel_configs = [ [16],[32], [64],
                            [16, 16],
                            [32, 32],           
                            [32, 64],          
                            [16, 16, 16],       
                            [32, 32, 32],       
                            [64, 64, 64],
                            [64, 32, 16],
                            [16, 32, 16]
                            ]
        num_channels = trial.suggest_categorical('num_channels', channel_configs)
        kernel_size = trial.suggest_categorical('kernel_size', [2, 3, 5])
        dropout = trial.suggest_float('dropout', 0.0, 0.4)
        


        For Transformer, I have considered the following hyperparameter space:

        batch_size = trial.suggest_int('batch_size', 32, 400, log=True)
        window_size = trial.suggest_int('seq_len', 5, 100, log=True)
        learning_rate = trial.suggest_float('learning_rate', 1e-4, 5e-2, log=True)
        epochs = trial.suggest_int('epochs', 30, 300, log=True)
        d_model = trial.suggest_categorical('d_model', [8, 16, 32, 64])
        n_heads = trial.suggest_categorical('n_heads', [1, 2, 4])
        dropout = trial.suggest_float('dropout', 0.0, 0.4)
        ff_multiplier = trial.suggest_categorical('ff_multiplier', [1.0, 2.0, 3.0])
        n_layers = trial.suggest_int('n_layers', 1, 3)
        decoder_multiplier = trial.suggest_categorical('decoder_multiplier', [1.0, 2.0, 4.0])       
        """

        # load the time series data

        processing = DataPreprocessing(data=time_series)
        input_train, output_train = processing.splitting_into_arrays(window_size)[:2]
        # Create blocked CV folds
        n_splits = 5
        cv = KFold(n_splits=n_splits, shuffle=False)

        # Store errors from each fold
        fold_errors = []

        # Perform cross-validation
        for fold_idx, (train_idx, test_idx) in enumerate(cv.split(input_train)):
            # Split data according to fold indices
            X_train, y_train = input_train[train_idx], output_train[train_idx]
            X_test, y_test = input_train[test_idx], output_train[test_idx]

            X_train, y_train, X_test, y_test = [
                torch.FloatTensor(np.array(X_train)).unsqueeze(2),
                torch.FloatTensor(np.array(y_train)).unsqueeze(1),
                torch.FloatTensor(np.array(X_test)).unsqueeze(2),
                torch.FloatTensor(np.array(y_test)).unsqueeze(1),
            ]
            # initialize the RNN model
            model = ForecastingModel(
                RNN,
                cell_type="vanilla rnn",
                batch_size=batch_size,
                epochs=epochs,
                learning_rate=learning_rate,
                hidden_size=hidden_size,
                num_layers=num_layers,
                dropout=dropout,
            )

            # Train the model
            model.train(X_train, y_train)

            # Evaluate on test set
            _, test_error = model.evaluate(X_test, y_test)
            fold_errors.append(test_error)

            # Calculate mean error across all folds

        mean_cv_error = np.mean(fold_errors)
        return mean_cv_error

    return objective


# Finally, the following implements the optuna hyperparameter selection method


def run_bayesian_optimization(time_series, series_id=None):
    if series_id is not None:
        print(f"🚀 Starting optimization for series {series_id}")

    study = optuna.create_study(direction="minimize")
    study.optimize(create_objective(time_series=time_series), n_trials=25)

    if series_id is not None:
        print(
            f"✅ Completed series {series_id} - Best value: {study.best_trial.value:.6f}"
        )

    trial = study.best_trial

    # Return the full parameter dictionary instead
    return {"params": trial.params, "loss": trial.value, "series_id": series_id}


# Example, running optimization for a specific time series (e.g., ar1)
# result = run_bayesian_optimization(ar1, series_id=1)
