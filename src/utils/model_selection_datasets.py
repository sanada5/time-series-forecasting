"""
For hyperparameter tuning, choose the following spaces for each model and dataset pair

1. Vanilla RNN & LSTM:

    1. Hourly energy consumption

        window_size = trial.suggest_int('window_size', 24, 24*8)  
        batch_size = trial.suggest_int('batch_size', 16, 128, log=True) 
        hidden_size = trial.suggest_int('hidden_size', 32, 512, log=True)  
        num_layers = trial.suggest_int('num_layers', 1, 4)  
        dropout = trial.suggest_float('dropout', 0.1, 0.5)  
        learning_rate = trial.suggest_float('learning_rate', 1e-4, 1e-2, log=True)  
        epochs = trial.suggest_int('epochs', 20, 200)  

    2. Daily average temperature

        window_size = trial.suggest_int('window_size', 100, 400)  
        batch_size = trial.suggest_int('batch_size', 16, 128, log=True)  
        hidden_size = trial.suggest_int('hidden_size', 32, 512, log=True)  
        num_layers = trial.suggest_int('num_layers', 1, 4)  
        dropout = trial.suggest_float('dropout', 0.1, 0.5)  
        learning_rate = trial.suggest_float('learning_rate', 1e-4, 1e-2, log=True) 
        epochs = trial.suggest_int('epochs', 20, 200)  


    3. Closing price

        window_size = trial.suggest_int('window_size', 10, 300) 
        batch_size = trial.suggest_int('batch_size', 16, 200, log=True)  
        hidden_size = trial.suggest_int('hidden_size', 32, 256, log=True)  
        num_layers = trial.suggest_int('num_layers', 1, 4)  
        dropout = trial.suggest_float('dropout', 0.1, 0.5)  
        learning_rate = trial.suggest_float('learning_rate', 1e-4, 1e-2, log=True) 
        epochs = trial.suggest_int('epochs', 20, 200)  


2. TCN 

        window_size = trial.suggest_int('window_size', 100, 400) 
        learning_rate = trial.suggest_float('learning_rate', 1e-4, 5e-2, log=True)
        batch_size = trial.suggest_int('batch_size', 32, 400, log=True)
        #window_size = trial.suggest_int('window_size', 2, 100)
        epochs = trial.suggest_int('epochs', 30, 300, log=True)
        channel_configs = [ [16],[32], [64],
                            [16, 16],
                            [32, 32],           
                            [32, 64],           
                            [16, 16, 16],      
                            [32, 32, 32],       
                            [64, 64, 64],       
                            [16, 32, 16],     
                            [16, 16, 16, 16],  
                            [32, 32, 32, 32]   
                        ]

        num_channels = trial.suggest_categorical('num_channels', channel_configs)
        kernel_size = trial.suggest_categorical('kernel_size', [2, 3, 5])
        dropout = trial.suggest_float('dropout', 0.0, 0.4)


3. Transformer

        window_size = trial.suggest_int('window_size', 10, 300)  # 1-8 weeks
        batch_size = trial.suggest_int('batch_size', 16, 300, log=True)  # Reduced from 128→64
        learning_rate = trial.suggest_float('learning_rate', 1e-4, 5e-2, log=True)
        epochs = trial.suggest_int('epochs', 30, 300, log=True)
        d_model = trial.suggest_categorical('d_model', [8, 16, 32, 64])
        n_heads = trial.suggest_categorical('n_heads', [1, 2, 4])
        dropout = trial.suggest_float('dropout', 0.0, 0.4)
        ff_multiplier = trial.suggest_categorical('ff_multiplier', [1.0, 2.0, 3.0])
        n_layers = trial.suggest_int('n_layers', 1, 3)
        decoder_multiplier = trial.suggest_categorical('decoder_multiplier', [1.0, 2.0, 4.0])

"""


# Since the data need to be scaled for training and I use time series split (instead of blocked cross validation) 
# for model selection, the target that must be minimized, shall slightly change compared to the file under 
# training/optuna_optimizer.py

import numpy as np
import torch
from sklearn.model_selection import TimeSeriesSplit
import optuna
from sklearn.preprocessing import MinMaxScaler
import sys 
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from training.trainer import get_model, RNN, TCN, TransformerModel, ForecastingModel
from training.optuna_optimizer import run_bayesian_optimization
from splitting_real_dataset import splitting_into_arrays, splitting_into_arrays_train_test


def create_objective(time_series):
    def objective(trial):
        # Define hyperparameters to optimize for RNN (i.e., depending on the dataset and model, select one of the above)
        # example: dataset 1
        window_size = trial.suggest_int('window_size', 24, 24*8)  
        batch_size = trial.suggest_int('batch_size', 16, 128, log=True) 
        hidden_size = trial.suggest_int('hidden_size', 32, 512, log=True)  
        num_layers = trial.suggest_int('num_layers', 1, 4)  
        dropout = trial.suggest_float('dropout', 0.1, 0.5)  
        learning_rate = trial.suggest_float('learning_rate', 1e-4, 1e-2, log=True)  
        epochs = trial.suggest_int('epochs', 20, 200)  

        #load the time series data
        
        input_train, output_train = splitting_into_arrays(time_series, window_size)[:2]
        # Create blocked CV folds
        n_splits = 5
        cv = TimeSeriesSplit(n_splits=n_splits)

        # Store errors from each fold
        fold_errors = []

        scaler = MinMaxScaler(feature_range=(0, 1))

        # Perform cross-validation
        for fold_idx, (train_idx, test_idx) in enumerate(cv.split(input_train)):
            # Split data according to fold indices
            #train_idx = torch.tensor(train_idx, dtype=torch.long)
            #test_idx = torch.tensor(test_idx, dtype=torch.long)
            X_train, y_train = input_train[train_idx], output_train[train_idx]
            X_test, y_test = input_train[test_idx], output_train[test_idx]
            train_data = np.concatenate([X_train[0], y_train])
            test_data = y_test
            scaler.fit(train_data.reshape(-1, 1))
            train_data_normalized = scaler.transform(train_data.reshape(-1, 1)).flatten()
            test_data_normalized = scaler.transform(test_data.reshape(-1, 1)).flatten()
            dataset = splitting_into_arrays_train_test(train_data_normalized, test_data_normalized, window_size)
            #  input_train, output_train, input_test, output_test
            X_train, y_train, X_test, y_test_scaled = [torch.FloatTensor(np.array(dataset[0])).unsqueeze(2),
                                        torch.FloatTensor(np.array(dataset[1])).unsqueeze(1),
                                        torch.FloatTensor(np.array(dataset[2])).unsqueeze(2),
                                        torch.FloatTensor(np.array(dataset[3])).unsqueeze(1)]
            #initialize the RNN model
            model = ForecastingModel(RNN,
                cell_type = 'lstm',
                batch_size=batch_size,
                epochs=epochs,
                learning_rate=learning_rate,
                hidden_size=hidden_size,
                num_layers=num_layers,
                dropout=dropout
                            )

            # Train the model
            model.train(X_train, y_train)

            # Evaluate on test set

            scaled_test_output = model.evaluate(X_test, y_test_scaled)[0]
            test_output = scaler.inverse_transform(scaled_test_output.numpy())
            test_error = np.mean((test_output - y_test)**2)
            fold_errors.append(test_error)

            scalar = MinMaxScaler(feature_range=(0, 1))


            # Calculate mean error across all folds

        mean_cv_error = np.mean(fold_errors)
        return mean_cv_error

    return objective



# Obtain the best hyperparameters using the following:
# run_bayesian_optimization(time_series)


