# error metrics across training runs (I have used these functions to obtain the datapoints represented in boxplots)
import random
from xml.parsers.expat import model
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold, TimeSeriesSplit
import torch
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import sys
import os

# Go up one level from utils to src
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from training.trainer import get_model, RNN, TCN, TransformerModel, ForecastingModel
from training.optuna_optimizer import DataPreprocessing
from splitting_real_dataset import splitting_into_arrays, splitting_into_arrays_train_test

seeds = [42, 0, 1, 123, 2023, 999, 1337, 5555, 7777, 9999] # Random seeds for reproducibility; training runs


class EvaluationMetrics:
    """
    This class provides several static methods which are cruicial for performance evaluation
    across different measures, as briefly described in the thesis
    """


    @staticmethod
    def determine_seed(seed):
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)

        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True

    @staticmethod
    def mean_absolute_error(y_true, y_pred):
        return np.mean(np.abs(y_true - y_pred))

    @staticmethod
    def mae_naive(y_train):
        return np.mean(np.abs(y_train[1:] - y_train[:-1]))

    def train_test_data_performance(self,time_series, seeds, window_size,model_type,batch_size,epochs, learning_rate, **params):
        """
        Evaluate the performance of the model on the test data, across various metrics 
        (designed for the synthetic datasets)

        time_series: the raw input time series data
        seeds: a list of random seeds for reproducibility
        window_size: the size of the sliding window for input sequences (obtained from the tuned model)
        model_type: the type of model to use (RNN, TCN, Transformer)
        batch_size: the batch size for training (obtained from the tuned model)
        epochs: the number of training epochs (obtained from the tuned model)
        learning_rate: the learning rate for the optimizer (obtained from the tuned model)
        **params: model specific parameters (e.g., hidden_size, num_layers etc)
        """
        processing = DataPreprocessing(data=time_series)
        input_train, output_train, input_test, output_test = processing.splitting_into_arrays(window_size)
        mse_error_train = []
        mse_error = []
        mae_error = []
        nrmse_error = []
        naive_error = []
        for seed in seeds:
            X_train, y_train, X_test, y_test = [torch.FloatTensor(np.array(input_train)).unsqueeze(2),
                                                 torch.FloatTensor(np.array(output_train)).unsqueeze(1),
                                                 torch.FloatTensor(np.array(input_test)).unsqueeze(2),
                                                 torch.FloatTensor(np.array(output_test)).unsqueeze(1)]
            # Initialize the RNN model
            self.determine_seed(seed)
            model = ForecastingModel(model_type, batch_size, epochs, learning_rate, **params)

            # Train the model
            model.train(X_train, y_train)

            # find the train error (mse), first
            predictions, train_error = model.evaluate(X_train, y_train)
            mse_error_train.append(train_error)

            # Evaluate on test set: mean squared error
            predictions, test_error = model.evaluate(X_test, y_test)

            mse_error.append(test_error)
            # mae error
            mae = mean_absolute_error(output_test, predictions.squeeze(1).numpy())
            mae_error.append(mae)
            # nrmse error
            whole_train = np.concatenate((input_train[0], output_train))
            max_train = np.max(whole_train)
            min_train = np.min(whole_train)
            nrmse = np.sqrt(test_error) / (max_train - min_train)
            nrmse_error.append(nrmse*100)
            # mean scaled absolute error
            naive = self.mae_naive(whole_train)
            mean_scaled_absolute_error = mae / naive
            naive_error.append(mean_scaled_absolute_error)
        # Calculate mean error across all folds

        return {'mse': mse_error, 'mse_mean': np.mean(mse_error), 'mse_std': np.std(mse_error),
            'mae': mae_error, 'mae_mean': np.mean(mae_error), 'mae_std': np.std(mae_error),
            'nrmse': nrmse_error, 'nrmse_mean': np.mean(nrmse_error), 'nrmse_std': np.std(nrmse_error),
            'naive': naive_error, 'naive_mean': np.mean(naive_error), 'naive_std': np.std(naive_error),
            'mse_train': mse_error_train, 'mse_train_mean': np.mean(mse_error_train), 'mse_train_std': np.std(mse_error_train)}

    def cross_validation(self, time_series, seeds, window_size, model_type, batch_size,epochs, learning_rate,**params):
        """
        Evaluated the cross-validation performance of the model using blocked cross validation method 
        (designed for the synthetic data; stationary time series by design)
        """
        cv = KFold(n_splits=5, shuffle=False)
        processing = DataPreprocessing(data=time_series)
        input_train, output_train = processing.splitting_into_arrays(window_size)[:2]
        fold_errors = []
        for seed in seeds:
            cv_errors = []
            for fold_ids, (train_idx, test_ids) in enumerate(cv.split(input_train)):
                # Split data according to fold indices
                X_train, y_train = input_train[train_idx], output_train[train_idx]
            X_test, y_test = input_train[test_ids], output_train[test_ids]

            X_train, y_train, X_test, y_test = [torch.FloatTensor(np.array(X_train)).unsqueeze(2),
                                                 torch.FloatTensor(np.array(y_train)).unsqueeze(1),
                                                 torch.FloatTensor(np.array(X_test)).unsqueeze(2),
                                                 torch.FloatTensor(np.array(y_test)).unsqueeze(1)]
            # Initialize the RNN model
            self.determine_seed(seed)
            model = ForecastingModel(model_type, batch_size, epochs, learning_rate, **params)

            # Train the model
            model.train(X_train, y_train)

            # Evaluate on test set
            _, test_error = model.evaluate(X_test, y_test)
            cv_errors.append(test_error)
        fold_errors.append(np.mean(cv_errors))

        # Calculate mean error across all folds
        mean_cv_error = np.mean(fold_errors)
        sd_cv_error = np.std(fold_errors)
        return mean_cv_error, sd_cv_error
    
    def train_test_data_performance_scaling(self, time_series, seeds, window_size, model_type, batch_size, epochs, learning_rate, **params):
        """
        Returns the performance metrics for the model on the train and test sets after scaling the data
        (designed for real-world data, where scaling is recommended for model stability)
        """
        scaler = MinMaxScaler(feature_range=(0, 1))
        input_train, output_train, input_test, output_test = splitting_into_arrays(time_series, window_size)
        train_data = np.concatenate([input_train[0], output_train])
        test_data = output_test
        mse_error_train = []
        mse_error_test = []
        mae_error_test = []
        nrmse_error_test = []
        mase_error_test = []
        for seed in seeds:
            torch.cuda.empty_cache()
            scaler.fit(train_data.reshape(-1, 1))
            train_data_normalized = scaler.transform(train_data.reshape(-1, 1)).flatten()
            test_data_normalized = scaler.transform(test_data.reshape(-1, 1)).flatten()
            dataset = splitting_into_arrays_train_test(train_data_normalized, test_data_normalized, window_size)
            X_train, y_train, X_test, y_test = [torch.FloatTensor(np.array(dataset[0])).unsqueeze(2),
                        torch.FloatTensor(np.array(dataset[1])).unsqueeze(1),
                        torch.FloatTensor(np.array(dataset[2])).unsqueeze(2),
                        torch.FloatTensor(np.array(dataset[3])).unsqueeze(1)]
            # Initialize the model

            self.determine_seed(seed)
            model = ForecastingModel(model_type, batch_size, epochs, learning_rate, **params)

            # Train the model
            model.train(X_train, y_train)

            # Evaluate on train set
            scaled_train_output = model.evaluate(X_train, y_train)[0]
            train_output = scaler.inverse_transform(scaled_train_output.numpy())
            train_error = np.mean((train_output - output_train)**2)
            mse_error_train.append(train_error)
            # evaluate on the test set, together with other quantities

            # 1. MSE
            scaled_test_output = model.evaluate(X_test, y_test)[0]
            test_output = scaler.inverse_transform(scaled_test_output.numpy())
            test_error = np.mean((test_output - output_test)**2)
            mse_error_test.append(test_error)

            # 2. MAE
            mae_test_error = mean_absolute_error(test_output, output_test)
            mae_error_test.append(mae_test_error)

            # 3. NRMSE
            whole_train = np.concatenate((input_train[0], output_train))
            max_train = np.max(whole_train)
            min_train = np.min(whole_train)
            nrmse = np.sqrt(test_error) / (max_train - min_train)
            nrmse_error_test.append(nrmse*100)

            # 4. MASE
            naive = self.mae_naive(whole_train)
            mean_scaled_absolute_error = mae_test_error / naive
            mase_error_test.append(mean_scaled_absolute_error)
            scaler = MinMaxScaler(feature_range=(0, 1))
        return {'MSE_train': mse_error_train, 'MSE_train_mean': np.mean(mse_error_train), 'MSE_train_std': np.std(mse_error_train),
                    'MSE_test': mse_error_test, 'MSE_test_mean': np.mean(mse_error_test), 'MSE_test_std': np.std(mse_error_test),
                    'MAE_test': mae_error_test, 'MAE_test_mean': np.mean(mae_error_test), 'MAE_test_std': np.std(mae_error_test),
                    'NRMSE_test': nrmse_error_test, 'NRMSE_test_mean': np.mean(nrmse_error_test), 'NRMSE_test_std': np.std(nrmse_error_test),
                    'MASE_test': mase_error_test, 'MASE_test_mean': np.mean(mase_error_test), 'MASE_test_std': np.std(mase_error_test)
               }    

    def time_series_split_validation(self, time_series, seeds, window_size, model_type, batch_size, epochs, learning_rate,**params):
        """
        Finds the time-series cross validation error, designed for non-stationary time series; real-world 
        time series 
        """
        cv = TimeSeriesSplit(n_splits=5)
        input_train, output_train = splitting_into_arrays(time_series, window_size)[:2]
        scaler = MinMaxScaler(feature_range=(0, 1))
        fold_errors = []
        for seed in seeds:
            cv_errors = []
            for fold_ids, (train_idx, test_ids) in enumerate(cv.split(input_train)):
                # Split data according to fold indices
                X_train, y_train = input_train[train_idx], output_train[train_idx]
                X_test, y_test = input_train[test_ids], output_train[test_ids]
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
                # Initialize the RNN model
                self.determine_seed(seed)
                model = ForecastingModel(model_type, batch_size, epochs, learning_rate, **params)

                # Train the model
                model.train(X_train, y_train)

                # Evaluate on test set
                scaled_test_output = model.evaluate(X_test, y_test_scaled)[0]
                test_output = scaler.inverse_transform(scaled_test_output.numpy())
                test_error = np.mean((test_output - y_test)**2)
                cv_errors.append(test_error)
                fold_errors.append(np.mean(cv_errors))

        # Calculate mean error across all folds
        mean_cv_error = np.mean(fold_errors)
        sd_cv_error = np.std(fold_errors)
        return fold_errors, mean_cv_error, sd_cv_error

          
""" 
# Apply the methods as below:
c1 = EvaluationMetrics()
# Example usage:
print(c1.mean_absolute_error(np.array([1, 2, 3]), np.array([1, 2, 4])))

print(c1.mae_naive(np.array([1, 2, 3, 4, 5])))

print(c1.determine_seed(42))

time_series = np.ones(14000)
window_size = 100
learning_rate= 0.0013053245393040318

params = {
            "cell_type": 'vanilla rnn',
            "hidden_size": 29,
            "num_layers": 1,
            "dropout": 0.24304257284592257,
        }

#print(c1.test_data_performance(time_series, seeds, window_size, RNN, batch_size=32, epochs=10, learning_rate=learning_rate, **params))
print(c1.train_test_data_performance_scaling(time_series, seeds, window_size, RNN, batch_size=32, epochs=10, learning_rate=learning_rate, **params))
"""