import numpy as np
from statsmodels.tsa.arima.model import ARIMA
from arch import arch_model


class ArimaModel:
    def __init__(self, ar_params, ma_params, train):
        self.ar_params = ar_params
        self.ma_params = ma_params
        self.model = None
        self.history = list(train.copy())
        self.predictions_test = []
        self.train = train

    def fit(self):
        self.model = ARIMA(self.train, order=(self.ar_params, 0, self.ma_params))
        self.model = self.model.fit()

    def predict_test(self, test):
        self.fit()
        params = self.model.params
        for t in range(len(test)):
            yhat = self.model.forecast(steps=1)[0]
            self.predictions_test.append(yhat)

            # append the true value from the test set to the history
            self.history.append(test[t])

            self.model = ARIMA(
                self.history, order=(self.ar_params, 0, self.ma_params)
            ).filter(params)
        return np.array(self.predictions_test)

    def predict_train(self):
        self.fit()
        train_predictions = self.model.fittedvalues
        return train_predictions


class ARGARCHModel:
    def __init__(self, train, **kwargs):
        self.train = train
        self.kwargs = kwargs
        self.model = None
        self.history = list(train.copy())
        self.predictions_test = []

    def fit(self):
        self.model = arch_model(self.train, mean="AR", **self.kwargs)
        self.model = self.model.fit(disp="off")

    def predict_test(self, test):
        self.fit()
        params = self.model.params

        for t in range(len(test)):
            forecast = self.model.forecast(horizon=1)
            yhat = forecast.mean.values[-1, 0]
            self.predictions_test.append(yhat)
            self.history.append(test[t])
            self.model = arch_model(self.history, mean="AR", **self.kwargs).fix(params)
        return np.array(self.predictions_test)

    def predict_train(self):
        # Fit the model if not already fitted
        if self.model is None:
            self.fit()

        # Calculate fitted mean values: original_data - residuals = fitted_means
        fitted_mean_values = self.train - self.model.resid
        return fitted_mean_values
