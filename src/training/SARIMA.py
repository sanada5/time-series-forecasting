from statsmodels.tsa.statespace.sarimax import SARIMAX
import numpy as np


class SAARIMAModel:
    def __init__(self, order, seasonal_order, train):
        self.order = order
        self.seasonal_order = seasonal_order
        self.train = train
        self.history = list(train.copy())
        self.predictions_test = []

    def fit(self):
        self.model = SARIMAX(
            self.train, order=self.order, seasonal_order=self.seasonal_order
        )
        self.model = self.model.fit(disp=False)

    def predict_test(self, test):
        self.fit()
        params = self.model.params
        for t in range(len(test)):
            yhat = self.model.forecast(steps=1)[0]
            self.predictions_test.append(yhat)

            # append the true value from the test set to the history
            self.history.append(test[t])

            self.model = SARIMAX(
                self.history, order=self.order, seasonal_order=self.seasonal_order
            ).filter(params)
        return np.array(self.predictions_test)

    def predict_train(self):
        self.fit()
        train_predictions = self.model.fittedvalues
        return train_predictions
