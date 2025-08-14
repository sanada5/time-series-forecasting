# Augmented-Dickey test
from statsmodels.tsa.stattools import adfuller
from scipy.stats import friedmanchisquare
import scikit_posthocs as sp
#import sys
#import os
#sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from visualization_results import ranked_data

def adf_test(time_series):
    """
    time_series: the data which is tested for stationarity
    """
    adf_result = adfuller(time_series)

    print(f"ADF Statistic: {adf_result[0]:.4f}")
    print(f"p-value: {adf_result[1]:.4f}")
    print("Critical Values:")
    for key, value in adf_result[4].items():
        print(f"   {key}: {value:.4f}")
    
    # Interpret the result
    if adf_result[1] <= 0.05:
        return "Conclusion: The series is stationary (reject the null hypothesis)"
    else:
        return "Conclusion: The series is non-stationary (fail to reject the null hypothesis)"


# Friedman test

def friedman_test(dataset):
    """
    dataset: dataframe which has 3 columns (series, model, mse_test)

    return: Friedman test result
    """
    dataset = ranked_data(dataset)
    ranked_dataset = dataset.pivot(index='series', columns='model', values='rank')
    friedman_results = friedmanchisquare(*[ranked_dataset[model] for model in ranked_dataset.columns])
    return friedman_results


    
# Nemenyi post hoc
def nemenyi_post_hoc(dataset):
    """
    dataset: dataframe which has 3 columns (series, model, mse_test)

    return: Nemenyi post hoc test result
    """
    dataset = ranked_data(dataset)
    ranked_dataset = dataset.pivot(index='series', columns='model', values='rank')
    nemenyi_results = sp.posthoc_nemenyi_friedman(ranked_dataset.values)
    return nemenyi_results



""" 
import numpy as np
series = np.arange(10000)
print(adf_test(series))

series_names = ['TS001', 'TS002', 'TS003', 'TS004', 'TS005'] * 4  # 5 series, 4 models each
models = ['LSTM', 'GRU', 'RNN', 'Transformer'] * 5  # 4 models for each series
mse_values = np.random.uniform(0.01, 0.5, 20)  # Random MSE values between 0.01 and 0.5
import pandas as pd
# Create DataFrame
df = pd.DataFrame({
    'series': series_names,
    'model': models,
    'mse_test': mse_values
})


print(nemenyi_post_hoc(df))

"""