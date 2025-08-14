import pandas as pd
import os
import numpy as np


def load_data(local_path, file_name):
    """
    This function loads a CSV dataset.

    local_path: the path (given as string) of the main folder, locally
    file_name: the name of the file to load (including extension)
    """
    data_path = os.path.join(local_path, "real_world_data", file_name)

    if os.path.exists(data_path):
        dataset = pd.read_csv(data_path)  # the dataset we work with
        return dataset

    raise FileNotFoundError(f"File not found: {data_path}")


# For 'NI_hourly', iqr_coefficient = 2; for average_daily_Ttemperature: 3
def preprocess_data(name, dataset, value_column, time_column, iqr_coefficient=0):
    """
    Preprocess the dataset by sorting and removing outliers using IQR method.

    name: the name of the dataset: possible arguments are "hourly_energy", "average_temperature", "daily_price"
    dataset: the dataframe
    value_column: the name of the value column
    time_column: the name of the time column
    """

    # if necessary, sort by the time column, in an asceding order
    dataset = dataset.sort_values(time_column)
    dataset.reset_index(drop=True, inplace=True)
    if name != "daily_price":
        # remove the outliers only on the test set (to prevent potential data leakage)
        df_train = dataset.head(int(0.7 * dataset.shape[0]))
        Q1 = np.percentile(df_train[value_column], 25, method="midpoint")
        Q3 = np.percentile(df_train[value_column], 75, method="midpoint")
        IQR = Q3 - Q1
        upper = Q3 + iqr_coefficient * IQR
        lower = Q1 - iqr_coefficient * IQR
        condition_mask = (df_train[value_column] > upper) | (
            df_train[value_column] < lower
        )
        # identify the outliers on the train set using IQR method
        first_n_indices = (
            df_train[condition_mask].head(int(0.7 * df_train.shape[0])).index
        )
        # Set those rows to NaN
        dataset.loc[first_n_indices, value_column] = np.nan
        # since the only nan values are the ones done intentionally so far (it can be checked), we can use forward fill
        dataset[value_column] = dataset[value_column].fillna(method="ffill")
        dataset[value_column] = dataset[value_column].fillna(method="ffill")

    # convert the time column to datetime format
    dataset[time_column] = pd.to_datetime(dataset[time_column])
    # set the time column as the index
    dataset.set_index(time_column, inplace=True)
    dataset.sort_index(inplace=True)
    return dataset


def train_test_split(dataset):
    """
    Split the dataset into 70% train and 30% test sets.
    """
    train_size = int(dataset.shape[0] * 0.7)
    train_data = dataset.iloc[:train_size]
    test_data = dataset.iloc[train_size:]
    return train_data, test_data
