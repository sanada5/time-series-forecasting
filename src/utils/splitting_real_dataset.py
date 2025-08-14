import numpy as np

def splitting_into_arrays(data, window_size):
  train_size = int(data.shape[0]*0.7)
  data = np.array(data)
  train_data = data[:train_size]
  test_data = data[train_size:]
  train_input, train_output, test_input, test_output = [], [], [], []
  for i in range(train_size - window_size):
    train_input.append(data[i:i + window_size])
    train_output.append(data[i + window_size])
  for i in range(train_size - window_size, data.shape[0] - window_size):
    test_input.append(data[i:i + window_size])
    test_output.append(data[i + window_size])
  return [np.array(train_input),
              np.array(train_output),
              np.array(test_input),
              np.array(test_output)]


def splitting_into_arrays_train_test(train, test, window_size):
  train_input, train_output, test_input, test_output = [], [], [], []
  train_size = len(train)
  test_size = len(test)
  data = np.concatenate([train, test])
  for i in range(train_size - window_size):
    train_input.append(data[i:i + window_size])
    train_output.append(data[i + window_size])
  for i in range(train_size - window_size, train_size + test_size - window_size):
    test_input.append(data[i:i + window_size])
    test_output.append(data[i + window_size])
  return [np.array(train_input),
          np.array(train_output),
          np.array(test_input),
          np.array(test_output)]