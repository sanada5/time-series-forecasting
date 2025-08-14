import numpy as np
from statsmodels.tsa.arima_process import arma_generate_sample


class DataGenerator:
    """
    This class consists of two methods: one for generating ARMA data and the other for splitting the data into training and testing sets.
    """

    def __init__(self, *args, process: str, n_samples=14000, seed=42, **kwargs):
        self.args = (
            args  # arguments for the mean function, expressed in the form of a tuple
        )
        self.kwargs = kwargs  # arguments for the volatility, expressed in the form of a dictionary
        self.n_samples = n_samples
        self.process = process
        self.seed = seed
        # self.train_size = 100
        # self.test_size = 40
        self.data = self.data_from_process()
        # self.train_data = self.data[:self.train_size]
        # self.test_data = self.data[self.train_size:]

    def data_from_process(self):
        if self.process == "ARMA":
            return self.generate_arma()
        else:
            return self.generate_ar_garch()

    def generate_arma(self):
        """
        Generate ARMA data using the specified AR and MA parameters.
        """
        np.random.seed(self.seed)
        data = arma_generate_sample(
            ar=self.args[0], ma=self.args[1], nsample=self.n_samples
        )
        return data.tolist()

    # def generate_ar_garch(*params, s, k, p, n=1000, seed = 42):
    def initial_variance(self, *params):
        return params[0] / (1 - np.sum(params[1:]))

    def generate_ar_garch(self):
        """
        AR(p)-GARCH(s,k) process simulation

        params: [omega, alpha_s, ..., alpha_1, beta_k, ..., beta_1, phi_p, ..., phi_1]
        s: GARCH order for sigmas
        k: GARCH order for errors
        p: AR order
        n: number of observations
        """
        # Initialize series
        s = self.kwargs["s"]
        k = self.kwargs["k"]
        p = self.kwargs["p"]
        #      s, k, p = kwargs.get('s'), kwargs.get('k'), kwargs.get('p')
        starting_point = max(s, k, p)
        sigma = starting_point * [
            np.sqrt(self.initial_variance(*self.args[: s + k + 1]))
        ]
        Y_t = starting_point * [0]
        np.random.seed(self.seed)  # For reproducibility
        epsilon = np.random.standard_normal(size=self.n_samples)
        error_terms = list(sigma[0] * epsilon[:starting_point])

        variance_t = [sig**2 for sig in sigma]
        for i in range(starting_point, self.n_samples):
            # Calculate conditional variance
            if s > 0:
                garch_sigma = np.sum(
                    np.multiply(self.args[1 : s + 1], [x**2 for x in sigma[-s:]])
                )
            else:
                garch_sigma = 0
            garch_error = np.sum(
                np.multiply(
                    self.args[s + 1 : s + k + 1], [x**2 for x in error_terms[-k:]]
                )
            )
            # the first such value is variance at time s+1
            variance = self.args[0] + garch_sigma + garch_error
            sigma.append(np.sqrt(variance))
            # Update sigma and errors

            error_next = sigma[-1] * epsilon[i]
            error_terms.append(error_next)

            # Calculate AR component
            ar_component = np.sum(np.multiply(self.args[s + k + 1 :], Y_t[-p:]))
            Y = ar_component + error_next
            Y_t.append(float(Y))  # Convert to float to avoid dimension issues

            variance_t.append(variance)

        return [Y_t, error_terms, variance_t]


#      return np.array(Y_t)

"""
class DataGenerator:
    
    #Generates synthetic time series data from ARMA and AR-GARCH processes.
    
    def __init__(self, *args, process: str, n_samples = 14000, seed = 42, **kwargs):
        self.args = args #arguments for the mean function, expressed in the form of a tuple
        self.kwargs = kwargs #arguments for the volatility, expressed in the form of a dictionary
        self.n_samples = n_samples
        self.process = process
        self.seed = seed
        self.data = self.data_from_process()
    def data_from_process(self):
        if self.process == 'ARMA':
          return self.generate_arma()
        else:
          return self.generate_ar_garch()
    def generate_arma(self):
        
        #Generate ARMA data using the specified AR and MA parameters.
        np.random.seed(self.seed)
        data = arma_generate_sample(ar = self.args[0], ma = self.args[1], nsample = self.n_samples)
        return data
    def initial_variance(self, *params):
        return params[0]/(1-np.sum(params[1:]))

    def generate_ar_garch(self):
        
        #AR(p)-GARCH(s,k) process simulation

        #params: [omega, alpha_s, ..., alpha_1, beta_k, ..., beta_1, phi_p, ..., phi_1]
        #s: GARCH order for sigmas
        #k: GARCH order for errors
        #p: AR order
        #n: number of observations
        
        # Initialize series
        s = self.kwargs['s']
        k = self.kwargs['k']
        p = self.kwargs['p']
        starting_point = max(s, k, p)
        sigma = starting_point*[np.sqrt(self.initial_variance(*self.args[:s+k+1]))]
        Y_t = starting_point*[0]
        np.random.seed(self.seed)  # For reproducibility
        epsilon = np.random.standard_normal(size=self.n_samples)
        error_terms = list(sigma[0] * epsilon[:starting_point])

        for i in range(starting_point, self.n_samples):
          # Calculate conditional variance
          if s > 0:
            garch_sigma = np.sum(np.multiply(self.args[1:s+1], [x**2 for x in sigma[-s:]]))
          else:
            garch_sigma = 0
          garch_error = np.sum(np.multiply(self.args[s+1:s+k+1], [x**2 for x in error_terms[-k:]]))
          # the first such value is variance at time s+1
          variance = self.args[0] + garch_sigma + garch_error
          sigma.append(np.sqrt(variance))
          # Update sigma and errors

          error_next = sigma[-1] * epsilon[i]
          error_terms.append(error_next)

          # Calculate AR component
          ar_component = np.sum(np.multiply(self.args[s+k+1:], Y_t[-p:]))
          Y = ar_component + error_next
          Y_t.append(float(Y))  # Convert to float to avoid dimension issues

        return np.array(Y_t)

"""
