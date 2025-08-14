import matplotlib.pyplot as plt
import numpy as np
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
import seaborn as sns
import autorank


# simple time series plot
def plot_time_series(data, title="Time Series Data"):
    """
    Simple visualization for the raw time series
    
    data: time series
    """
    plt.figure(figsize=(10, 5))
    plt.plot(data, linewidth=1)
    plt.title(title)
    plt.xlabel('Date')
    plt.ylabel('Value')
    plt.grid(True)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()



# boxplots for error distribution

def plot_error_distribution(models_performances, process_labels, true_model_performance, title):
    """
    Boxplots for many processes, in the same plot, seperated by the processes

    models_performances: list containing lists, such as each contained list will contain the results for one process, for all the models 
              (in the order: Vanilla RNN, LSTM, TCN , Transformer)

    process_labels: list of the processes' names

    true_model_performance: list of the true model performance values for each process

    """
    model_colors = ['yellow', 'red', 'blue', 'brown']
    model_labels = ['Vanilla RNN', 'LSTM', 'TCN', 'Transformer']
    fig, axes = plt.subplots(1, len(models_performances), figsize=(15, 5), sharey=True)
    fig.suptitle(title, fontsize=16, fontweight='bold')

    for i, dataset_data in enumerate(models_performances):
    # Add patch_artist=True to enable coloring
        bp = axes[i].boxplot(dataset_data, labels=model_labels, patch_artist=True, showfliers=False)
    
        # Apply consistent colors to each model
        for j, (patch, color) in enumerate(zip(bp['boxes'], model_colors)):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)  # Add some transparency
    

        for j, (data, color) in enumerate(zip(dataset_data, model_colors)):
            # Add some jitter to x-coordinates so points don't overlap
            x_jitter = np.random.normal(j + 1, 0.05, len(data))  # j+1 because boxplot positions start at 1
            axes[i].scatter(x_jitter, data, alpha=0.6, s=20, color=color, edgecolors='black', linewidth=0.5)

    # Add horizontal line for true model training error
        axes[i].axhline(y=true_model_performance[i], color='black', linestyle='--', 
                    linewidth=2, label='True Model Error')
    
        axes[i].set_title(process_labels[i])
        axes[i].tick_params(axis='x', rotation=45)
    
        #Add light grid lines (both horizontal and vertical)
        axes[i].grid(True, linestyle='-', alpha=0.3, color='gray', linewidth=0.5)
        axes[i].set_axisbelow(True)  # Put grid behind the plot elements

        # Add y-label only to the first subplot
        if i == 0:
            axes[i].set_ylabel('MSE')

    handles = [plt.Rectangle((0,0),1,1, facecolor=color, alpha=0.7) for color in model_colors]
    # Add the horizontal line to the legend
    handles.append(plt.Line2D([0], [0], color='black', linestyle='--', linewidth=2))
    labels = model_labels + ['True model train error']

    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, -0.1), ncol=5)

    plt.tight_layout()
    #plt.savefig('data_performance.png', dpi=300, bbox_inches='tight')
    plt.show()


# acf, pacf plots
def plot_acf_pacf(data):
    """
    Plots the autocorrelation function + partial autocorrelation function of the time series

    data: time series 
    """
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))

    # Plot ACF
    plot_acf(data, lags=100, alpha=0.05, ax=axes[0])
    axes[0].set_title('Autocorrelation Function')

    # Plot PACF
    plot_pacf(data, lags=100, alpha=0.05, method='ywm', ax=axes[1])
    axes[1].set_title('Partial Autocorrelation Function (Hourly energy consumption)')

    plt.tight_layout()
    #plt.savefig('acf_pacf_dataset.png', dpi=300, bbox_inches='tight')
    plt.show()
    
# coefficient of variation plots

def cv_plot(processes, vanilla_rnn_results, lstm_results, tcn_results, transformer_results):
    # the lists vanilla_rnn_results, lstm_results, tcn_results, transformer_results should contain the coefficient of variation value
    plt.plot(processes, vanilla_rnn_results, marker='o', label='Vanilla RNN')
    plt.plot(processes, lstm_results, marker='o', label='LSTM')
    plt.plot(processes, tcn_results, marker='o', label='TCN')
    plt.plot(processes, transformer_results, marker='o', label='Transformer')
    plt.ylabel('CV (coefficient of variation)')
    plt.xlabel('Time series process')
    plt.xticks(rotation=45)  # Rotate x-axis labels
    plt.legend()
    plt.tight_layout()
    plt.show()


# CD plots, average ranks plots
def ranked_data(df):
    """"
    ranks the performance of each model on each specific series

    df: dataframe which has 3 columns (series, model, mse_test)

    returns a dataframe which assignes each (model, process) pair to its rank (from 1: best to 5:worst)
    """
    df['rank'] = df.groupby('series')['mse_test'].rank(method = 'min', ascending = True)
    return df

def line_rank_plot(df_arma, df_arch):
    """
    Produces a plot which show the average ranks for each model, on each group (ARMA, AR-GARCH)

    df_arma: dataframe containing ARMA model results
    df_arch: dataframe containing AR-ARCH/GARCH model results
    """
    df_arma = ranked_data(df_arma)
    df_arch = ranked_data(df_arch)
    avg_ranks_arma = df_arma.groupby('model')['rank'].mean().sort_values()
    avg_ranks_arch = df_arch.groupby('model')['rank'].mean().sort_values()
    custom_order = ['True model','Vanilla RNN', 'LSTM', 'TCN', 'Transformer']
    avg_ranks_arma = avg_ranks_arma.reindex(custom_order)
    avg_ranks_arch = avg_ranks_arch.reindex(custom_order)

    sns.pointplot(x = avg_ranks_arma.index, y = avg_ranks_arma.values, color = 'blue', label = 'ARMA')
    sns.pointplot(x = avg_ranks_arch.index, y = avg_ranks_arch.values, color = 'orange', label = 'AR-ARCH/GARCH')
    plt.ylabel('Average Rank (Lower is better)')
    plt.xlabel('Model')
    plt.title('Model Comparison: Average Ranks Across Series')
    plt.xticks(rotation=45)
    plt.tight_layout()
    #plt.savefig('model_comparison_ranks.png', dpi=300, bbox_inches='tight')
    plt.show()


def cd_diagram(df, title):
    """
    This function takes as input the raw dataset and produces the
    corresponding CD diagram.

    df: dataset (same format as under the function ranked_data)
    title: title on the plot, specific to the group data

    """
    df = ranked_data(df)
    rank_df = df.pivot(index = 'series', columns ='model', values = 'rank')

    result = autorank.autorank(rank_df, order='ascending')
    autorank.plot_stats(result, allow_insignificant=False)

    plt.title(title)
    #plt.savefig('cd_diagram.png', dpi=300, bbox_inches='tight')
    plt.show()

""" 
import numpy as np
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
cd_diagram(df, 'hey')
ranked_data(df)

ar1_vanilla_rnn_train = [1.0058804750442505, 1.0059006214141846, 1.0050328969955444, 1.005946159362793, 1.0054144859313965, 1.0057461261749268, 
                         1.0054185390472412, 1.0057424306869507, 1.0057520866394043, 1.0059446096420288]

ar1_lstm_train = [1.0062156915664673, 1.006258487701416, 1.006222128868103, 1.006223440170288, 1.006216287612915, 
                  1.0062596797943115, 1.0062276124954224, 1.0062516927719116, 1.0063179731369019, 1.0062801837921143]

ar1_tcn_train = [1.0079292058944702, 1.0077219009399414, 1.006670594215393, 1.0080021619796753, 
                 1.0093364715576172, 1.0097837448120117, 1.0072004795074463, 1.009595513343811, 1.0082175731658936, 1.0071158409118652]

ar1_transformer_train = [1.0058846473693848, 1.0072638988494873, 1.0062730312347412, 1.0080097913742065, 1.00783109664917, 
                         1.0075876712799072, 1.00669527053833, 1.0061067342758179, 1.0055502653121948, 1.0066767930984497]


ar3_vanilla_rnn_train = [1.0097671747207642, 1.0088173151016235, 1.0099408626556396, 1.0093525648117065, 
                         1.0083733797073364, 1.010494589805603, 1.0096728801727295, 1.0092313289642334, 1.008738398551941, 1.0091814994812012]

ar3_lstm_train = [1.006470799446106, 1.0065290927886963, 1.0065394639968872, 1.0069891214370728, 1.0067603588104248, 
                  1.0063202381134033, 1.0065202713012695, 1.0066146850585938, 1.006339192390442, 1.0064983367919922]

ar3_tcn_train = [1.108597755432129, 1.1908628940582275, 1.081779956817627, 1.0681873559951782, 1.058872103691101, 
                 1.0520793199539185, 1.183812141418457, 1.097543478012085, 1.1070060729980469, 1.0889884233474731]

ar3_transformer_train = [1.0157346725463867, 1.0150365829467773, 1.014587163925171, 1.0137598514556885, 1.0139892101287842, 
                         1.0155017375946045, 1.0145522356033325, 1.011367678642273, 1.0142805576324463, 1.0107063055038452]


ar7_vanilla_rnn_train = [1.0006005764007568, 1.0024241209030151, 1.0014115571975708, 0.9983368515968323, 0.9989804625511169, 0.9971446990966797, 
                         0.9996216297149658, 1.0002814531326294, 1.0011851787567139, 1.0005894899368286]

ar7_lstm_train = [1.005977988243103, 1.0063260793685913, 1.0052608251571655, 1.0053790807724, 1.0053088665008545, 1.0051369667053223, 
                  1.0053082704544067, 1.005289077758789, 1.005529522895813, 1.0054444074630737]

ar7_tcn_train = [1.2468189001083374, 1.2623182535171509, 1.2483057975769043, 1.3001891374588013, 1.3875566720962524,
                  1.2511059045791626, 1.2959226369857788, 1.1967862844467163, 1.2400625944137573, 1.4935619831085205]

ar7_transformer_train = [1.032022476196289, 1.0287834405899048, 1.0518862009048462, 1.0220911502838135, 1.0282268524169922, 
                         1.0321379899978638, 1.0284157991409302, 1.0275853872299194, 1.0523525476455688, 1.0323739051818848]

all_data = [
    [ ar1_vanilla_rnn_train, ar1_lstm_train, ar1_tcn_train, ar1_transformer_train],      # Dataset AR(1)
    [ar3_vanilla_rnn_train, ar3_lstm_train, ar3_tcn_train, ar3_transformer_train],      # Dataset 2
    [ar7_vanilla_rnn_train, ar7_lstm_train, ar7_tcn_train, ar7_transformer_train]       # Dataset 3
]

models_performances = all_data
process_labels = ['AR(1)', 'AR(3)', 'AR(7)']
true_model_performance = [1.0064838499359394, 1.0063127364313433, 1.006294307879543]
title = 'ar(1)'



plot_error_distribution(models_performances, process_labels, true_model_performance, title)
"""