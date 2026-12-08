import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.api import qqplot
from helpers.figures import savefig


def extract_weekend_data_effect(simulation_history):
    returns_dictionary = {}
    price_history = list(simulation_history.values())
    price_history = np.array(price_history)
    returns_history = pct_change(price_history)
    returns_history = np.diff(np.log(price_history))
    monday_returns = []
    friday_returns = []
    returns_history = np.insert(returns_history, 0, 0)  # inserting first day as 0 to ensure it matches with
    # simulation_dict as we had no
    # return for first entry
    i = 0
    for date, price in simulation_history.items():
        returns_dictionary[date.date()] = returns_history[i]
        i += 1
    plt.figure(figsize=(8, 8))
    dates, returns = zip(*sorted(returns_dictionary.items()))
    returns = np.array(returns)
    dates = list(dates)
    sns.barplot(x=dates, y=returns)
    ax = plt.gca()
    temp = ax.xaxis.get_ticklabels()
    temp = list(set(temp) - set(temp[::5]))  # every 5th entry for x ticks
    for label in temp:
        label.set_visible(False)
    for p in ax.patches:
        x = p.get_x() + p.get_width() / 2
        if x % 5 == 0:
            friday_index = x + 4  # x % 5
            # == 0 ==> we have a monday + 4 to keep Friday annotations
            y = round(p.get_height(), 4)
            monday_returns.append(y)
            y_offset = 12
            if y < 0:
                y_offset = -y_offset
            ax.annotate(y, (x, y), ha='center', va='center', fontsize=8, xytext=(0, y_offset)
                        , textcoords="offset points")
        if x == friday_index:
            y = round(p.get_height(), 4)
            friday_returns.append(y)
            y_offset = 3
            if y < 0:
                y_offset = -y_offset
            ax.annotate(y, (x, y), ha='center', va='center', fontsize=8, xytext=(0, y_offset)
                        , textcoords="offset points")
    plt.xticks(rotation=45)
    plt.xlabel("Dates", fontsize=14)
    plt.ylabel("Return Values", fontsize=14)
    plt.title("Returns Across Simulation Days", fontsize=18)
    savefig("weekend_effect")
    print("Mean Returns of Monday: ", np.mean(monday_returns))
    print("Mean Returns of Friday: ", np.mean(friday_returns))
    monday_returns.pop(0)
    print("Correlation coefficient between M and F returns: ", np.corrcoef(monday_returns, friday_returns))
    return returns_dictionary


def pct_change(nparray):
    pct = np.zeros_like(nparray)
    pct[1:] = np.diff(nparray) / np.abs(nparray[:-1])
    return pct


def observe_fat_tails_returns_distribution(price_history, real_gme_price=False):
    log_returns_stack = np.diff(np.log(price_history))
    plt.figure(figsize=(8, 9))
    sns.histplot(log_returns_stack, kde=True, stat="density")
    returns_mean = np.mean(log_returns_stack)
    returns_std_dev = np.std(log_returns_stack)
    # normal density with the same mean and variance (previously 50 unseeded random draws)
    grid = np.linspace(log_returns_stack.min(), log_returns_stack.max(), 200)
    density = np.exp(-0.5 * ((grid - returns_mean) / returns_std_dev) ** 2) / (returns_std_dev * np.sqrt(2 * np.pi))
    plt.plot(grid, density, color="tab:orange")
    plt.legend(["Gaussian density", "Log-return distribution"], fontsize=18)
    plt.title("Returns Distribution against Gaussian Distribution", fontsize=20)
    plt.yticks(fontsize=14)
    plt.xticks(fontsize=14)
    savefig("returns_dist_against_gaussian")
    plt.show()
    plt.figure(figsize=(7, 8))
    qqplot(log_returns_stack, fit=True, line='q')
    if real_gme_price:
        title = "Quantile-Quantile plot of empirical GME returns"
        save_path = "quantile_returns_plot_real_gme.png"
    else:
        title = "Quantile-Quantile plot of simulated returns"
        save_path = "quantile_returns_plot.png"
    plt.title(title, fontsize=16)
    savefig(save_path)
    plt.show()


def plot_simulation_against_real_values(simulation_values, real_values):
    plt.figure(figsize=(8, 10))
    plt.xlabel("Trading Day", fontsize=20)
    plt.ylabel("Price", fontsize=20)
    plt.xticks(fontsize=15)
    plt.yticks(fontsize=15)
    plt.plot(simulation_values, 'r')
    plt.plot(real_values, 'g')
    plt.title("Simulated Price vs Observed price", fontsize=20)
    plt.legend(["Simulated Price", "Real Price"])
    savefig("simulated_price_against_real")
    plt.show()


def observe_volatility_clustering(price_history):
    log_returns = np.diff(np.log(price_history)) * 100  # was price changes divided by the new price
    plt.figure(figsize=(10, 10))
    plt.plot(log_returns)
    plt.xlabel("Trading Day", fontsize=20)
    plt.ylabel("Log returns (%)", fontsize=20)
    plt.title("Log returns plot", fontsize=20)
    plt.xticks(fontsize=18)
    plt.yticks(fontsize=18)
    plt.show()


def observe_autocorrelation_abs_returns(price_history, real_gme_price=False):
    # absolute log returns, as the name says (this used squared returns and called them "returns")
    returns = np.abs(np.diff(np.log(price_history)))
    plt.figure(figsize=(7, 8))
    plot_acf(returns, lags=min(68, len(returns) // 2 - 1))
    plt.ylabel("Correlation value", fontsize=18)
    if real_gme_price:
        title = "Autocorrelation of absolute returns, GME"
        save_path = "returns_autocorrelation_GME_emp.jpg"
    else:
        title = "Autocorrelation of absolute returns, simulated"
        save_path = "returns_autocorrelationp.jpg"
    plt.title(title, fontsize=20)
    plt.xlabel("Lag", fontsize=18)
    savefig(save_path)
    plt.show()


def observe_antileverage_effect(price_history):
    """
    Anti-leverage effect is simply the opposite of the leverage effect (prices fall as volatility rises)
    and has been defined in "Does the short-squeeze lead to market abnormality and antileverage effect?"
    :param price_history:
    :return:
    """
    returns = np.diff(np.log(price_history))
    volatility_list = []
    window_length = 5
    for timestep in range(len(price_history)):
        sub_price_history = price_history[timestep: timestep + window_length]
        mean_i = np.mean(sub_price_history)
        vol_i = (np.sum((sub_price_history - mean_i) ** 2) / len(sub_price_history)) ** 0.5
        volatility_list.append(vol_i)
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.plot(returns, 'g-', label="Returns")
    ax.set_xlabel("Trading Day", fontsize=19)
    ax.set_ylabel("Log Returns", fontsize=19)
    ax.yaxis.set_tick_params(labelsize=15)
    ax.xaxis.set_tick_params(labelsize=15)
    ax2 = ax.twinx()
    ax2.plot(volatility_list, 'r-', label="Volatility")
    ax2.set_ylabel("Volatility", fontsize=19)
    ax2.yaxis.set_tick_params(labelsize=15)

    handles, labels = [], []
    for ax in fig.axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            handles.append(h)
            labels.append(l)
    plt.legend(handles, labels, fontsize=19)
    plt.title("Observing the anti-leverage effect in the simulation", fontsize=20)
    plt.tight_layout()
    savefig("anti_leverage_effect")
    plt.show()


def average_price_history(simulated_prices):
    prices_as_arrays = [np.array(x) for x in simulated_prices]
    average_price_values = [np.mean(k) for k in zip(*prices_as_arrays)]
    return average_price_values
