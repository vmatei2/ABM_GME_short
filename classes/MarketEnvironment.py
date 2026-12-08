import datetime
import logging

import matplotlib.pyplot as plt
import numpy as np

logger = logging.getLogger(__name__)


class MarketEnvironment:
    """
    Artificial market environment where prices are getting updated according to agent excess demand
    Volume calculated through select_participating_agents
    date is tracked, market gets closed at the weekend
    """
    def __init__(self, initial_price, name, price_history, start_date, rng=None, price_impact=1.09,
                 participation_scaler=1.5, participation_noise=0.012):
        self.rng = rng if rng is not None else np.random.default_rng()
        self.participation_scaler = participation_scaler
        self.participation_noise = participation_noise
        self.name = name
        self.initial_price = initial_price
        self.current_price = initial_price
        self.excess_demand = {}
        self.tau = price_impact  # price impact of normalised excess demand
        self.price_history = price_history
        self.simulation_history = {}
        self.date = start_date

    def update_market(self, retail_traders, institutional_investors):
        self.price_history.append(self.current_price)
        demand_from_retail, demand_from_hf = self.update_excess_demand(retail_traders, institutional_investors)
        updated_price = self.current_price + self.tau * self.excess_demand
        if updated_price < 0:
            updated_price = self.rng.uniform(0, 0.05)
        self.current_price = updated_price
        # if new_date.weekday() == 5:  # this means that it is a Friday
        #     new_date = new_date + datetime.timedelta(days=2)
        logger.debug("Updated price: %s", self.current_price)
        self.update_simulation_history()
        self.update_day()
        return demand_from_retail, demand_from_hf

    def record_price(self, new_price):
        """Ledger market: the price is computed from executed order flow elsewhere; keep the same bookkeeping as
        update_market (history of the previous price, simulation history, calendar)."""
        self.price_history.append(self.current_price)
        self.current_price = new_price
        self.update_simulation_history()
        self.update_day()

    def update_day(self):
        self.date = self.date + datetime.timedelta(days=1)

    def update_simulation_history(self):
        self.simulation_history[self.date] = self.current_price

    def plot_price_history(self, title):
        """
        Function to observe the price evolution
        :return:
        """
        plt.figure(figsize=(10, 10))
        #  plt.plot(self.simulation_history.keys(), self.simulation_history.values(), 'r')
        plt.plot([i for i in range(len(self.simulation_history.keys()))], self.simulation_history.values(), 'r')
        plt.xlabel("Day", fontsize=15)
        plt.ylabel("Price", fontsize=15)
        plt.title(title, fontsize=19)
        plt.xticks(fontsize=14)
        plt.yticks(fontsize=14)
        plt.show()


    def select_participating_agents(self, average_commitment_value, retail_agents):
        """
        Selecting participating agents, based on volume calculation taking into account the average commitment value across the network
        :return:
        """
        probabilities_dict = {}
        all_agent_probabilities = self.rng.uniform(0, 1, len(retail_agents))  # array of probabilities for each agent
        i = 0
        for id, agent in retail_agents.items():
            probabilities_dict[id] = all_agent_probabilities[i]
            i += 1
        commitment_scaler = self.participation_scaler
        noise_term = self.participation_noise
        threshold = average_commitment_value * commitment_scaler + noise_term
        # the line below loops over all probabilities and selects the ids of agents simply based on the thresholdf
        participating_agent_ids = [id for id, value in probabilities_dict.items() if value < threshold]
        particpating_agents = {}
        for id in participating_agent_ids:
            particpating_agents[id] = retail_agents[id]

        return particpating_agents

    def update_excess_demand(self, retail_traders, institutional_investors):
        """
        Updating the excess demand coming from retail trader and institutional investors
        :return:
        """
        demand_from_retail = 0
        demand_from_hf = 0
        for id, retail_trader in retail_traders.items():
            demand_from_retail += retail_trader.demand
        for id, hedge_fund in institutional_investors.items():
            demand_from_hf += hedge_fund.demand
        number_of_agents = len(retail_traders) + len(institutional_investors)
        normalized_excess_demand = (demand_from_retail + demand_from_hf) / number_of_agents
        self.excess_demand = normalized_excess_demand
        logger.debug("Market excess demand: %s", self.excess_demand)
        return demand_from_retail, demand_from_hf
