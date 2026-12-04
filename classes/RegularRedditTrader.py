from classes.RedditInvestorTypes import RedditInvestorTypes
from classes.RedditTrader import RedditTrader
import numpy as np
from helpers.calculations_helpers import probably


class RegularRedditTrader(RedditTrader):
    """
    Child class of "RedditTradder" parent class implementing the behaviour of such agents in the market and inheriting the common properties of the reddit trader
    """

    def __init__(self, id, neighbours_ids, commitment, investor_type=None, commitment_scaler=None, d=None, rng=None):
        # all randomness goes through one shared numpy Generator so a run is reproducible from its seed
        self.rng = rng if rng is not None else np.random.default_rng()
        demand = 0  # an agent's initial demand
        commitment = self.rng.uniform(commitment[0], commitment[1])  # if we pass in the commitment, we want to
        # randomly choose from lower/upper band
        if d is not None:
            self.d = 0.3
        else:
            self.d = 0  # random.uniform(0.3, 0.6)  # threshold for difference in commitment to be too high - or
            # confidence
        # interval value - random choice rather than set values as all agents will be slightly different,
        # hence we want thought processes to be heterogeneous
        self.b = self.rng.uniform(-1, 1)  # gives the strength of the force calculated as simply (
        # current price - moving_average)
        self.expected_price = 0
        self.commitment_scaler = commitment_scaler
        self.has_closed_position = False  # variable to replicate how, after commitment going down, if the agent sells
        # then he is completely out
        self.demand_history = []
        self.bought_option = False
        self.has_trading_been_halted = False
        self.post_halting_decisions = {}
        self.post_halting_decisions['over 0.5 commitment'] = 0
        self.post_halting_decisions['long-term'] = 0
        self.post_halting_decisions['short-term-price-go-up'] = 0
        self.fundamental_price = 10  # used to be random.uniform, however fixating to see difference, remove unnecessary complexity
        super().__init__(id, neighbours_ids, demand, commitment, investor_type)

    def update_commitment(self, agents, miu):
        """
        Function to update the commitment of a regular reddit trader in the network

        In the Deffuant Model, the agent updated his opinion simply based on the opinion of another randomly picked agent

        This does not replicate well what was observed in real-life, and we will calculate the average commitment of
        an agent's neighbours and compare that to the d value - makes more sense as our agents will base their
        commitment updates on what is happening in the total surrounding environment, not just one randomly chosen
        neighbour

        :param agents: retail trading agents
        :param d: the threshold where the difference in
        commitment is too high for this agent to update its own commitment (confidence level)
        :param miu: scaling
        parameter :return:
        """
        neighbour_choice_id = self.neighbours_ids[self.rng.integers(len(self.neighbours_ids))]  # randomly pick one neighbour for the interaction
        neighbour = agents[neighbour_choice_id]
        neighbour_commitment_value = 0
        # if probably(0.001): # with a 10% probability, each agent randomly decreases his commitment to 0.2 and exits the function
        #     self.commitment = 0.2
        #     return
        for id in self.neighbours_ids:
            neighbour_commitment_value += agents[id].commitment
        average_neighbour_commitment = neighbour_commitment_value / len(self.neighbours_ids)
        if neighbour.commitment - self.commitment >= self.d:
            # this happens in the case when the difference in commitment between the agent and its neighbours is too
            # big - therefore we do not update opinion at this time point
            pass
        else:

            # otherwise, let's update this agent's opinion (being influenced)
            updated_commitment = self.commitment + miu * (average_neighbour_commitment - self.commitment)
            if neighbour.investor_type == RedditInvestorTypes.FANATICAL:
                # fanatical / influential traders do not update their opinion
                pass
            else:
                # pass
                neighbour.commitment = neighbour.commitment + miu * (self.commitment - neighbour.commitment)
            neighbour.commitment = min(neighbour.commitment, 1)
            updated_commitment = updated_commitment * 0.995  # multiply commitment by a small factor so it decreases exponentially in the scenario with no influencers
            self.commitment = min(updated_commitment, 1)

    def act_if_trading_halted(self, current_price, price_history, white_noise):
        if self.has_trading_been_halted:
            if self.commitment > 0.5:  # 0.3 / 0.4
                self.demand = self.commitment_scaler * self.commitment
            else:
                self.decision_based_on_personal_strategy(current_price, price_history, white_noise)

        if not self.has_trading_been_halted:
            # if 0.5 as multiplier, then we halfen the demand
            current_demand = 0  # 0.05 * self.demand  # self.demand / (1 / 0.5 * self.commitment)  # demand becomes a function of the agent's current
            # commitmemnt
            self.demand = -current_demand
            self.has_trading_been_halted = True

    def decision_based_on_personal_strategy(self, current_price, price_history, white_noise):
        if self.investor_type == RedditInvestorTypes.RATIONAL_SHORT_TERM:
            expected_price = self.compute_price_expectation_chartist(current_price, price_history, white_noise)
            if expected_price > current_price:
                self.demand += self.commitment_scaler * self.commitment
            else:
                self.demand -= self.commitment_scaler * self.commitment
        elif self.investor_type == RedditInvestorTypes.LONGTERM:
            expected_price = self.compute_price_expectation_fundamentalist(current_price, price_history,
                                                                           white_noise)  # introduce fundamentalist pricing formula calculation here
            if expected_price < current_price:
                self.demand -= self.commitment * self.commitment_scaler
            elif expected_price > current_price:
                self.demand += self.commitment * self.commitment_scaler

    def make_decision(self, average_network_commitment, current_price, price_history, white_noise, trading_halted):

        if trading_halted:
            self.act_if_trading_halted(current_price, price_history, white_noise)
            return
        if self.bought_option:  # not doing anything if we have bought an option already
            return
        if self.commitment > 0.6 and average_network_commitment > 0.55:
            self.demand = 100 * self.commitment  # buys options
            self.bought_option = True
            return
        elif self.commitment > 0.5:
            self.demand = self.commitment_scaler * self.commitment  # slightly committed, still considers technical analysis
        elif self.commitment < 0.5:
            self.decision_based_on_personal_strategy(current_price, price_history, white_noise)
        if self.demand != 0:
            self.demand_history.append(self.demand)

    def compute_price_expectation_chartist(self, current_price, price_history, white_noise):
        """
        Insipred from - minimal agent based model for financial markets

        Chartists agents detect a trend through looking at the distance between the price and its smoothed profile (
        given by moving average in this case) :param current_price: :param current_trading_day: :param price_history:
        :param white_noise: :return:
        """
        # below if statement considers whether the agent is simply looking for a quick profit, get in-get out or
        # believe in GME
        rolling_average_window_length = 5
        rolling_average = self.compute_rolling_average(price_history, rolling_average_window_length)
        expected_price = current_price + self.b * (current_price - rolling_average) + white_noise
        self.expected_price = expected_price
        return expected_price

    def compute_rolling_average(self, price_history, rolling_average_window_length):
        total_prices = 0
        price_history = price_history[-rolling_average_window_length:]
        for i in range(rolling_average_window_length):
            total_prices += price_history[i]
        rolling_average = total_prices / rolling_average_window_length
        return rolling_average

    def compute_price_expectation_fundamentalist(self, current_price, price_history, white_noise):
        """
        Inspired from - mininal agent based model for financial markets

        Long-term view agents are modelled through a stochastic equation written in terms of a random walk

        :param current_price:
        :param price_history:
        :param white_noise:
        :return:
        """
        expected_price = current_price + abs(self.b) * (self.fundamental_price - current_price) + white_noise
        return expected_price
