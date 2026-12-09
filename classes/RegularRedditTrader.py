from classes.RedditInvestorTypes import RedditInvestorTypes
from classes.RedditTrader import RedditTrader
import numpy as np
from classes.SimulationConfig import SimulationConfig


class RegularRedditTrader(RedditTrader):
    """
    Child class of "RedditTradder" parent class implementing the behaviour of such agents in the market and inheriting the common properties of the reddit trader
    """

    def __init__(self, id, neighbours_ids, commitment, investor_type=None, commitment_scaler=None, d=None, rng=None,
                 params=None):
        # all randomness goes through one shared numpy Generator so a run is reproducible from its seed
        self.rng = rng if rng is not None else np.random.default_rng()
        self.params = params if params is not None else SimulationConfig()  # behavioural constants
        demand = 0  # an agent's initial demand
        commitment = self.rng.uniform(commitment[0], commitment[1])  # if we pass in the commitment, we want to
        # randomly choose from lower/upper band
        # bounded-confidence threshold (gamma): interaction is skipped when the commitment gap reaches it. The thesis
        # sampled it per agent from U[0.1, 0.3]; since Jan 2023 it is one value for everyone (config.confidence_threshold)
        self.d = d if d is not None else 0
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
        self.fundamental_price = self.params.retail_fundamental_price  # U[10, 50] in the thesis, fixed since Jan 2023
        # own commitment needed to go all in; the simulation spreads it across traders when all_in_threshold_spread > 0
        self.all_in_threshold = self.params.option_commitment_threshold
        super().__init__(id, neighbours_ids, demand, commitment, investor_type)

    def update_commitment(self, agents, miu, field=None, population=None):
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
        parameter
        :param field: mean-field baseline (network_model = "mean_field"): the crowd's average commitment, used in place
        of the neighbourhood average; the interaction partner is then a random trader from `population` (ids)
        :return:
        """
        p = self.params
        if field is None and not self.neighbours_ids:
            return  # isolated node (possible in an Erdos-Renyi graph): nobody to talk to
        if field is None:
            neighbour_choice_id = self.neighbours_ids[self.rng.integers(len(self.neighbours_ids))]  # randomly pick one neighbour for the interaction
        else:
            neighbour_choice_id = population[self.rng.integers(len(population))]
        neighbour = agents[neighbour_choice_id]
        if p.reset_probability > 0 and self.rng.random() < p.reset_probability:
            # spontaneous loss of belief (Apr 2023); off by default, superseded by commitment_decay
            self.commitment = p.reset_value
            return
        if field is None:
            neighbour_commitment_value = 0
            for id in self.neighbours_ids:
                neighbour_commitment_value += agents[id].commitment
            average_neighbour_commitment = neighbour_commitment_value / len(self.neighbours_ids)
        else:
            average_neighbour_commitment = field
        gap = neighbour.commitment - self.commitment
        if p.confidence_rule == "symmetric":
            gap = abs(gap)
        if gap >= self.d:
            # the difference in commitment with the chosen neighbour is too big: no update at this time point
            return
        if p.opinion_rule == "dissertation":
            # 2022 thesis rule: only this agent moves, always upwards from the neighbourhood average, no decay
            self.commitment = min(average_neighbour_commitment + miu * abs(self.commitment - average_neighbour_commitment), 1)
            return

        # otherwise, let's update this agent's opinion (being influenced)
        updated_commitment = self.commitment + miu * (average_neighbour_commitment - self.commitment)
        if neighbour.investor_type == RedditInvestorTypes.FANATICAL:
            # fanatical / influential traders do not update their opinion
            pass
        else:
            neighbour.commitment = neighbour.commitment + miu * (self.commitment - neighbour.commitment)
        neighbour.commitment = min(neighbour.commitment, 1)
        # multiply by a factor < 1 so commitment decays exponentially when nothing sustains it (no influencers)
        updated_commitment = updated_commitment * p.commitment_decay
        self.commitment = min(updated_commitment, 1)

    def act_if_trading_halted(self, current_price, price_history, white_noise):
        if self.has_trading_been_halted:
            if self.commitment > self.params.buy_threshold:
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
        p = self.params
        if self.bought_option:  # not doing anything if we have bought an option already
            return
        if self.commitment > self.all_in_threshold and average_network_commitment > p.option_network_threshold:
            # "YOLO trader": buys options once, regardless of market conditions
            self.demand = p.option_multiplier * self.commitment
            self.bought_option = True
            return 1  # counted as an option purchase by the simulation
        elif self.commitment > p.buy_threshold:
            self.demand = self.commitment_scaler * self.commitment  # committed: buys without analysis
        elif self.commitment < p.buy_threshold:
            self.decision_based_on_personal_strategy(current_price, price_history, white_noise)
        if self.demand != 0:
            self.demand_history.append(self.demand)

    def ledger_target(self, average_network_commitment, current_price, price_history, white_noise, trading_halted):
        """Ledger market: the share of wealth this agent wants in the stock today.

        Returns (fraction, buy_only, became_yolo). buy_only means the agent tops up to the fraction but never sells
        ("diamond hands"). The rules mirror make_decision, but give a target position instead of a demand score, so
        an unchanged position creates no new orders.
        """
        p = self.params
        if trading_halted:
            # after a halt nobody buys new options; committed agents hold, the rest follow their strategy
            if self.commitment > p.buy_threshold:
                return self.commitment, True, False
            return self._strategy_fraction(current_price, price_history, white_noise), False, False
        if self.bought_option:
            return p.yolo_fraction, True, False
        if self.commitment > self.all_in_threshold and average_network_commitment > p.option_network_threshold:
            self.bought_option = True  # "YOLO trader": goes all in, regardless of the market
            return p.yolo_fraction, True, True
        if self.commitment > p.buy_threshold:
            return self.commitment, True, False
        return self._strategy_fraction(current_price, price_history, white_noise), False, False

    def _strategy_fraction(self, current_price, price_history, white_noise):
        """Chartists and fundamentalists hold `commitment` of their wealth when they expect a rise, nothing when
        they expect a fall, and keep their position when indifferent (None)."""
        if self.investor_type == RedditInvestorTypes.RATIONAL_SHORT_TERM:
            expected = self.compute_price_expectation_chartist(current_price, price_history, white_noise)
        else:
            expected = self.compute_price_expectation_fundamentalist(current_price, price_history, white_noise)
        if expected > current_price:
            return self.commitment
        if expected < current_price:
            return 0.0
        return None

    def compute_price_expectation_chartist(self, current_price, price_history, white_noise):
        """
        Insipred from - minimal agent based model for financial markets

        Chartists agents detect a trend through looking at the distance between the price and its smoothed profile (
        given by moving average in this case) :param current_price: :param current_trading_day: :param price_history:
        :param white_noise: :return:
        """
        # below if statement considers whether the agent is simply looking for a quick profit, get in-get out or
        # believe in GME
        rolling_average_window_length = self.params.chartist_window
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
