import datetime
import json
import networkx as nx
import numpy as np
from timeit import default_timer as timer
import pandas as pd
import seaborn as sns
import logging
from dataclasses import replace
from pathlib import Path
from classes.SimulationConfig import SimulationConfig, make_rng
from helpers.calculations_helpers import convert_seconds_to_time
from helpers.data import load_gme_closes
from helpers.figures import savefig
from classes.RedditInvestorTypes import RedditInvestorTypes
from classes.SensitivityAnalysis import calculate_rmse, plot_sens_analysis_results, write_results_dict_to_file
from helpers.calculations_helpers import split_commitment_into_groups, print_current_time, rescale_array
from helpers.stylized_facts import *
from helpers.network_helpers import get_sorted_degree_values, gather_commitment_values, \
    create_network_from_agent_dictionary
from helpers.network_helpers import calculate_average_commitment
from classes.InfluentialRedditTrader import InfluentialRedditUser
from classes.RegularRedditTrader import RegularRedditTrader
from classes.InstitutionalInvestor import InstitutionalInvestor
from classes.MarketEnvironment import MarketEnvironment
from classes.LedgerMarket import LedgerMarket
from helpers.plotting_helpers import plot_all_commitments, plot_commitment_into_groups, \
    simple_line_plot, visualise_network, get_price_history, scale_and_plot, plot_institutional_investors_decisions, \
    plot_demand_dictionary, barplot_options_bought, select_closing_prices, plot_hedge_funds_involvment, stacked_plots, \
    two_y_axis_plots, plot_results_analysis, extract_3d_plot_values, extract_prices_fixed_commitment, \
    extract_commitment_fixed_infl, create_3d_plot, plot_normalized_commitment_price_evolution

logger = logging.getLogger(__name__)
LEDGER_COLUMNS = ['retail_flow', 'short_sales', 'voluntary_covers', 'forced_covers', 'short_interest',
                  'retail_holdings', 'market_maker_inventory', 'margin_calls']
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

def store_commitment_values_split_into_groups(commitment_this_round, trading_day, df_data):
    zero_to_40_list, forty_to_65_list, sixtyfive_to_one_list = split_commitment_into_groups(
        commitment_this_round, trading_day)
    df_data.append(zero_to_40_list)
    df_data.append(forty_to_65_list)
    df_data.append(sixtyfive_to_one_list)
    return df_data


class SimulationClass:
    def __init__(self, time_steps, N_agents, N_institutional_investors, m, market_environment, miu,
                 commitment_scaler, volume_threshold, fundamental_price_inst_inv, lambda_parameter, n_influencers,
                 commitment, confidence_threshold=None, rng=None, network_seed=2, params=None):
        # One numpy Generator drives every random draw in the run (agents, market, network if network_seed is None),
        # so a run is fully determined by its seed. The market environment should share the same Generator.
        self.rng = rng if rng is not None else np.random.default_rng()
        # behavioural constants (thresholds, hedge-fund rule, opinion rule, ...); defaults reproduce master
        self.params = params if params is not None else SimulationConfig()
        # The thesis and the 2023 runs always used the same Barabasi-Albert graph (seed 2); None draws it from rng.
        self.network_seed = network_seed if network_seed is not None else int(self.rng.integers(2 ** 32))
        self.N_agents = int(N_agents)  # number of participating retail traders in the simulation
        self.N_institutional_investors = int(N_institutional_investors)
        self.m = m  # number of edges to attach from a new node to existing nodes
        self.time_steps = time_steps
        self.tau = int((N_agents / 2) * time_steps)  # parameter for updating the opinion profile of the population
        self.market_environment = market_environment
        self.miu = miu  # opinion diffusion scaler
        self.commitment_scaler = commitment_scaler
        self.volume_threshold = volume_threshold
        self.lambda_parameter = lambda_parameter
        self.fundamental_price_inst_inv = fundamental_price_inst_inv
        self.social_media_agents, self.average_degree = self.create_initial_network(n_influencers, commitment,
                                                                                    confidence_threshold)  # the initial network of social media agents,
        # we already have a few central nodes network is set to increase in size and add new agents throughout the
        # simulation
        self._agent_ids = list(self.social_media_agents.keys())  # cached: rebuilt only when agents are added
        self.mean_field = self.params.network_model == "mean_field"
        self._field = calculate_average_commitment(self.social_media_agents) if self.mean_field else None
        self.institutional_investors = self.create_institutional_investors()
        self.ledger = None
        if self.params.market_model == "ledger":
            self.ledger = LedgerMarket(self.params, self.social_media_agents, self.institutional_investors,
                                       self.market_environment.initial_price, self.rng)
        self.ledger_records = []
        self.trading_halted = False
        self.history = {}  # filled by run_simulation

    @staticmethod
    def influencer_ranks(n_nodes, n_influencers, placement, rng=None):
        """Degree ranks (0 = highest degree) of the nodes made influencers.

        central: the n highest-degree hubs (thesis and paper). peripheral: the n lowest-degree nodes ("leaves",
        Mar 2023 scenarios). median: n nodes centred on the median degree ("intermediate degree" scenario, Mar 2023).
        random: n nodes drawn at random (Dec 2026 baseline: do hubs matter, or only the number of influencers?).
        """
        n_influencers = min(n_influencers, n_nodes)
        if placement == "random":
            return {int(rank) for rank in rng.choice(n_nodes, size=n_influencers, replace=False)}
        if placement == "central":
            return set(range(n_influencers))
        if placement == "peripheral":
            return set(range(n_nodes - n_influencers, n_nodes))
        start = max(0, n_nodes // 2 - n_influencers // 2)
        return set(range(start, start + n_influencers))

    def build_graph(self):
        """The social network (network_model). Erdos-Renyi has as many edges as the Barabasi-Albert graph, so the
        two differ only in the degree distribution; the mean-field baseline has no edges at all."""
        model = self.params.network_model
        if model == "barabasi_albert":
            return nx.barabasi_albert_graph(n=self.N_agents, m=self.m, seed=self.network_seed)
        if model == "erdos_renyi":
            return nx.gnm_random_graph(n=self.N_agents, m=self.m * (self.N_agents - self.m), seed=self.network_seed)
        return nx.empty_graph(self.N_agents)

    def create_initial_network(self, n_influencers, commitment, d=None):
        network = self.build_graph()
        sorted_node_degree_pairs = get_sorted_degree_values(network)
        social_media_agents = {}
        influencer_ranks = self.influencer_ranks(len(sorted_node_degree_pairs), n_influencers,
                                                 self.params.influencer_placement, self.rng)
        for i, node_id_degree_pair in enumerate(sorted_node_degree_pairs):
            node_id = node_id_degree_pair[0]
            node_neighbours = list(network.neighbors(node_id))
            if i in influencer_ranks:
                agent = InfluentialRedditUser(id=node_id, neighbours_ids=node_neighbours,
                                              market_first_price=self.market_environment.initial_price,
                                              investor_type=RedditInvestorTypes.FANATICAL, rng=self.rng)
            else:
                investor_type = [RedditInvestorTypes.LONGTERM, RedditInvestorTypes.RATIONAL_SHORT_TERM]
                investor_type_probabilities = [1 - self.params.share_chartists, self.params.share_chartists]
                agent = RegularRedditTrader(id=node_id, neighbours_ids=node_neighbours,
                                            investor_type=investor_type[self.rng.choice(2, p=investor_type_probabilities)],
                                            commitment_scaler=self.commitment_scaler, d=d, commitment=commitment,
                                            rng=self.rng, params=self.params)
            social_media_agents[node_id] = agent
        degree_values = [v for k, v in sorted_node_degree_pairs]
        average_degree = sum(degree_values) / network.number_of_nodes()
        average_degree = round(average_degree)
        spread = self.params.all_in_threshold_spread
        if spread > 0:  # drawn only when used, so the default run's random stream is unchanged
            for agent in social_media_agents.values():
                if isinstance(agent, RegularRedditTrader):
                    agent.all_in_threshold = self.params.option_commitment_threshold + self.rng.uniform(0, spread)
        return social_media_agents, average_degree

    def attention_shock(self, trading_day):
        """News reaching the whole crowd: every trader's commitment moves `size` of the way to 1. Scheduled shocks
        (news_shocks) plus, with attention_shock_rate, unscheduled ones of exponential size. Returns the size."""
        p = self.params
        size = sum(s for day, s in p.news_shocks if day == trading_day)
        if p.attention_shock_rate > 0 and self.rng.random() < p.attention_shock_rate:
            size += self.rng.exponential(p.attention_shock_size)
        size = min(size, 1.0)
        if size > 0:
            for agent in self.social_media_agents.values():
                if isinstance(agent, RegularRedditTrader):
                    agent.commitment += size * (1 - agent.commitment)
        return float(size)

    def halt_trading(self, commitment_threshold, commitment_lower_upper):
        self.trading_halted = True
        ids_to_be_deleted = []
        for agent_id, agent in self.social_media_agents.items():
            if agent.commitment <= commitment_threshold:
                agent.commitment = self.rng.uniform(commitment_lower_upper[0], commitment_lower_upper[1])
        return ids_to_be_deleted

    def create_institutional_investors(self):
        institutional_investors = {}
        for i in range(self.N_institutional_investors):
            institutional_investors[i] = InstitutionalInvestor(i, demand=self.params.hf_initial_demand,
                                                               fundamental_price=self.fundamental_price_inst_inv,
                                                               lambda_parameter=self.lambda_parameter,
                                                               rng=self.rng, params=self.params)
        return institutional_investors

    @staticmethod
    def plot_agent_network_evolution(agent_network_evolution_dict, threshold):
        rows = int(len(agent_network_evolution_dict) / 2)
        fig, axs = plt.subplots(rows + 1, 2, figsize=(17, 16))
        i = 0
        for week, network in agent_network_evolution_dict.items():
            if week % 2 == 0:
                column = 0
            else:
                column = 1
            visualise_network(network, threshold, week, axs[i, column])
            if week % 2 != 0:
                i += 1  # only increase row number after visualising the network
        fig.delaxes(axs[i, 1])
        fig.delaxes(axs[i, 0])
        savefig("agent_network_evolution")
        plt.show()

    def update_agent_commitment(self):
        random_agent_key = self._agent_ids[self.rng.integers(len(self._agent_ids))]
        agent_on_social_media = self.social_media_agents[
            random_agent_key]  # randomly picking an agent to update commitment
        if isinstance(agent_on_social_media, RegularRedditTrader):  # checking here if the agent is an instance of
            # a regular reddit trader instead of an influential one, which does not update his commitment at all
            if self.mean_field:
                agent_on_social_media.update_commitment(agents=self.social_media_agents, miu=self.miu,
                                                        field=self._field, population=self._agent_ids)
            else:
                agent_on_social_media.update_commitment(agents=self.social_media_agents, miu=self.miu)
        # the above is the updating of the commitment throughout the network, done in a more granular way the
        # below check ensures that we are at a trading day step and that's when we update the market + add new
        # users in the network

    def add_new_agents_to_network(self, average_network_commitment):
        #  adding new agents to the network
        new_neighbours = []
        possible_neighbors = list(self.social_media_agents.keys())
        for _ in range(self.average_degree):
            # select different nodes, at random weighted by their degree, up to the average degree of the initial network
            degrees = np.array([len(agent.neighbours_ids) for id, agent in self.social_media_agents.items()])
            j = possible_neighbors[self.rng.choice(len(possible_neighbors), p=degrees / degrees.sum())]
            if j not in new_neighbours:
                new_neighbours.append(j)
        new_id = round(self.rng.uniform(10001, 1000000))
        if new_id not in self.social_media_agents:
            # ensuring the random id chosen has not already been added to the agent dictionary
            new_agent = RegularRedditTrader(id=new_id, neighbours_ids=new_neighbours,
                                            commitment=(average_network_commitment, average_network_commitment),
                                            rng=self.rng, params=self.params)
            self.social_media_agents[new_id] = new_agent
            self._agent_ids.append(new_id)

    def market_interactions(self, average_network_commitment, threshold, institutional_inv_decision_dict, trading_day):
        # if self.market_environment.date.weekday() in [5, 6]:  # Saturday or Sunday:
        #     self.market_environment.update_day()
        #     return
        white_noise = self.rng.uniform(-1, 1)
        participating_agents = self.market_environment.select_participating_agents(average_network_commitment,
                                                                                   self.social_media_agents)
        volume = len(participating_agents)
        if self.ledger is not None:
            record = self.ledger.trade_day(self, participating_agents, average_network_commitment, white_noise)
            self.ledger_records.append(record)
            self.last_prospect_margin = record['prospect_margin']
            self.last_share_wanting_out = record['share_wanting_out']
            return volume, record['demand_retail'], record['demand_institutional'], record['new_yolo']
        institutional_inv_decision_dict[trading_day] = []
        options_bought = 0
        for id, agent in participating_agents.items():
            if isinstance(agent, InfluentialRedditUser):
                agent.make_decision(average_network_commitment, threshold)
            else:
                decision = agent.make_decision(average_network_commitment, self.market_environment.current_price,
                                               self.market_environment.price_history, white_noise, self.trading_halted)
                if decision == 1:  # above function returns 1 when agent buys option
                    options_bought += 1
        prospect_margins, wants_out = [], []
        for i in range(int(len(self.institutional_investors) / 2)):
            institutional_inv_agent = self.institutional_investors[int(self.rng.integers(len(self.institutional_investors)))]
            was_short = institutional_inv_agent.still_involed
            decision = institutional_inv_agent.make_decision(self.market_environment.current_price,
                                                             self.market_environment.price_history)
            institutional_inv_decision_dict[trading_day].append(decision)
            if was_short:
                prospect_margins.append(institutional_inv_agent.last_v_gain - institutional_inv_agent.last_v_loss)
                wants_out.append(not decision)
        # mean V(gain) - V(loss) of the funds that were short when deciding: < 0 means closing wins
        self.last_prospect_margin = float(np.mean(prospect_margins)) if prospect_margins else float('nan')
        # share of those funds whose prospect-theory comparison says close (they only can above hf_close_min_price)
        self.last_share_wanting_out = float(np.mean(wants_out)) if wants_out else float('nan')
        demand_from_retail, demand_from_hf = self.market_environment.update_market(participating_agents,
                                                                                   self.institutional_investors)
        return volume, demand_from_retail, demand_from_hf, options_bought

    def run_simulation(self, halt_trading):
        trading_day = 0
        step = 0  # we are splitting the 100 days into 20 days steps
        threshold = self.params.influencer_buy_threshold
        agent_network_evolution_dict = {}
        halted_days, prospect_margin_history, yolo_history, wanting_out_history = [], [], [], []
        shock_history = []
        average_commitment_history = []
        all_commitments_each_round = []
        commitment_changes = []
        volume_history = []
        hf_involved_dict = {'involved': [],
                            'closed': []}  # dictionary used for plotting the evolution of hedge funds participaitng in the market, and how they close their positions
        options_bought_history = []
        demand_dict = {'retail': [], 'institutional': []}
        hedge_fund_decision_dict = {}
        df_data = []  # used in plotting the commitments on separate bar charts and different values
        for i in range(self.tau):
            self.update_agent_commitment()
            if i % int(self.N_agents / 2) == 0:
                #  self.tau defined as half of the agents times the number of time steps
                #  at each time step, a randomly chosen subset of half of the agents gets their opinion updated
                # once this happens, we start calculating price/decisions/averages etc. as one time step has passed
                shock_history.append(self.attention_shock(trading_day))
                investors_still_involved = 0
                for key, investor in self.institutional_investors.items():
                    if investor.still_involed:
                        investors_still_involved += 1
                average_network_commitment = calculate_average_commitment(self.social_media_agents)
                if self.mean_field:
                    self._field = average_network_commitment  # what every trader sees until tomorrow
                average_commitment_history.append(average_network_commitment)
                hf_involved_dict['involved'].append(investors_still_involved)
                hf_involved_dict['closed'].append(len(self.institutional_investors) - investors_still_involved)
                commitment_this_round = gather_commitment_values(self.social_media_agents)
                all_commitments_each_round.append(commitment_this_round)
                if len(average_commitment_history) > 1:
                    # in this case we have more than one previous average commitment, hence we can calculate the
                    # percentage change
                    if trading_day % 7 == 0:
                        previous_average_commitment = average_commitment_history[-7]
                        percentage_change_in_commitment = (
                                                                  average_network_commitment - previous_average_commitment) / previous_average_commitment
                        commitment_changes.append(percentage_change_in_commitment)
                if trading_day % 20 == 0:
                    df_data = store_commitment_values_split_into_groups(commitment_this_round, trading_day, df_data)
                    agent_network = create_network_from_agent_dictionary(self.social_media_agents, threshold=threshold)
                    agent_network_evolution_dict[step] = agent_network
                    step += 1
                try:
                    volume, demand_retail, demand_hf, options_bought = self.market_interactions(
                        average_network_commitment, threshold,
                        hedge_fund_decision_dict, trading_day)
                    demand_dict['retail'].append(demand_retail)
                    demand_dict['institutional'].append(demand_hf)
                    volume_history.append(volume)
                    options_bought_history.append(options_bought)
                    prospect_margin_history.append(self.last_prospect_margin)
                    wanting_out_history.append(self.last_share_wanting_out)
                    yolo_history.append(sum(1 for agent in self.social_media_agents.values()
                                            if getattr(agent, 'bought_option', False)))
                except TypeError as e:
                    # Exception being hit when it is a weekend and the market is closed in the simulation
                    # the market_interaction function returns nothing in this case
                    pass

                trading_day += 1
                logger.debug("Day %d: average network commitment %.4f", trading_day, average_network_commitment)
                if self.params.halt_trigger == "volume":
                    trigger = volume >= (self.volume_threshold * self.N_agents)
                else:  # the day's price jump, from yesterday's close (last entry of price_history) to today's
                    previous, now = self.market_environment.price_history[-1], self.market_environment.current_price
                    trigger = previous > 0 and np.log(now / previous) >= self.params.halt_price_jump
                halted = bool(trigger and halt_trading)
                halted_days.append(halted)
                if halted:
                    if self.ledger is not None:
                        self.ledger.restricted_days_left = self.params.buy_restriction_days
                    agent_ids_to_be_deleted = self.halt_trading(
                        commitment_threshold=self.params.halt_commitment_threshold,
                        commitment_lower_upper=list(self.params.halt_commitment_reset))
                    logger.info("Trading halted on day %d (volume %d)", trading_day, volume)
        logger.info("Final volume: %s", volume_history[-1])
        simulated_price = list(self.market_environment.simulation_history.values())
        self.history = {
            'price': simulated_price,
            'average_commitment': average_commitment_history,
            'volume': volume_history,
            'demand_retail': demand_dict['retail'],
            'demand_institutional': demand_dict['institutional'],
            'options_bought': options_bought_history,
            'hf_involved': hf_involved_dict['involved'],
            'hf_closed': hf_involved_dict['closed'],
            'yolo_traders': yolo_history,  # agents that have bought options so far
            'hf_prospect_margin': prospect_margin_history,
            'hf_share_wanting_out': wanting_out_history,
            'halted': halted_days,  # True on the days a trading halt was triggered (after that day's trading)
            'attention_shock': shock_history,  # size of the day's attention shock (0: none), applied before trading
            # kept for plotting only
            '_all_commitments_each_round': all_commitments_each_round,
            '_commitment_changes': commitment_changes,
            '_hedge_fund_decisions': hedge_fund_decision_dict,
            '_demand_dict': demand_dict,
            '_df_data': df_data,
            '_agent_network_evolution': agent_network_evolution_dict,
            '_hf_involved_dict': hf_involved_dict,
        }

        return simulated_price, average_commitment_history, hedge_fund_decision_dict

    def timeseries(self):
        """One row per simulated trading day, built from the last run_simulation call."""
        columns = ['price', 'average_commitment', 'volume', 'demand_retail', 'demand_institutional',
                   'options_bought', 'yolo_traders', 'hf_involved', 'hf_closed', 'hf_prospect_margin',
                   'hf_share_wanting_out', 'halted', 'attention_shock']
        frame = pd.DataFrame({column: self.history[column] for column in columns})
        if self.ledger is not None:
            # flows and positions as shares of the float; flows are the day's executed orders
            ledger = pd.DataFrame(self.ledger_records)[LEDGER_COLUMNS]
            # log(price / initial price) split by source: retail buying, short selling, buying back (sums exactly)
            parts = pd.DataFrame([self.ledger.decompose(day) for day in range(len(ledger))],
                                 columns=['impact_retail', 'impact_short_selling', 'impact_buying_back'])
            frame = pd.concat([frame, ledger, parts], axis=1)
        frame.index.name = 'day'
        return frame

    def summary(self, squeeze_price=250.0):
        """Scalar outcomes of the last run, used by the phase-transition sweeps.

        squeeze_price is the threshold of the 2023 analysis (check_squeeze_triggered): max price above it counts as
        a squeeze. This is a price event only: it says nothing about short covering. hf_all_closed is the
        alternative definition: every hedge fund closed its short by the end of the run.
        """
        ts = self.timeseries()
        halts = ts.index[ts['halted']]
        # hf_involved is counted before each day's decisions, so its last value misses exits on the final day
        funds_open = sum(1 for fund in self.institutional_investors.values() if fund.still_involed)
        first_halt = int(halts[0]) if len(halts) else None
        return {
            'max_price': float(ts['price'].max()),
            'day_of_max_price': int(ts['price'].idxmax()),
            'final_price': float(ts['price'].iloc[-1]),
            'first_halt_day': first_halt,
            'price_at_first_halt': float(ts['price'].iloc[first_halt]) if first_halt is not None else None,
            'n_halts': int(len(halts)),
            'max_average_commitment': float(ts['average_commitment'].max()),
            'yolo_traders': int(ts['yolo_traders'].iloc[-1]),
            'all_in_share': float(ts['yolo_traders'].iloc[-1] / sum(isinstance(a, RegularRedditTrader)
                                                                      for a in self.social_media_agents.values())),
            'n_attention_shocks': int((ts['attention_shock'] > 0).sum()),
            'hf_open_at_end': int(funds_open),
            'hf_all_closed': bool(funds_open == 0),
            'price_multiple': float(ts['price'].max() / self.market_environment.initial_price),
            'squeeze_triggered': bool(ts['price'].max() > squeeze_price),
            **(self._ledger_summary(ts) if self.ledger is not None else {}),
        }

    def _ledger_summary(self, ts):
        """Where the rally came from. The log price is a weighted sum of past flows (LedgerMarket), so
        log(P_peak / P_0) splits exactly into retail buying, fund short selling and fund buying back."""
        retail_push, shorting_push, cover_push = self.ledger.decompose(int(ts['price'].idxmax()))
        upward = max(retail_push, 0.0) + cover_push
        start_short = self.params.short_interest
        return {
            'log_rise_to_peak': float(np.log(ts['price'].max() / self.market_environment.initial_price)),
            'retail_push': retail_push,
            'cover_push': cover_push,
            'shorting_push': shorting_push,
            'cover_share_of_rally': cover_push / upward if upward > 0 else 0.0,
            'short_interest_start': start_short,
            'short_interest_max': float(max(start_short, ts['short_interest'].max())),
            'short_interest_end': float(ts['short_interest'].iloc[-1]),
            'forced_cover_total': float(ts['forced_covers'].sum()),
            'voluntary_cover_total': float(ts['voluntary_covers'].sum()),
            'funds_margin_called': int(sum(fund.forced_out for fund in self.institutional_investors.values())),
            'funds_bankrupt': int(self.ledger.funds_bankrupt),
            'retail_holdings_max': float(ts['retail_holdings'].max()),
        }

    def plot_results(self, gme_copy=None):
        """Draw every figure for the last run_simulation call. Kept out of the run so batches can skip it."""
        h = self.history
        self.run_all_plots(self.market_environment, h['_all_commitments_each_round'], h['average_commitment'],
                           h['_commitment_changes'], h['_hedge_fund_decisions'], h['_demand_dict'], h['_df_data'],
                           h['options_bought'], h['_agent_network_evolution'], h['_hf_involved_dict'], gme_copy)

    def run_all_plots(self, market_environment, all_commitments_each_round, average_commitment_history,
                      commitment_changes, hedge_fund_decision_dict,
                      demand_dict, df_data, options_bought_history,
                      agent_network_evolution_dict, hf_involved_dict, gme_copy):
        ### PLOTTING FUNCTIONS
        plot_all_commitments(all_commitments_each_round, self.N_agents, average_commitment_history,
                             "Evolution of all agent commitments")

        network_evolution_threshold = 0.6
        # self.plot_agent_network_evolution(agent_network_evolution_dict, network_evolution_threshold)

        two_y_axis_plots(y1=average_commitment_history, y2=hf_involved_dict['involved'], xlabel='Simulation Day',
                         ylabel1='Average Commitment', ylabel2='Hedge Funds Involved', title='Average Commitment '
                                                                                             'Evolution and Hedge Fund'
                                                                                             ' Participation')

        simple_line_plot(average_commitment_history, "Trading Day", "Average Commitment",
                         "Average Commitment Evolution")
        # simple_line_plot(commitment_changes, "Trading Week", "Change in commitment", "Percentage Changes in Average "
        #                                                                              "Commitment")

        plot_demand_dictionary(demand_dict, market_environment, average_commitment_history,
                               hf_involved_dict['involved'])

        grouped_commitment = plot_commitment_into_groups(df_data,
                                                         title="Evolution of agent commitments in the network through each 20 days")

        stacked_plots(df_data, market_environment)
        plot_normalized_commitment_price_evolution(average_commitment_history, market_environment)
        market_environment.plot_price_history("Price evolution during simulation")
        plot_hedge_funds_involvment(hf_involved_dict)

        if gme_copy is not None:
            plot_simulation_against_real_values(market_environment.simulation_history.values(), gme_copy)


def build_simulation(config: SimulationConfig, rng: np.random.Generator):
    """Create the market environment and simulation described by config, both drawing from rng."""
    gme_price_history = load_gme_closes(config.price_history_start, config.price_history_end)
    start_date = datetime.datetime.fromisoformat(config.start_date)
    market_environment = MarketEnvironment(initial_price=config.initial_price, name="GME Market Environment",
                                           price_history=gme_price_history, start_date=start_date, rng=rng,
                                           price_impact=config.price_impact,
                                           participation_scaler=config.participation_scaler,
                                           participation_noise=config.participation_noise)
    simulation = SimulationClass(time_steps=config.time_steps, N_agents=config.n_agents,
                                 N_institutional_investors=config.n_institutional_investors,
                                 m=config.m,
                                 market_environment=market_environment, miu=config.miu,
                                 commitment_scaler=config.commitment_scaler, volume_threshold=config.volume_threshold,
                                 fundamental_price_inst_inv=config.fundamental_price_inst_inv,
                                 lambda_parameter=config.lambda_parameter, n_influencers=config.n_influencers,
                                 confidence_threshold=config.confidence_threshold,
                                 commitment=config.initial_commitment,
                                 rng=rng, network_seed=config.network_seed, params=config)
    return market_environment, simulation


def start_simulation(config: SimulationConfig | None = None, seed=None, plot=False, **overrides):
    """Run one simulation. Keyword overrides use the SimulationConfig field names (e.g. miu=0.3, n_agents=5000).

    seed=None falls back to config.seed; if that is also None the run is not reproducible.
    """
    config = replace(config or SimulationConfig(), **overrides)
    rng = make_rng(seed if seed is not None else config.seed)
    market_environment, simulation = build_simulation(config, rng)
    prices, average_commitment_history, hf_decision_dict = simulation.run_simulation(halt_trading=config.halt_trading)
    if plot:
        simulation.plot_results()
    return prices, market_environment, simulation, average_commitment_history, hf_decision_dict


def run_sensitivity_analysis_miu_commitment_scaler(miu_values, commitment_scaler_values, rmse_dict, price_dict, i,
                                                   gme_history_copy):
    for miu in miu_values:
        for commitment_scaler in commitment_scaler_values:
            simulation_prices, market_environment, simulation_object \
                , average_commitment_history, hedge_fund_decisions_dict = start_simulation(miu=miu,
                                                                                           commitment_scaler=commitment_scaler)
            rmse = calculate_rmse(simulation_prices[:51], gme_history_copy[:51])
            rmse_dict[i] = [rmse, miu, commitment_scaler]
            print("Run " + str(i) + " finished")
            key_name = [rmse, miu, commitment_scaler]
            key_name = str(key_name)
            max_price = np.max(simulation_prices)
            min_price = np.min(simulation_prices)
            price_dict[key_name] = [max_price, min_price]
            i += 1
    return rmse_dict, price_dict


def sensitivty_analyis_mu_theta():
    """
    Calling the run function for this specific sensitivity analysis work and setting up all the prerequisites
    :return:
    """
    rmse_dict = {}  # key = Run, Value = [0-RMSE,  1-Miu, 2-commitment_scaler]
    price_dict = {}
    i = 0
    print("Start")
    print_current_time()
    miu_values = np.linspace(0.1, 0.9, 30)  # list from 0.1-0.3 step-size = 0.1
    commitment_scaler_values = np.linspace(0.5, 2, 30)

    gme_history_copy = load_gme_closes("2020-11-15", "2021-02-28")
    run_sensitivity_analysis_miu_commitment_scaler(miu_values, commitment_scaler_values, rmse_dict, price_dict, i,
                                                   gme_history_copy)
    plot_sens_analysis_results(rmse_dict)
    write_results_dict_to_file(rmse_dict, file_name="sensitivty_analysis_rmse_miu_comm_sclaer")
    write_results_dict_to_file(price_dict, file_name="sensitivity_analysis_price_dict")
    print("End")
    print_current_time()


def sensitivty_analysis_ofat():
    """
    Calling the run function, and setting up all the pre-requisites for running OFAT
    :return:
    """
    gme_price_history = load_gme_closes("2020-11-15", "2021-02-28")
    n_reddit_agents_list = np.linspace(1000, 15000, 50)
    n_inst_investors_list = np.linspace(100, 2000, 50)
    fund_prices_list = np.linspace(1, 50, 11)
    commitment_scaler_list = np.linspace(0.1, 5, 50)
    volume_threshold_list = np.linspace(0.6, 1, 11)
    miu_parameter_list = np.linspace(0.1, 2, 20)
    sa_results_dict = one_factor_at_a_time_sensitivity_analysis(n_reddit_agents_list, n_inst_investors_list,
                                                                fund_prices_list, commitment_scaler_list,
                                                                volume_threshold_list,
                                                                miu_parameter_list, gme_price_history)
    write_results_dict_to_file(sa_results_dict, "ofat_sa_results")


def one_factor_at_a_time_sensitivity_analysis(n_reddit_agents_list, n_inst_investors_list, fund_prices_list,
                                              commitment_scaler_list, volume_threshold_list, miu_list,
                                              gme_history_copy):
    all_lists = [n_reddit_agents_list, n_inst_investors_list, fund_prices_list, commitment_scaler_list,
                 volume_threshold_list, miu_list]
    results_dict = {}
    iteration = 1
    for index, parameter_list in enumerate(all_lists):
        for parameter in parameter_list:
            if index == 0:  # update n reddit agents list
                prices, market_object, simulation_object, avg_commitment_history, hf_decision_dict = start_simulation(
                    n_agents=parameter)
            elif index == 1:  # update n inst investors
                prices, market_object, simulation_object, avg_commitment_history, hf_decision_dict = start_simulation(
                    n_institutional_investors=parameter)
            elif index == 2:
                prices, market_object, simulation_object, avg_commitment_history, hf_decision_dict = start_simulation(
                    fundamental_price_inst_inv=parameter)
            elif index == 3:
                prices, market_object, simulation_object, avg_commitment_history, hf_decision_dict = start_simulation(
                    commitment_scaler=parameter)
            elif index == 4:
                prices, market_object, simulation_object, avg_commitment_history, hf_decision_dict = start_simulation(
                    volume_threshold=parameter)
            elif index == 5:
                prices, market_object, simulation_object, avg_commitment_history, hf_decision_dict = start_simulation(
                    miu=parameter)
            results_dict[iteration] = {}
            results_dict[iteration]["N_agents"] = simulation_object.N_agents
            results_dict[iteration]["N_inst_investors"] = simulation_object.N_institutional_investors
            results_dict[iteration]["fundamental_price_inst_inv"] = simulation_object.fundamental_price_inst_inv
            results_dict[iteration]["commitment_scaler"] = simulation_object.commitment_scaler
            results_dict[iteration]["volume_threshold"] = simulation_object.volume_threshold
            results_dict[iteration]["miu"] = simulation_object.miu
            rmse = calculate_rmse(prices[:len(gme_history_copy)], gme_history_copy)
            results_dict[iteration]["rmse"] = rmse
            max_price = np.max(prices)
            min_price = np.min(prices)
            results_dict[iteration]["max_price"] = max_price
            results_dict[iteration]["min_price"] = min_price
            iteration += 1
    return results_dict


def run_x_simulations(n_simulations, n_influencers, commitment_vals):
    """
    Main function to run x number of simulations, and store simulation prices time series array of each simulation
    start_simulation can take in model parameter values, otherwise these are set to base values
    :param n_simulations:
    :return:
    """
    simulation_prices = []
    simulation_commitments = []
    squeeze_triggered = []
    for i in range(n_simulations):
        prices, market_env, sim_obj, avg_commitment_history, hf_decision_dict = start_simulation(
            n_influencers=n_influencers, initial_commitment=tuple(commitment_vals))
        simulation_prices.append(prices)
        simulation_commitments.append(avg_commitment_history)
        squeeze_triggered.append(check_squeeze_triggered(prices))
    return simulation_prices, simulation_commitments, squeeze_triggered


def check_squeeze_triggered(simulation_prices):
    max_price = max(simulation_prices)
    return True if max_price > 250 else False


def extract_statistics(simulation_values, commitment_values, squeezes_triggered):
    """
    :param simulation_values: a list of lists - each list contains float values representing prices at all points in the simulation
    :return: dataframe containing calculated metrics
    mean / median - mean is the average value of the data set and is sensitive to outliers, while the median is the middle value and more resistant to outliers
    mean / median - mean is the average value of the data set and is sensitive to outliers, while the median is the middle value and more resistant to outliers
    standard deviation - this gives us a measure of the volatility of the stock price
    min, max
    """
    min_vals = [np.min(sim) for sim in simulation_values]
    max_vals = [np.max(sim) for sim in simulation_values]
    mean_vals = [np.mean(sim) for sim in simulation_values]
    median_vals = [np.median(sim) for sim in simulation_values]
    std_vals = [np.std(sim) for sim in simulation_values]
    max_com = [np.max(sim) for sim in commitment_values]
    statistics = [min_vals, max_vals, mean_vals, median_vals, std_vals, max_com, squeezes_triggered]
    cols = ['Min', 'Max', 'Mean', 'Median', 'Standard Deviation', 'Maximum Average Commitment', 'Squeeze triggered?']
    assert len(statistics) == len(cols), "Lengths of the lists are different"
    stats_df = pd.DataFrame(data=statistics, columns=cols).T  # transpose the dataframe
    # so the lists in statistics are presented column-wise rather than row-wise
    return stats_df


def set_initial_values():
    influencer_vals = [6, 8, 10, 12, 14, 16, 18, 20, 22, 24]
    commitment_vals = [[0.1, 0.2], [0.1, 0.3], [0.2, 0.3], [0.2, 0.4], [0.3, 0.4], [0.3, 0.5], [0.4, 0.5], [0.4, 0.6], [0.5, 0.6], [0.5, 0.7]]
    results_dict = {}
    RESULTS_DIR.mkdir(exist_ok=True)
    logging.basicConfig(filename=RESULTS_DIR / 'info.log', encoding='utf-8', level=logging.INFO)
    return influencer_vals, commitment_vals, results_dict


def log(influencer_vals=None, commitment_vals=None, is_start=None, elapsed_time=None):
    if is_start:
        logging.info('Start time: ' + datetime.datetime.now().strftime('%d/%m/%Y %H:%M:%S'))
        logging.info('Influencer vals' + str(influencer_vals))
        logging.info('Commitment vals' + str(commitment_vals))
    else:
        elapsed_time = convert_seconds_to_time(elapsed_time)
        logging.info('End time: ' + datetime.datetime.now().strftime('%d/%m/%Y %H:%M:%S'))
        logging.info('Elapsed time: ' + elapsed_time)
        logging.info(' ')  # add final space


if __name__ == '__main__':
    sns.set_style("darkgrid")
    n_simulations = 1
    influencer_vals, commitment_vals, results_dict = set_initial_values()
    start = timer()
    log(influencer_vals=influencer_vals, commitment_vals=commitment_vals, is_start=True)
    for n_influencer in influencer_vals:
        results_dict[str(n_influencer)] = {}
        for commitment_pair in commitment_vals:
            all_simulations, all_commitments, squeeze_triggered = run_x_simulations(n_simulations,
                                                                                    n_influencers=n_influencer,
                                                                                    commitment_vals=commitment_pair)

            results_dict[str(n_influencer)][str(tuple(commitment_pair))] = [all_simulations, all_commitments]
        statistics_title = RESULTS_DIR / (str(influencer_vals) + "_influencers_statistics.csv")
        try:
            statistics_dataframe = extract_statistics(all_simulations, all_commitments, squeeze_triggered)
            statistics_dataframe.to_csv(statistics_title)
        except ValueError as e:
            print(e)
    json.dump(results_dict, open(RESULTS_DIR / "results_dict.json", "w"))  # save the dictionary
    end = timer()
    log(is_start=False, elapsed_time=end-start)