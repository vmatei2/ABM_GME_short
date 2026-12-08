"""Ledger market (Dec 2026): positions, cash, margin and price impact from executed order flow.

The 2023 model treats each agent's demand score as an order that is re-submitted every day, and a hedge fund that
closes its short simply stops pushing the price down. Here every agent holds shares and cash:

- retail traders choose a target share of their wealth in the stock (RegularRedditTrader.ledger_target) and trade
  the difference with what they hold, so an unchanged position creates no new orders;
- hedge funds start short, keep the prospect-theory rule of the 2023 model for adding to the short or closing it,
  can only add while they meet the initial margin and lendable shares remain, and are forced to buy back their
  whole short when their equity falls below the maintenance margin (a margin call, executed the next day);
- a market maker takes the other side of the day's net order flow. Each day's flow moves the log price by
  net_flow / (market_depth * float_shares); a share impact_permanent of that move is permanent and the rest decays
  with half-life impact_half_life days (a propagator model). The log price is therefore a weighted sum of past
  flows, which makes the rally exactly decomposable into retail buying, short selling and buying back.
  Trades settle at sqrt(P * P_new).

All quantities are in shares of the float, so results do not depend on the price unit. docs/ledger_market.md
explains the choices and their limits.
"""

import math

import numpy as np

from classes.InfluentialRedditTrader import InfluentialRedditUser


class LedgerMarket:
    def __init__(self, params, retail_agents, funds, initial_price, rng):
        self.params = params
        self.rng = rng
        self.float_shares = params.float_shares
        self.depth_shares = params.market_depth * params.float_shares
        self.borrow_cap = params.borrow_limit * params.float_shares
        cash = params.retail_capacity * params.float_shares * initial_price / max(len(retail_agents), 1)
        for agent in retail_agents.values():
            agent.shares, agent.cash = 0.0, cash
        short = params.short_interest * params.float_shares / max(len(funds), 1)
        low, high = params.hf_equity_ratio
        for fund in funds.values():
            fund.shares = -short
            ratio = math.exp(rng.uniform(math.log(low), math.log(high))) if high > low else low
            fund.cash = short * initial_price * (1 + ratio)  # short-sale proceeds plus the fund's own equity
            fund.margin_called = False  # breached maintenance margin: buys back everything on the next day
            fund.forced_out = False
        self.retail_agents = retail_agents
        self.cash_at_start = (sum(a.cash for a in retail_agents.values()) + sum(f.cash for f in funds.values()))
        self.funds = funds
        self.market_maker_inventory = 0.0
        self.market_maker_cash = 0.0
        self.log_initial_price = math.log(initial_price)
        self.impacts = []  # per day: (retail, short sales, buying back) log impact on that day
        self.restricted_days_left = 0  # retail may only sell while > 0 (set when trading is halted)
        self.funds_bankrupt = 0

    # ------------------------------------------------------------------ helpers
    def kernel(self, lag):
        """Share of a price impact still present `lag` days later."""
        p = self.params
        if lag == 0 or p.impact_permanent >= 1:
            return 1.0
        return p.impact_permanent + (1 - p.impact_permanent) * 0.5 ** (lag / p.impact_half_life)

    def decompose(self, day):
        """Log price on `day` minus the initial log price, split into (retail, short selling, buying back)."""
        totals = [0.0, 0.0, 0.0]
        for s, parts in enumerate(self.impacts[:day + 1]):
            weight = self.kernel(day - s)
            for i in range(3):
                totals[i] += parts[i] * weight
        return tuple(totals)

    def total_short(self):
        return -sum(fund.shares for fund in self.funds.values())

    def retail_holdings(self):
        return sum(agent.shares for agent in self.retail_agents.values())

    @staticmethod
    def equity(fund, price):
        return fund.cash + fund.shares * price

    def _retail_order(self, agent, fraction, buy_only, price, all_in=False):
        if fraction is None:
            return 0.0
        wealth = agent.cash + agent.shares * price
        order = fraction * max(wealth, 0.0) / price - agent.shares
        if buy_only:
            order = max(order, 0.0)
        if not all_in:
            order *= self.params.retail_adjustment  # positions are built and unwound over several days
        if order > 0:
            order = min(order, max(agent.cash, 0.0) / price)
            if self.restricted_days_left > 0:
                order = 0.0
        return order

    # ------------------------------------------------------------------ one trading day
    def trade_day(self, simulation, participating_agents, average_network_commitment, white_noise):
        """Collect the day's orders, move the price, settle and mark funds to market. Returns the day's record."""
        market = simulation.market_environment
        price, history = market.current_price, market.price_history
        p = self.params

        retail_orders, new_yolo = {}, 0
        for agent_id, agent in participating_agents.items():
            if isinstance(agent, InfluentialRedditUser):
                fraction, buy_only = (1.0, True) if average_network_commitment >= p.influencer_buy_threshold else (None, True)
            else:
                fraction, buy_only, became_yolo = agent.ledger_target(average_network_commitment, price, history,
                                                                      white_noise, simulation.trading_halted)
                new_yolo += became_yolo
            # YOLO traders go all in at once; everyone else builds or unwinds positions over several days
            all_in = getattr(agent, 'bought_option', False) and not simulation.trading_halted
            order = self._retail_order(agent, fraction, buy_only, price, all_in)
            if order:
                retail_orders[agent_id] = order

        # margin calls from yesterday's close: buy back the whole short
        fund_orders, forced, voluntary, short_sales = {}, 0.0, 0.0, 0.0
        for fund_id, fund in self.funds.items():
            if fund.margin_called and fund.shares < 0:
                fund_orders[fund_id] = -fund.shares
                forced += -fund.shares
                fund.still_involed, fund.forced_out = False, True

        # sampled prospect-theory decisions (same sampling as the 2023 model: half the funds, with replacement)
        short_now = self.total_short()
        prospect_margins, wants_out = [], []
        for _ in range(int(len(self.funds) / 2)):
            fund = self.funds[int(self.rng.integers(len(self.funds)))]
            if not fund.still_involed or fund.id in fund_orders:
                continue
            short_more = fund.utility_function(price, history)
            prospect_margins.append(fund.last_v_gain - fund.last_v_loss)
            wants_out.append(not short_more)
            pending = fund_orders.get(fund.id, 0.0)
            if short_more:
                extra = p.hf_short_multiplier * (-(fund.shares + pending))
                position_after = -(fund.shares + pending) + extra
                if extra <= 0 or short_now + short_sales + extra > self.borrow_cap:
                    continue
                if self.equity(fund, price) < p.initial_margin * position_after * price:
                    continue  # not enough equity to add to the short
                fund_orders[fund.id] = pending - extra
                short_sales += extra
            elif price > p.hf_close_min_price:
                cover = -(fund.shares + pending)
                fund_orders[fund.id] = pending + cover
                short_sales -= max(-pending, 0.0)  # an add earlier today is cancelled by the close
                voluntary += cover - max(-pending, 0.0)
                fund.still_involed = False

        retail_flow = sum(retail_orders.values())
        fund_flow = sum(fund_orders.values())
        net_flow = retail_flow + fund_flow
        covers_today = forced + voluntary
        self.impacts.append((retail_flow / self.depth_shares, -short_sales / self.depth_shares,
                             covers_today / self.depth_shares))
        new_price = math.exp(self.log_initial_price + sum(self.decompose(len(self.impacts) - 1)))
        execution_price = math.sqrt(price * new_price)
        for agent_id, order in retail_orders.items():
            agent = participating_agents[agent_id]
            agent.shares += order
            agent.cash -= order * execution_price
        for fund_id, order in fund_orders.items():
            fund = self.funds[fund_id]
            fund.shares += order
            fund.cash -= order * execution_price
            if fund.shares > -1e-9 and not fund.still_involed:
                fund.shares = 0.0
        self.market_maker_inventory -= net_flow
        self.market_maker_cash += net_flow * execution_price
        market.record_price(new_price)

        # mark to market: margin calls are executed on the next day
        new_calls = 0
        for fund in self.funds.values():
            if fund.shares < 0 and not fund.margin_called:
                equity = self.equity(fund, new_price)
                if p.margin_calls and equity < p.maintenance_margin * (-fund.shares) * new_price:
                    fund.margin_called = True
                    new_calls += 1
                    if equity < 0:
                        self.funds_bankrupt += 1
        if self.restricted_days_left > 0:
            self.restricted_days_left -= 1

        return {
            'retail_flow': retail_flow / self.float_shares,
            'short_sales': short_sales / self.float_shares,
            'voluntary_covers': voluntary / self.float_shares,
            'forced_covers': forced / self.float_shares,
            'short_interest': self.total_short() / self.float_shares,
            'retail_holdings': self.retail_holdings() / self.float_shares,
            'market_maker_inventory': self.market_maker_inventory / self.float_shares,
            'margin_calls': new_calls,
            'new_yolo': new_yolo,
            'prospect_margin': float(np.mean(prospect_margins)) if prospect_margins else float('nan'),
            'share_wanting_out': float(np.mean(wants_out)) if wants_out else float('nan'),
            'demand_retail': retail_flow,
            'demand_institutional': fund_flow,
        }
