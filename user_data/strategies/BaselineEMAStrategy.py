# pragma pylint: disable=missing-docstring, invalid-name, pointless-string-statement
# flake8: noqa: F401
# isort: skip_file
# --- Do not remove these libs ---
from freqtrade.strategy.interface import IStrategy
from typing import Dict, List
from functools import reduce

import talib.abstract as ta
import pandas_ta as pta
from pandas import DataFrame
import numpy as np
import pandas as pd
from datetime import datetime
from freqtrade.strategy import (BooleanParameter, CategoricalParameter, DecimalParameter,
                                IStrategy, IntParameter, RealParameter, merge_informative_pair)

# --------------------------------
# Add your lib to import here
import talib.abstract as ta
import freqtrade.vendor.qtpylib.indicators as qtpylib


class BaselineEMAStrategy(IStrategy):
    """
    Phase 1: Baseline EMA Crossover Strategy
    
    This strategy implements a simple EMA(50) x EMA(200) crossover system
    for BTC/USDT on the 1-hour timeframe. This serves as the baseline
    benchmark for our ML risk overlay research.
    
    Strategy Logic:
    - LONG Entry: EMA(50) crosses above EMA(200)
    - EXIT: EMA(50) crosses below EMA(200) OR protective stops
    - No shorting, one position at a time
    - Fixed protective stop-loss and take-profit for risk management
    """
    
    # Strategy interface version - allow new iterations of the strategy
    INTERFACE_VERSION = 3

    # Optimal timeframe for the strategy.
    timeframe = '1h'

    # Can this strategy go short?
    can_short: bool = False

    # Minimal ROI designed for the strategy.
    minimal_roi = {
        "0": 0.12,   # 12% profit target
        "60": 0.08,  # After 1 hour, 8%
        "240": 0.05, # After 4 hours, 5%
        "720": 0.03  # After 12 hours, 3%
    }

    # Optimal stoploss designed for the strategy
    stoploss = -0.025  # 2.5% protective stop-loss (tighter)

    # Trailing stoploss
    trailing_stop = False

    # Run "populate_indicators" only for new candle
    process_only_new_candles = True

    # These values can be overridden in the "ask_strategy" section in the config
    use_exit_signal = True
    exit_profit_only = False
    ignore_roi_if_entry_signal = False

    # Number of candles the strategy requires before producing valid signals
    startup_candle_count: int = 250  # Need enough for EMA(200) + buffer

    # Strategy parameters - fixed for baseline consistency
    ema_short_period = 50
    ema_long_period = 200
    
    def informative_pairs(self):
        """
        Define additional, informative pair/interval combinations to be cached from the exchange.
        These pairs will automatically be available in ohlcv in populate_indicators.
        """
        return []

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        Adds several different TA indicators to the given DataFrame
        
        Performance Notes:
        For the best performance be frugal on the number of indicators
        you are using. Let uncomment only the indicator you are using in your strategies
        or your hyperopt configuration, otherwise you will waste your memory and CPU usage.
        :param dataframe: Dataframe with data from the exchange
        :param metadata: Additional information, like the currently traded pair
        :return: a Dataframe with all mandatory indicators for the strategies
        """

        # EMA indicators for crossover strategy
        dataframe['ema_short'] = ta.EMA(dataframe, timeperiod=self.ema_short_period)
        dataframe['ema_long'] = ta.EMA(dataframe, timeperiod=self.ema_long_period)
        
        # Add previous values for crossover detection
        dataframe['ema_short_prev'] = dataframe['ema_short'].shift(1)
        dataframe['ema_long_prev'] = dataframe['ema_long'].shift(1)

        # Volume and momentum indicators
        dataframe['volume_mean'] = dataframe['volume'].rolling(20).mean()
        
        # Add RSI for momentum confirmation
        dataframe['rsi'] = ta.RSI(dataframe, timeperiod=14)
        
        # EMA spread percentage for trend strength
        dataframe['ema_spread_pct'] = ((dataframe['ema_short'] - dataframe['ema_long']) / dataframe['ema_long']) * 100

        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        Based on TA indicators, populates the entry signal for the given dataframe
        :param dataframe: DataFrame populated with indicators
        :param metadata: Additional information, like the currently traded pair
        :return: DataFrame with entry columns populated
        """
        
        # EMA Crossover Logic with moderate momentum confirmation:
        # Enter LONG when EMA(50) crosses above EMA(200) with RSI confirmation
        dataframe.loc[
            (
                (dataframe['ema_short_prev'] <= dataframe['ema_long_prev']) &  # Was below or equal
                (dataframe['ema_short'] > dataframe['ema_long']) &            # Now above
                (dataframe['volume'] > dataframe['volume_mean'] * 0.6) &      # Moderate volume threshold
                (dataframe['rsi'] > 45) &                                    # Moderate momentum confirmation 
                (dataframe['rsi'] < 85)                                      # Not severely overbought
            ),
            'enter_long'] = 1

        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        Based on TA indicators, populates the exit signal for the given dataframe
        :param dataframe: DataFrame populated with indicators
        :param metadata: Additional information, like the currently traded pair
        :return: DataFrame with exit columns populated
        """
        
        # EMA Crossover Exit Logic:
        # Exit LONG when EMA(50) crosses below EMA(200)
        # Condition: Previous period EMA_short >= EMA_long AND current period EMA_short < EMA_long
        dataframe.loc[
            (
                (dataframe['ema_short_prev'] >= dataframe['ema_long_prev']) &  # Was above or equal
                (dataframe['ema_short'] < dataframe['ema_long'])               # Now below
            ),
            'exit_long'] = 1

        return dataframe

    def leverage(self, pair: str, current_time: datetime, current_rate: float,
                 proposed_leverage: float, max_leverage: float, entry_tag: str, side: str,
                 **kwargs) -> float:
        """
        Customize leverage for each new trade. This method is only called in futures mode.

        :param pair: Pair that's currently analyzed
        :param current_time: datetime object, containing the current datetime
        :param current_rate: Rate, calculated based on pricing settings in exit_pricing.
        :param proposed_leverage: A leverage proposed by the bot.
        :param max_leverage: Max leverage allowed on this pair
        :param entry_tag: Optional entry_tag (buy_tag) if provided with the buy signal.
        :param side: 'long' or 'short' - indicating the direction of the proposed trade
        :return: A leverage amount, which will be capped at max_leverage.
        """
        return 1.0  # No leverage for spot trading baseline

    def custom_stoploss(self, pair: str, trade: 'Trade', current_time: datetime,
                        current_rate: float, current_profit: float, **kwargs) -> float:
        """
        Custom stoploss logic, returning the new distance relative to current_rate (as ratio).
        e.g. returning -0.05 would create a stoploss 5% below current_rate.
        The custom stoploss can never be below self.stoploss, which serves as a hard maximum loss.

        For full documentation please go to https://www.freqtrade.io/en/latest/strategy-customization/

        When not implemented by a strategy, returns the initial stoploss value
        Only called when use_custom_stoploss is set to True.

        :param pair: Pair that's currently analyzed
        :param trade: trade object.
        :param current_time: datetime object, containing the current datetime
        :param current_rate: Rate, calculated based on pricing settings in exit_pricing.
        :param current_profit: Current profit (as ratio), calculated based on current_rate.
        :param **kwargs: Ensure to keep this here so updates to this won't break your strategy.
        :return: New stoploss value, always relative to the current rate
        """
        # Use the fixed stoploss from the strategy configuration
        return self.stoploss

    def confirm_trade_entry(self, pair: str, order_type: str, amount: float, rate: float,
                           time_in_force: str, current_time: datetime, entry_tag: str, 
                           side: str, **kwargs) -> bool:
        """
        Called right before placing a buy order.
        Timing: This method is called after all other entry checks are passed.

        When not implemented by a strategy, returns True (always confirming).

        :param pair: Pair that's about to be bought/shorted.
        :param order_type: Order type (as configured in order_types). usually limit or market.
        :param amount: Amount in target (quote) currency that's going to be traded.
        :param rate: Rate that's going to be used when using limit orders
        :param time_in_force: Time in force. Defaults to GTC (Good-till-cancelled).
        :param current_time: datetime object, containing the current datetime
        :param entry_tag: Optional entry_tag (buy_tag) if provided with the buy signal.
        :param side: 'long' or 'short' - indicating the direction of the proposed trade
        :param **kwargs: Ensure to keep this here so updates to this won't break your strategy.
        :return: bool - When True is returned, then the buy-order is placed on the exchange.
                       When False is returned, then the buy-order is cancelled.
        """
        # For baseline strategy, always confirm entries (no ML veto yet)
        return True

    def confirm_trade_exit(self, pair: str, trade: 'Trade', order_type: str, amount: float,
                          rate: float, time_in_force: str, exit_reason: str,
                          current_time: datetime, **kwargs) -> bool:
        """
        Called right before placing a regular exit order.
        Timing: This method is called after all other exit checks are passed.

        When not implemented by a strategy, returns True (always confirming).

        :param pair: Pair for trade that's about to be exited.
        :param trade: trade object.
        :param order_type: Order type (as configured in order_types). usually limit or market.
        :param amount: Amount in base currency that's going to be traded.
        :param rate: Rate that's going to be used when using limit orders
        :param time_in_force: Time in force. Defaults to GTC (Good-till-cancelled).
        :param exit_reason: Exit reason.
            Can be any of ['roi', 'stop_loss', 'stoploss_on_exchange', 'trailing_stop_loss',
                           'exit_signal', 'force_exit', 'emergency_exit']
        :param current_time: datetime object, containing the current datetime
        :param **kwargs: Ensure to keep this here so updates to this won't break your strategy.
        :return: bool - When True, then the exit-order is placed on the exchange.
                       When False, then the exit-order is cancelled.
        """
        # For baseline strategy, always confirm exits
        return True