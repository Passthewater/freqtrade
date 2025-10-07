# pragma pylint: disable=missing-docstring, invalid-name, pointless-string-statement
# flake8: noqa: F401
# isort: skip_file
# --- Do not remove these libs ---
from freqtrade.strategy.interface import IStrategy
from typing import Dict, List, Optional
from functools import reduce

import talib.abstract as ta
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

# ML Model and FeatureStore imports
import joblib
import warnings
warnings.filterwarnings("ignore")

import sys
from pathlib import Path

# Add quants-lab to Python path for FeatureStore import
QUANTS_LAB_ROOT = Path(r"C:\Users\Matt\quants-lab")
if str(QUANTS_LAB_ROOT) not in sys.path:
    sys.path.insert(0, str(QUANTS_LAB_ROOT))

try:
    from FeatureStore import FeatureStore
    FEATURE_STORE_AVAILABLE = True
except ImportError as e:
    print(f"FeatureStore import failed: {e}")
    FEATURE_STORE_AVAILABLE = False
    FeatureStore = None


class BaselineEMAStrategy_Enhanced_v2(IStrategy):
    """
    Phase 2: Production Enhanced EMA Strategy with ML Risk Overlay
    
    This is the clean, production-grade version that uses the FeatureStore pattern
    for professional separation of concerns. The strategy focuses purely on trading
    logic while delegating all data engineering complexity to the FeatureStore.
    
    Architecture:
    - PRIMARY SIGNAL: EMA(50) crosses above EMA(200) with momentum confirmation
    - ML RISK OVERLAY: FeatureStore → Model_Combined → P(STOP_LOSS_HIT) → Veto Decision
    - CLEAN SEPARATION: Strategy logic vs. Data engineering (FeatureStore)
    - PRODUCTION READY: Professional error handling, logging, and monitoring
    
    This implements the final, production-grade approach for Phase 2 completion.
    """
    
    # Strategy interface version
    INTERFACE_VERSION = 3

    # Optimal timeframe for the strategy
    timeframe = '1h'

    # Can this strategy go short?
    can_short: bool = False

    # Minimal ROI - identical to baseline for apples-to-apples comparison
    minimal_roi = {
        "0": 0.12,   # 12% profit target
        "60": 0.08,  # After 1 hour, 8%
        "240": 0.05, # After 4 hours, 5%
        "720": 0.03  # After 12 hours, 3%
    }

    # Optimal stoploss - identical to baseline
    stoploss = -0.025  # 2.5% protective stop-loss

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

    # Strategy parameters - identical to baseline
    ema_short_period = 50
    ema_long_period = 200
    
    # ================================
    # ML MODEL CONFIGURATION 
    # ================================
    
    # VETO THRESHOLD - to be calibrated in Phase 2
    # This will be adjusted during threshold calibration (0.40 to 0.65)
    veto_threshold = 0.65  # Calibration threshold
    
    # Model's expected feature names (extracted from trained model - 51 features)
    # Note: This excludes derivatives features which weren't available during training
    _model_features = [
        # Baseline features (19)
        'RSI_14', 'MACD_12_26_9', 'ATR_14', 'SMA_50', 'ADX_14', 'BB_width',
        'return_24', 'volatility_24h', 'vwap', 'obv', 'day_sin',
        'funding_rate', 'funding_momentum_24', 'funding_rate_ma_24',
        'funding_rate_ma_72', 'funding_rate_ma_168', 'funding_price_divergence',
        'funding_extreme_high', 'funding_extreme_low',
        # TBSR features (32)
        'tbsr_instant', 'taker_buy_ratio', 'taker_sell_ratio',
        'tbsr_1h', 'tbsr_4h', 'tbsr_12h', 'tbsr_24h', 'tbsr_72h', 'tbsr_168h',
        'tbsr_vw_1h', 'tbsr_vw_4h', 'tbsr_vw_12h', 'tbsr_vw_24h', 'tbsr_vw_72h', 'tbsr_vw_168h',
        'taker_buy_pct_1h', 'taker_sell_pct_1h', 'taker_buy_pct_4h', 'taker_sell_pct_4h',
        'taker_buy_pct_12h', 'taker_sell_pct_12h', 'taker_buy_pct_24h', 'taker_sell_pct_24h',
        'taker_buy_pct_72h', 'taker_sell_pct_72h', 'taker_buy_pct_168h', 'taker_sell_pct_168h',
        'tbsr_24h_momentum', 'tbsr_72h_momentum', 'tbsr_168h_momentum',
        'tbsr_24h_zscore', 'tbsr_168h_zscore'
        # Note: Derivatives features excluded as model was trained without them
    ]
    
    def __init__(self, config: dict) -> None:
        super().__init__(config)
        
        # ML Components
        self.model = None
        self.feature_store = None
        self._model_loaded = False
        self._feature_store_ready = False
        
        # Class mapping for Model_Combined
        self._label_encoding = {
            0: 'stop_loss',    # Class 0 = stop-loss hit first (THIS IS WHAT WE VETO)
            1: 'timeout',      # Class 1 = time-out (80h limit)
            2: 'take_profit'   # Class 2 = take-profit hit first
        }
        
        # Performance tracking
        self.total_baseline_signals = 0
        self.total_vetoed_trades = 0
        self.total_allowed_trades = 0
        self.ml_prediction_errors = 0
        
        # Initialize ML components
        self._initialize_ml_components()
        
    def _initialize_ml_components(self):
        """Initialize ML model and FeatureStore"""
        try:
            # Initialize FeatureStore
            if FEATURE_STORE_AVAILABLE:
                self.feature_store = FeatureStore()
                
                # Validate feature compatibility
                validation = self.feature_store.validate_model_compatibility(self._model_features)
                if not validation['compatible']:
                    self._log_message(f"WARNING: Feature compatibility issues: {validation['issues']}")
                else:
                    self._log_message("SUCCESS: FeatureStore features are compatible with model expectations")
                
                self._feature_store_ready = True
                self._log_message(f"SUCCESS: FeatureStore initialized: {self.feature_store}")
            else:
                self._log_message("ERROR: FeatureStore not available - ML overlay will be disabled")
                return
            
            # Load ML model
            model_path = QUANTS_LAB_ROOT / "models" / "lightgbm" / "triple_barrier" / "lightgbm_triple_barrier_20251006_152811.joblib"
            if model_path.exists():
                model_data = joblib.load(str(model_path))
                
                # Handle different model formats
                if isinstance(model_data, dict) and 'model' in model_data:
                    self.model = model_data['model']
                else:
                    self.model = model_data
                
                self._model_loaded = True
                self._log_message(f"SUCCESS: Model_Combined loaded successfully from {model_path.name}")
            else:
                self._log_message(f"ERROR: Model file not found: {model_path}")
                
        except Exception as e:
            self._log_message(f"ERROR: ML initialization failed: {str(e)}")
            self._feature_store_ready = False
            self._model_loaded = False
    
    def _log_message(self, message: str):
        """Log message with fallback for different environments"""
        try:
            if hasattr(self, 'dp') and self.dp:
                self.dp.send_msg(message)
            else:
                print(f"[{datetime.now().strftime('%H:%M:%S')}] {message}")
        except:
            print(f"[{datetime.now().strftime('%H:%M:%S')}] {message}")

    def informative_pairs(self):
        """
        Define additional, informative pair/interval combinations to be cached from the exchange.
        These pairs will automatically be available in ohlcv in populate_indicators.
        """
        return []

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        Adds several different TA indicators to the given DataFrame
        
        This version only calculates the minimal indicators needed for the baseline
        EMA crossover logic. All ML features are handled by the FeatureStore.
        """

        # ================================
        # BASELINE EMA INDICATORS ONLY
        # ================================
        
        # EMA indicators for crossover strategy
        dataframe['ema_short'] = ta.EMA(dataframe, timeperiod=self.ema_short_period)
        dataframe['ema_long'] = ta.EMA(dataframe, timeperiod=self.ema_long_period)
        
        # Add previous values for crossover detection
        dataframe['ema_short_prev'] = dataframe['ema_short'].shift(1)
        dataframe['ema_long_prev'] = dataframe['ema_long'].shift(1)

        # Volume and momentum indicators for baseline signal
        dataframe['volume_mean'] = dataframe['volume'].rolling(20).mean()
        dataframe['rsi'] = ta.RSI(dataframe, timeperiod=14)
        
        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        Based on TA indicators, populates the entry signal for the given dataframe
        
        This implements the BASELINE EMA crossover logic without ML veto.
        The ML veto logic is handled in confirm_trade_entry().
        """
        
        # EMA Crossover Logic with moderate momentum confirmation:
        # Enter LONG when EMA(50) crosses above EMA(200) with RSI confirmation
        baseline_conditions = (
            (dataframe['ema_short_prev'] <= dataframe['ema_long_prev']) &  # Was below or equal
            (dataframe['ema_short'] > dataframe['ema_long']) &            # Now above
            (dataframe['volume'] > dataframe['volume_mean'] * 0.6) &      # Moderate volume threshold
            (dataframe['rsi'] > 45) &                                    # Moderate momentum confirmation 
            (dataframe['rsi'] < 85)                                      # Not severely overbought
        )
        
        dataframe.loc[baseline_conditions, 'enter_long'] = 1
        
        # Track baseline signal generation
        baseline_signals = baseline_conditions.sum()
        self.total_baseline_signals += baseline_signals
        
        if baseline_signals > 0:
            self._log_message(f"SIGNAL: Baseline generated {baseline_signals} EMA crossover signals")

        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        Based on TA indicators, populates the exit signal for the given dataframe
        
        This logic is identical to the baseline strategy.
        """
        
        # EMA Crossover Exit Logic:
        # Exit LONG when EMA(50) crosses below EMA(200)
        dataframe.loc[
            (
                (dataframe['ema_short_prev'] >= dataframe['ema_long_prev']) &  # Was above or equal
                (dataframe['ema_short'] < dataframe['ema_long'])               # Now below
            ),
            'exit_long'] = 1

        return dataframe

    def confirm_trade_entry(self, pair: str, order_type: str, amount: float, rate: float,
                           time_in_force: str, current_time: datetime, entry_tag: str, 
                           side: str, **kwargs) -> bool:
        """
        ================================
        🧠 PRODUCTION ML RISK OVERLAY
        ================================
        
        This is the clean, production implementation of the ML veto logic using
        the FeatureStore pattern for professional data separation.
        
        Flow:
        1. Baseline strategy generates signal (populate_entry_trend)
        2. FeatureStore provides features for current timestamp  
        3. Model_Combined predicts P(STOP_LOSS_HIT)
        4. IF P(STOP_LOSS_HIT) > veto_threshold THEN veto trade
        5. ELSE allow trade with performance tracking
        """
        
        # Check if ML components are ready
        if not (self._feature_store_ready and self._model_loaded):
            self._log_message("WARNING: ML components not ready - allowing trade (fallback mode)")
            return True
        
        try:
            # Get model-specific features from FeatureStore for current timestamp
            features = self.feature_store.get_features_for_model(current_time, self._model_features)
            
            if features is None:
                self._log_message(f"WARNING: No features available for {current_time} - allowing trade")
                return True
            
            # Get ML prediction (LightGBM returns probabilities for multiclass)
            predictions = self.model.predict([features], num_iteration=self.model.best_iteration)
            # For multiclass, LightGBM returns class probabilities
            if len(predictions[0]) == 3:  # Multiclass case: [stop_loss, timeout, take_profit]
                prob_stop_loss = predictions[0][0]  # Class 0 = STOP_LOSS_HIT
            else:
                # Fallback: treat as binary classification
                prob_stop_loss = predictions[0]
            
            # ================================
            # VETO DECISION LOGIC
            # ================================
            
            if prob_stop_loss > self.veto_threshold:
                # VETO: High probability of hitting stop-loss
                self.total_vetoed_trades += 1
                self._log_message(
                    f"VETO: TRADE VETOED by ML Risk Overlay\n"
                    f"Pair: {pair}\n"
                    f"P(stop_loss): {prob_stop_loss:.3f} > {self.veto_threshold:.3f}\n"
                    f"Veto Rate: {self.total_vetoed_trades}/{self.total_baseline_signals} "
                    f"({self.total_vetoed_trades/max(1,self.total_baseline_signals)*100:.1f}%)"
                )
                return False  # Veto the trade
            else:
                # ALLOW: Low probability of hitting stop-loss
                self.total_allowed_trades += 1
                self._log_message(
                    f"ALLOW: TRADE ALLOWED by ML Risk Overlay\n"
                    f"Pair: {pair}\n"
                    f"P(stop_loss): {prob_stop_loss:.3f} <= {self.veto_threshold:.3f}\n"
                    f"Allow Rate: {self.total_allowed_trades}/{self.total_baseline_signals} "
                    f"({self.total_allowed_trades/max(1,self.total_baseline_signals)*100:.1f}%)"
                )
                return True   # Allow the trade
                
        except Exception as e:
            self.ml_prediction_errors += 1
            self._log_message(f"ERROR: ML prediction error: {str(e)} - allowing trade (fallback)")
            return True  # Default to allowing trade if ML fails
        
        # Default fallback
        return True

    def leverage(self, pair: str, current_time: datetime, current_rate: float,
                 proposed_leverage: float, max_leverage: float, entry_tag: str, side: str,
                 **kwargs) -> float:
        """Customize leverage for each new trade."""
        return 1.0  # No leverage for spot trading

    def custom_stoploss(self, pair: str, trade: 'Trade', current_time: datetime,
                        current_rate: float, current_profit: float, **kwargs) -> float:
        """Custom stoploss logic - identical to baseline for fair comparison"""
        return self.stoploss

    def confirm_trade_exit(self, pair: str, trade: 'Trade', order_type: str, amount: float,
                          rate: float, time_in_force: str, exit_reason: str,
                          current_time: datetime, **kwargs) -> bool:
        """Always confirm exits - no ML intervention on exit decisions"""
        return True
    
    def bot_loop_start(self, current_time: datetime, **kwargs) -> None:
        """
        Called at the start of each bot loop iteration (every few seconds in live mode)
        Use this for periodic logging of ML performance metrics
        """
        # Log performance stats periodically (every 100 baseline signals)
        if self.total_baseline_signals > 0 and self.total_baseline_signals % 25 == 0:
            total_requests = self.total_allowed_trades + self.total_vetoed_trades
            if total_requests > 0:
                allow_rate = (self.total_allowed_trades / total_requests) * 100
                veto_rate = (self.total_vetoed_trades / total_requests) * 100
                
                # Get FeatureStore cache stats
                cache_stats = self.feature_store.get_cache_stats() if self.feature_store else {}
                
                self._log_message(
                    f"STATS: ML Performance Summary:\n"
                    f"  Baseline Signals: {self.total_baseline_signals}\n"
                    f"  Allowed: {self.total_allowed_trades} ({allow_rate:.1f}%)\n"
                    f"  Vetoed: {self.total_vetoed_trades} ({veto_rate:.1f}%)\n"
                    f"  ML Errors: {self.ml_prediction_errors}\n"
                    f"  Cache Hit Rate: {cache_stats.get('hit_rate_pct', 0):.1f}%"
                )
