#!/usr/bin/env python3
"""
Test script to validate the Enhanced EMA Strategy v2 with FeatureStore integration
"""

import sys
import os
from datetime import datetime, timedelta
from pathlib import Path
import numpy as np

# Add freqtrade paths for strategy import
freqtrade_user_data = Path(r"C:\Users\Matt\freqtrade\user_data")
sys.path.insert(0, str(freqtrade_user_data))

# Import the strategy
try:
    from strategies.BaselineEMAStrategy_Enhanced_v2 import BaselineEMAStrategy_Enhanced_v2
    print("✅ Successfully imported BaselineEMAStrategy_Enhanced_v2")
except ImportError as e:
    print(f"❌ Failed to import strategy: {e}")
    sys.exit(1)

def test_strategy_initialization():
    """Test strategy initialization and ML components"""
    print("\n" + "="*60)
    print("🧪 TESTING STRATEGY INITIALIZATION")
    print("="*60)
    
    # Mock config
    config = {
        'strategy': 'BaselineEMAStrategy_Enhanced_v2',
        'stake_amount': 100,
        'timeframe': '1h'
    }
    
    try:
        # Initialize strategy
        strategy = BaselineEMAStrategy_Enhanced_v2(config)
        print(f"✅ Strategy initialized successfully")
        
        # Check ML components
        print(f"   FeatureStore Ready: {strategy._feature_store_ready}")
        print(f"   Model Loaded: {strategy._model_loaded}")
        print(f"   Model Features: {len(strategy._model_features)}")
        
        if strategy._feature_store_ready:
            print(f"   FeatureStore: {strategy.feature_store}")
            
            # Test feature compatibility
            validation = strategy.feature_store.validate_model_compatibility(strategy._model_features)
            print(f"   Feature Compatibility: {validation['compatible']}")
            if not validation['compatible']:
                print(f"   Issues: {validation['issues']}")
        
        if strategy._model_loaded:
            print(f"   Model Type: {type(strategy.model).__name__}")
            
        return strategy
        
    except Exception as e:
        print(f"❌ Strategy initialization failed: {e}")
        return None

def test_feature_retrieval(strategy):
    """Test feature retrieval from FeatureStore"""
    print("\n" + "="*60)
    print("🧪 TESTING FEATURE RETRIEVAL")
    print("="*60)
    
    if not strategy._feature_store_ready:
        print("⚠️ FeatureStore not ready - skipping feature tests")
        return False
    
    # Test timestamps from 2023 data period
    test_timestamps = [
        datetime(2023, 6, 15, 12, 0, 0),   # Mid-year
        datetime(2023, 9, 1, 8, 0, 0),     # Late year
        datetime(2023, 12, 15, 16, 0, 0),  # End of year
    ]
    
    success_count = 0
    for i, timestamp in enumerate(test_timestamps, 1):
        print(f"\n📅 Test {i}: {timestamp}")
        
        try:
            features = strategy.feature_store.get_features_for_model(timestamp, strategy._model_features)
            
            if features is not None:
                print(f"   ✅ Retrieved features: {len(features)} dimensions")
                print(f"   📊 Feature range: [{np.min(features):.3f}, {np.max(features):.3f}]")
                print(f"   🔢 Sample features: {features[:5]}")  # First 5 features
                
                # Check for NaN/inf
                nan_count = np.sum(np.isnan(features))
                inf_count = np.sum(np.isinf(features))
                print(f"   🚨 NaN count: {nan_count}, Inf count: {inf_count}")
                
                if len(features) == 51:  # Model expects 51 features
                    success_count += 1
                else:
                    print(f"   ⚠️ Expected 51 features, got {len(features)}")
                    
            else:
                print(f"   ❌ No features returned for {timestamp}")
                
        except Exception as e:
            print(f"   ❌ Feature retrieval error: {e}")
    
    print(f"\n📈 Feature retrieval success: {success_count}/{len(test_timestamps)}")
    return success_count == len(test_timestamps)

def test_ml_prediction(strategy):
    """Test ML prediction pipeline"""
    print("\n" + "="*60)
    print("🧪 TESTING ML PREDICTION PIPELINE")
    print("="*60)
    
    if not (strategy._feature_store_ready and strategy._model_loaded):
        print("⚠️ ML components not ready - skipping ML tests")
        return False
    
    test_timestamp = datetime(2023, 8, 15, 14, 0, 0)
    print(f"📅 Testing prediction for: {test_timestamp}")
    
    try:
        # Get features
        features = strategy.feature_store.get_features_for_model(test_timestamp, strategy._model_features)
        if features is None:
            print("❌ Could not retrieve features")
            return False
            
        print(f"✅ Features retrieved: {len(features)} dimensions")
        
        # Test prediction (LightGBM specific)
        predictions = strategy.model.predict([features], num_iteration=strategy.model.best_iteration)
        
        # Handle multiclass vs binary prediction format
        if len(predictions[0]) == 3:  # Multiclass: [stop_loss, timeout, take_profit]
            prob_stop_loss = predictions[0][0]  # Class 0 = STOP_LOSS_HIT
            prob_timeout = predictions[0][1]    # Class 1 = TIMEOUT
            prob_take_profit = predictions[0][2] # Class 2 = TAKE_PROFIT
        else:
            # Fallback for binary classification
            prob_stop_loss = predictions[0]
            prob_timeout = 0.0
            prob_take_profit = 1.0 - prob_stop_loss
        
        print(f"🎯 ML Predictions:")
        print(f"   P(stop_loss): {prob_stop_loss:.3f}")
        print(f"   P(timeout): {prob_timeout:.3f}")
        print(f"   P(take_profit): {prob_take_profit:.3f}")
        print(f"   Total probability: {prob_stop_loss + prob_timeout + prob_take_profit:.3f}")
        
        # Test veto logic
        veto_threshold = strategy.veto_threshold
        would_veto = prob_stop_loss > veto_threshold
        print(f"🚫 Veto Decision:")
        print(f"   Threshold: {veto_threshold:.3f}")
        print(f"   Would veto: {would_veto}")
        
        return True
        
    except Exception as e:
        print(f"❌ ML prediction error: {e}")
        return False

def main():
    """Main test execution"""
    print("🚀 ENHANCED EMA STRATEGY V2 VALIDATION TEST")
    print("="*80)
    
    # Test 1: Strategy initialization
    strategy = test_strategy_initialization()
    if strategy is None:
        print("\n❌ CRITICAL: Strategy initialization failed")
        return
    
    # Test 2: Feature retrieval
    features_ok = test_feature_retrieval(strategy)
    
    # Test 3: ML prediction
    ml_ok = test_ml_prediction(strategy)
    
    # Summary
    print("\n" + "="*80)
    print("📊 VALIDATION SUMMARY")
    print("="*80)
    print(f"✅ Strategy Initialization: {'PASS' if strategy else 'FAIL'}")
    print(f"✅ FeatureStore Integration: {'PASS' if strategy._feature_store_ready else 'FAIL'}")
    print(f"✅ Model Loading: {'PASS' if strategy._model_loaded else 'FAIL'}")
    print(f"✅ Feature Retrieval: {'PASS' if features_ok else 'FAIL'}")
    print(f"✅ ML Prediction Pipeline: {'PASS' if ml_ok else 'FAIL'}")
    
    all_tests_pass = all([
        strategy is not None,
        strategy._feature_store_ready,
        strategy._model_loaded,
        features_ok,
        ml_ok
    ])
    
    print(f"\n🎯 OVERALL RESULT: {'✅ ALL TESTS PASS' if all_tests_pass else '❌ SOME TESTS FAILED'}")
    
    if all_tests_pass:
        print("\n🚀 Enhanced Strategy v2 is ready for threshold calibration!")
    else:
        print("\n⚠️ Fix issues before proceeding to threshold calibration")

if __name__ == "__main__":
    main()