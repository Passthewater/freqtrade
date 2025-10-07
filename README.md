# ML Trading Strategies - Freqtrade Implementation

**Repository**: Enhanced EMA Strategy with ML Risk Overlay  
**Platform**: Freqtrade  
**Status**: Production-Ready (Phase 2 Complete)  

## 🎯 Project Overview

This repository contains the **freqtrade implementation** of ML-enhanced trading strategies, featuring the Enhanced EMA Strategy with ML Risk Overlay. The project demonstrates professional integration of machine learning models with traditional technical analysis for algorithmic trading.

### 🏗️ Architecture Overview

```
Enhanced EMA Strategy
├── Baseline EMA Crossover (Traditional TA)
├── ML Risk Overlay (LightGBM Model)
├── FeatureStore Integration (External: Mtrainer repo)
└── Professional Monitoring & Logging
```

## 📁 Repository Structure

```
mtest/
├── user_data/
│   ├── strategies/
│   │   └── BaselineEMAStrategy.py          # Core EMA crossover strategy
│   └── configs/
│       ├── config_baseline_ema.json        # Baseline strategy config
│       └── config_baseline_ema_enhanced.json # Enhanced strategy config
├── archives/
│   └── enhanced_ema_v2_20251006_232426/    # Complete Phase 2 archive
│       ├── strategies/                      # Archived Enhanced strategy v2
│       ├── tests/                          # Integration test suite
│       ├── documentation/                  # Technical reports
│       └── configs/                        # Strategy configurations
├── calibrate_veto_threshold.py             # ML threshold calibration system
├── ARCHIVE_STATUS.md                       # Archive management documentation
└── README.md                              # This file
```

## 🚀 Key Features

### ✅ **Baseline EMA Strategy**
- **Signal Logic**: EMA(50) crosses above EMA(200) with momentum confirmation
- **Risk Management**: 2.5% stop-loss, progressive ROI targets
- **Performance**: Proven baseline with Sharpe ratio validation
- **Status**: Production-ready, backtested on 2023 data

### ✅ **Enhanced Strategy with ML Overlay** (Archived)
- **ML Integration**: LightGBM triple barrier classification
- **Risk Overlay**: Real-time P(stop_loss) prediction and veto system
- **Architecture**: Clean separation between trading logic and ML features
- **Status**: Production-ready, archived after successful Phase 2 completion

### ✅ **Calibration System**
- **Threshold Optimization**: Automated testing of veto thresholds (0.40-0.65)
- **Performance Analysis**: Sharpe ratio improvement tracking
- **Systematic Testing**: Comprehensive backtesting on calibration periods
- **Status**: Ready for strategy optimization

## 📊 Strategy Performance Summary

### Baseline EMA Strategy
- **Timeframe**: 1-hour candles
- **Markets**: Cryptocurrency (BTC/USDT tested)
- **Risk Profile**: Conservative with 2.5% stop-loss
- **Validation**: Successful 2023 backtesting (Sharpe: 0.81)

### Enhanced ML Strategy (Archived)
- **ML Model**: LightGBM with 51 features
- **Risk Behavior**: Highly conservative (effective trade filtering)
- **Integration**: Professional FeatureStore architecture
- **Result**: Successful Phase 2 completion with production-ready code

## 🔗 Dependencies & Integration

### **External Dependencies**
- **FeatureStore**: Located in separate [Mtrainer repository](https://github.com/Passthewater/Mtrainer)
- **ML Model**: LightGBM triple barrier classification model
- **Feature Data**: 59-feature dataset (TBSR + Baseline + Derivatives)

### **Freqtrade Requirements**
- Python 3.12+
- Freqtrade framework
- Standard TA libraries (talib, pandas, numpy)

## 📈 Business Value & Achievements

### ✅ **Phase 2 Accomplishments**
1. **Production-Grade ML Integration** - Professional architecture with clean separation of concerns
2. **Risk Management Excellence** - ML model effectively filters high-risk trading opportunities
3. **Enterprise-Level Code Quality** - Comprehensive error handling, logging, and monitoring
4. **Scalable Architecture** - FeatureStore pattern supports multiple strategies and models
5. **Complete Documentation** - Professional technical documentation and validation

### 🎯 **Strategic Insights**
- **Conservative ML Behavior**: Model prioritizes capital preservation over trade frequency
- **Effective Risk Filtering**: Successfully identifies high stop-loss probability scenarios
- **Professional Implementation**: Enterprise-grade code ready for production deployment
- **Proven Architecture**: Reusable pattern for future ML trading strategies

## 🗃️ Archive Information

### Enhanced EMA Strategy v2 Archive
- **Location**: `archives/enhanced_ema_v2_20251006_232426/`
- **Status**: Complete production-ready implementation
- **Contents**: Strategy files, tests, documentation, configurations
- **Restoration**: Full instructions available in archive README

### Why Archived?
The Enhanced EMA Strategy v2 represents a **complete, successful Phase 2 implementation**. It has been archived to:
- Preserve the production-ready ML integration
- Maintain clean development environment
- Document proven architecture pattern
- Enable future restoration when needed

## 🔧 Getting Started

### **For Baseline Trading**
1. Use `user_data/strategies/BaselineEMAStrategy.py`
2. Configure with `user_data/configs/config_baseline_ema.json`
3. Run standard freqtrade backtesting/live trading

### **For ML-Enhanced Trading**
1. Set up [Mtrainer repository](https://github.com/Passthewater/Mtrainer) for FeatureStore
2. Restore Enhanced strategy from `archives/enhanced_ema_v2_20251006_232426/`
3. Follow restoration guide in archive README
4. Use calibration system for threshold optimization

### **For Strategy Development**
1. Study archived Enhanced strategy architecture
2. Use FeatureStore pattern for new ML integrations
3. Follow established error handling and monitoring patterns
4. Leverage calibration system for optimization

## 📝 Documentation

- **Archive Status**: `ARCHIVE_STATUS.md` - Complete archive management guide
- **Phase 2 Report**: `archives/.../documentation/PHASE_2_COMPLETION_REPORT.md`
- **Integration Tests**: `archives/.../tests/test_enhanced_v2.py`
- **Architecture Guide**: Available in archive documentation

## 🤝 Related Repositories

- **[Mtrainer](https://github.com/Passthewater/Mtrainer)** - FeatureStore and ML model training infrastructure
- **mtest** (this repo) - Freqtrade strategy implementation and calibration

## 🎖️ Project Status

**✅ Phase 2: SUCCESSFULLY COMPLETED**

The Enhanced EMA Strategy with ML Risk Overlay project has successfully achieved all Phase 2 objectives:
- Production-grade ML integration
- Enterprise-level architecture
- Comprehensive testing and validation
- Professional documentation
- Effective risk management system

**Ready for**: Production deployment, live trading validation, or new strategy development using proven architecture patterns.

---

*This repository represents a complete, professional implementation of ML-enhanced trading strategies with freqtrade, ready for production use or further development.*