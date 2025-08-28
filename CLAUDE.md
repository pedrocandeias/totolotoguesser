# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

### Core Python Execution
```bash
# Run main prediction system
python3 unified_totoloto_predictor.py

# Generate multiple predictions with variations
python3 unified_totoloto_predictor.py -n 3 -k 5

# Check historical performance of generated keys
python3 unified_totoloto_predictor.py -k 10 --check-keys

# Validate a specific key
python3 unified_totoloto_predictor.py --check-key "7,14,21,28,35:7"

# Check all keys from a prediction file
python3 unified_totoloto_predictor.py --prediction-file "predictions/totoloto_predictions_YYYYMMDD_HHMMSS.json"
```

### Data Collection & Model Training
```bash
# Extract historical data from HTML
python3 totoloto_html_scraper.py

# Train neural network model
cd models && python3 model_training.py
```

### Dependencies Installation
```bash
# Required packages
pip install pandas numpy

# Optional but recommended for full functionality
pip install tensorflow scikit-learn scipy matplotlib
```

## Architecture Overview

### Core System Design
The project implements a unified lottery prediction system with four main components:

1. **Data Collection Pipeline** (`totoloto_html_scraper.py`)
   - Web scraper for historical Totoloto draw results
   - Extracts from winningnumbers.eu with configurable date ranges
   - Outputs structured CSV data to `data/scraped_totoloto_results.csv`

2. **Neural Network Training** (`models/model_training.py`)
   - Deep learning model for pattern recognition in historical draws
   - Uses TensorFlow/Keras with sequence-based learning (15-draw sequences)
   - Implements dropout layers, early stopping, and learning rate reduction
   - Saves trained model as `models/totoloto_model.keras`

3. **Unified Prediction Engine** (`unified_totoloto_predictor.py`)
   - Multi-strategy ensemble system combining four approaches:
     - **Frequency Analysis**: Historical number occurrence patterns
     - **Gap Analysis**: Overdue number detection based on appearance intervals
     - **Pattern Analysis**: Odd/even, high/low, consecutive number patterns
     - **Neural Network**: Deep learning predictions from trained model
   - Configurable strategy weights for ensemble voting
   - Key generation with intelligent variation algorithms

4. **Validation & Analysis System**
   - Historical key validation against complete draw database
   - Prize tier analysis and performance statistics
   - Batch key analysis with ranking and performance metrics

### Data Flow
```
HTML Source → Web Scraper → CSV Data → Model Training → Trained Model
                    ↓                           ↓
              Historical Analysis ←→ Unified Predictor → Predictions/Validation
```

### File Structure Patterns
- `data/`: Historical draw data in CSV format
- `models/`: Neural network training scripts and saved models
- `predictions/`: Generated prediction files with timestamps (JSON format)

### Key Classes & Functions
- `UnifiedTotolotoPredictor`: Main prediction engine with ensemble methods
- `TotolotoWebScraper`: Web scraping and data extraction functionality
- Strategy methods: `frequency_analysis()`, `gap_analysis()`, `pattern_analysis()`, `neural_prediction()`
- Validation methods: `check_key_performance()`, `validate_keys_against_history()`

### Configuration Parameters
The system supports extensive customization through command-line parameters:
- Strategy weights: `--frequency-weight`, `--gap-weight`, `--pattern-weight`, `--neural-weight`
- Generation parameters: `-n` (predictions), `-k` (key variations)
- Data sources: `--data-file`, `--model-path`
- Validation modes: `--check-keys`, `--check-key`, `--prediction-file`

### Totoloto Game Rules
- Main numbers: 5 from 1-49 (no duplicates)
- Lucky number: 1 from 1-13
- Draw schedule: Wednesdays and Saturdays
- Portuguese national lottery system

### Optional Dependencies Impact
- **TensorFlow**: Required for neural network predictions; falls back to statistical methods if unavailable
- **SciPy**: Enhanced statistical analysis; system degrades gracefully without it
- **Matplotlib**: Training visualization; only affects model training output plots