# TotolotoGuesser

A comprehensive AI-powered prediction system for Portugal's Totoloto lottery game with neural network support and key validation.

## Game Rules

**Totoloto** is Portugal's national lottery where players:
- Choose **5 numbers** from 1 to 49
- Choose **1 Lucky Number** from 1 to 13
- Draws occur on **Wednesdays and Saturdays**

## Files

### Core Components

- **`totoloto_html_scraper.py`** - Extracts historical draw results from HTML files
- **`unified_totoloto_predictor.py`** - Main prediction system with multiple AI strategies
- **`models/model_training.py`** - Neural network training script for deep learning predictions
- **`models/totoloto_model.keras`** - Trained neural network model (generated after training)

## Setup & Usage

### 1. Data Collection
First, obtain a Totoloto HTML file with historical results and name it `totoloto_response.html`

### 2. Extract Historical Data
```bash
cd totolotoguesser
python3 totoloto_html_scraper.py
```
This creates `data/scraped_totoloto_results.csv` with historical draw data.

### 3. Train Neural Network (Optional but Recommended)
```bash
cd models
python3 model_training.py
```
This trains a neural network model using historical data and saves it as `totoloto_model.keras`.

### 4. Generate Predictions
```bash
# Basic prediction
python3 unified_totoloto_predictor.py

# Generate 3 predictions with 5 key variations each
python3 unified_totoloto_predictor.py --num-predictions=3 --num-keys=5

# Generate and validate keys against historical data
python3 unified_totoloto_predictor.py --num-keys=10 --check-keys

# Check a specific key against historical data
python3 unified_totoloto_predictor.py --check-key="2,3,4,5,6:1"

# Check your lucky numbers
python3 unified_totoloto_predictor.py --check-key="7,14,21,28,35:7"

# Check all keys from a saved prediction file
python3 unified_totoloto_predictor.py --prediction-file="predictions/totoloto_predictions_20231128_143022.json"

# Check a specific key from a prediction file
python3 unified_totoloto_predictor.py --prediction-file="predictions/totoloto_predictions_20231128_143022.json" --check-key="7,14,21,28,35:7"

# Advanced usage with custom weights
python3 unified_totoloto_predictor.py --num-predictions=2 --num-keys=3 --neural-weight=40 --frequency-weight=35 --check-keys
```

## Command Line Options

```bash
python3 unified_totoloto_predictor.py -h
```

### Main Parameters
- `-n, --num-predictions` - Number of predictions to generate (default: 1)
- `-k, --num-keys` - Number of key variations per prediction (default: 1)
- `-d, --data-file` - Path to CSV data file (default: data/scraped_totoloto_results.csv)
- `--check-keys` - Validate generated keys against historical data
- `--check-key` - Check a specific key (format: main1,main2,main3,main4,main5:lucky)
- `--prediction-file` - Check keys from a saved prediction JSON file
- `--model-path` - Path to neural network model (default: models/totoloto_model.keras)

### Strategy Weights
- `--frequency-weight` - Weight for frequency analysis (default: 30.0)
- `--gap-weight` - Weight for gap analysis (default: 25.0)
- `--pattern-weight` - Weight for pattern analysis (default: 20.0)
- `--neural-weight` - Weight for neural network (default: 25.0)

## AI Prediction Strategies

The system uses 4 sophisticated prediction strategies:

1. **🔢 Frequency Analysis** - Analyzes historical frequency patterns of numbers
2. **⏰ Gap Analysis** - Identifies overdue numbers based on appearance intervals
3. **🔍 Pattern Analysis** - Detects common number patterns (odd/even, high/low, consecutive)
4. **🧠 Neural Network** - Deep learning model trained on historical data patterns

## Key Features

### 🔑 Multiple Key Generation
- Generate multiple key variations from base predictions
- Smart variation algorithm that maintains statistical relevance
- Configurable number of keys per prediction

### ✅ Historical Validation
- Validate any key against complete historical database
- **Specific key checking** - Test your own numbers with `--check-key`
- **Prediction file validation** - Check all keys from saved prediction files
- **Batch analysis** - Analyze multiple keys and rank performance
- Detailed match statistics (exact matches, partial matches)
- **Prize tier analysis** - See all prize levels your key would have won
- Highlight significant historical performance
- Recent match analysis with date tracking

### 🎯 Weighted Ensemble
- Combines all strategies using configurable weights
- Intelligent voting system for final number selection
- Customizable strategy emphasis based on user preference

## Output

### 📊 Console Output
- Real-time strategy analysis and individual predictions
- Generated keys with validation results (if enabled)
- Match statistics and historical performance
- Summary with total keys and highlights

### 💾 JSON Files
Predictions are saved in the `predictions/` folder with:
- All generated keys and variations
- Individual strategy predictions and weights
- Historical validation statistics (if enabled)
- Timestamps and metadata
- Base ensemble predictions

### 🔍 Validation Results
When using `--check-keys`:
- **Exact matches** ✨ - Keys that would have won historically
- **Significant matches** ⭐ - Keys with 4+ main number matches
- **Recent performance** - Latest draws with 3+ matches
- **Statistical breakdown** - Complete match frequency analysis

## Example Output

### Prediction Generation
```
🎯 Unified Totoloto Predictor System
==================================================
🧠 Neural model loaded from: models/totoloto_model.keras

🔑 Key #1: [7, 12, 23, 34, 45] + Lucky: 8
🔑 Key #2: [5, 12, 23, 34, 48] + Lucky: 8
🔑 Key #3: [7, 15, 23, 34, 45] + Lucky: 11

📊 Total keys generated: 3
💾 Results saved to: predictions/totoloto_predictions_20231128_143022.json
```

### Specific Key Validation
```bash
python3 unified_totoloto_predictor.py --check-key="7,14,21,28,35:7"
```
```
🎯 Checking Specific Key Against Historical Data
==================================================
🔍 Checking key: [7, 14, 21, 28, 35] + Lucky: 7

📊 Match Statistics:
  Exact matches (5+1): 0
  5 main numbers: 2
  4 main numbers: 8
  3 main numbers: 45
  2 main numbers: 156
  1 main number: 280

🏆 Prize Tier Performance:
   1st Prize (5+1): 0 times
   2nd Prize (5+0): 2 times
   3rd Prize (4+1): 1 times
   4th Prize (4+0): 7 times
   5th Prize (3+1): 8 times
   6th Prize (3+0): 37 times

📊 Overall Statistics:
   Total draws analyzed: 1450
   Any prize won: 55 times
   Hit rate: 3.79%
```

### Prediction File Validation
```bash
python3 unified_totoloto_predictor.py --prediction-file="predictions/totoloto_predictions_20231128_143022.json"
```
```
🎯 Checking All Keys from Prediction File
📁 File: predictions/totoloto_predictions_20231128_143022.json
==================================================
📁 Loaded 15 keys from prediction file

🔑 Key #1: Pred 1.1 - [7, 12, 23, 34, 45] + Lucky: 8
   ✓ Good: 12 prizes, 4.2% hit rate

🔑 Key #2: Pred 1.2 - [5, 12, 23, 34, 48] + Lucky: 8  
   ⭐ Strong performer: 5 x 4-match, 6.1% hit rate

🔑 Key #3: Pred 1.3 - [2, 15, 28, 39, 47] + Lucky: 11
   🎉 WINNER! 1 exact match(es)

📊 File Summary:
   Total keys analyzed: 15
   Winning keys (5+1): 1
   Strong performers: 3

🏆 Top Performing Keys:
   🎉 Pred 1.3: [2, 15, 28, 39, 47] + Lucky: 11
      💰 1 jackpot win(s)
   ⭐ Pred 1.2: [5, 12, 23, 34, 48] + Lucky: 8
      🎯 5 x 4-match, 18 total prizes
```

## Dependencies

### Required
```bash
pip install pandas numpy
```

### Recommended (for full functionality)
```bash
pip install tensorflow scikit-learn scipy matplotlib
```

**Package Details:**
- **pandas & numpy** - Data processing and analysis
- **tensorflow** - Neural network predictions (highly recommended)
- **scikit-learn** - Data preprocessing and scaling
- **scipy** - Advanced statistical analysis
- **matplotlib** - Training visualization plots

## Neural Network Training

The neural network model provides significant prediction improvements:

- **Architecture**: Deep neural network with dropout layers
- **Training**: Uses 15-draw sequences to predict next draw
- **Features**: Normalized input (0-1 range) with proper scaling
- **Performance**: Early stopping prevents overfitting
- **Output**: Produces probability distributions for number selection

Training typically takes 5-10 minutes and automatically saves the best model.

## Game Information

- **Main Numbers**: 5 from 1-49 (no duplicates)
- **Lucky Number**: 1 from 1-13
- **Draw Days**: Wednesday and Saturday evenings
- **Country**: Portugal 🇵🇹
- **Prize Structure**: Various tiers based on matches

## Tips for Best Results

1. **Train the neural network** - Provides significant accuracy improvement
2. **Use multiple keys** - Increases coverage with `-k 5` or `-k 10`
3. **Validate historically** - Use `--check-keys` to see past performance
4. **Adjust strategy weights** - Emphasize neural network with `--neural-weight 40`
5. **Regular updates** - Retrain model when new draw data is available

Good luck! 🍀