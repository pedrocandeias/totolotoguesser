#!/usr/bin/env python3
"""
Unified Totoloto Predictor System
Combines all prediction methods: Statistical, ML, AI, and Physical Bias Detection
Totoloto: 5 numbers from 1-49 + 1 Lucky Number from 1-13
Draws: Wednesdays and Saturdays
"""

import pandas as pd
import numpy as np
import random
import os
import sys
import json
from collections import Counter, defaultdict
from datetime import datetime, timedelta
import math
import warnings
warnings.filterwarnings('ignore')

# Try to import optional dependencies
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    from sklearn.preprocessing import StandardScaler
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False

try:
    from scipy import stats
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False

class UnifiedTotolotoPredictor:
    def __init__(self, data_file='data/scraped_totoloto_results.csv', 
                 frequency_weight=30.0, gap_weight=25.0, pattern_weight=20.0, 
                 neural_weight=25.0, model_path='models/totoloto_model.keras'):
        self.data_file = data_file
        self.model_path = model_path
        self.df = None
        self.model = None
        self.scaler_main = StandardScaler() if TF_AVAILABLE else None
        self.scaler_lucky = StandardScaler() if TF_AVAILABLE else None
        
        # Strategy weights (percentages)
        self.strategy_weights = {
            'frequency': frequency_weight,
            'gap': gap_weight, 
            'pattern': pattern_weight,
            'neural': neural_weight
        }
        
        # Totoloto constraints
        self.main_min, self.main_max = 1, 49
        self.lucky_min, self.lucky_max = 1, 13
        
        # Load data
        self.load_data()
        
        # Load trained model
        self.load_model()
        
        print("🎯 Unified Totoloto Predictor System")
        print("="*50)
        print(f"📊 Dataset: {len(self.df)} draws ({self.df['Date'].min().date()} to {self.df['Date'].max().date()})")
        print(f"🤖 TensorFlow: {'✓ Available' if TF_AVAILABLE else '✗ Not installed'}")
        print(f"🧠 Neural Model: {'✓ Loaded' if self.model is not None else '✗ Not available'}")
        print(f"📈 SciPy: {'✓ Available' if SCIPY_AVAILABLE else '✗ Not installed'}")
        
    def load_data(self):
        """Load and prepare historical data"""
        try:
            self.df = pd.read_csv(self.data_file)
            self.df['Date'] = pd.to_datetime(self.df['Date'])
            self.df = self.df.sort_values('Date').reset_index(drop=True)
            
            # Add temporal features for analysis
            self.add_temporal_features()
        except FileNotFoundError:
            print(f"❌ Error: {self.data_file} not found!")
            print("Please run totoloto_html_scraper.py first to generate the data file.")
            sys.exit(1)
    
    def load_model(self):
        """Load the trained neural network model"""
        if not TF_AVAILABLE:
            print("⚠️  TensorFlow not available - neural predictions will use fallback method")
            return
        
        try:
            if os.path.exists(self.model_path):
                self.model = tf.keras.models.load_model(self.model_path)
                print(f"🧠 Neural model loaded from: {self.model_path}")
            else:
                print(f"⚠️  Model file not found: {self.model_path}")
                print("   Run model_training.py first to train the model")
                print("   Neural predictions will use fallback method")
        except Exception as e:
            print(f"⚠️  Error loading model: {e}")
            print("   Neural predictions will use fallback method")
            self.model = None
    
    def add_temporal_features(self):
        """Add temporal features to the dataset"""
        # Day of week (0=Monday, 6=Sunday) - Totoloto draws on Wed(2) and Sat(5)
        self.df['day_of_week'] = self.df['Date'].dt.dayofweek
        self.df['day_name'] = self.df['Date'].dt.day_name()
        
        # Month (1-12)
        self.df['month'] = self.df['Date'].dt.month
        self.df['month_name'] = self.df['Date'].dt.month_name()
        
        # Season
        self.df['season'] = self.df['month'].map(self.get_season)
        
        # Quarter
        self.df['quarter'] = self.df['Date'].dt.quarter
        
        # Year
        self.df['year'] = self.df['Date'].dt.year
        
        # Day of month
        self.df['day_of_month'] = self.df['Date'].dt.day
        
    def get_season(self, month):
        """Map month to season"""
        if month in [12, 1, 2]:
            return 'Winter'
        elif month in [3, 4, 5]:
            return 'Spring'
        elif month in [6, 7, 8]:
            return 'Summer'
        else:
            return 'Autumn'
    
    def frequency_analysis(self):
        """Analyze number frequencies"""
        print("\n🔢 Frequency Analysis")
        
        # Main numbers frequency
        main_numbers = []
        for _, row in self.df.iterrows():
            main_numbers.extend([row[f'Main{i}'] for i in range(1, 6)])
        
        main_freq = Counter(main_numbers)
        
        # Lucky numbers frequency
        lucky_numbers = self.df['Lucky'].tolist()
        lucky_freq = Counter(lucky_numbers)
        
        print(f"Most frequent main numbers: {main_freq.most_common(10)}")
        print(f"Most frequent lucky numbers: {lucky_freq.most_common(5)}")
        
        return main_freq, lucky_freq
    
    def gap_analysis(self):
        """Analyze gaps between number appearances"""
        print("\n⏰ Gap Analysis")
        
        # Track last appearance of each number
        main_last_seen = {i: -1 for i in range(1, 50)}
        lucky_last_seen = {i: -1 for i in range(1, 14)}
        
        main_gaps = defaultdict(list)
        lucky_gaps = defaultdict(list)
        
        for idx, row in self.df.iterrows():
            # Process main numbers
            draw_mains = [row[f'Main{i}'] for i in range(1, 6)]
            for num in range(1, 50):
                if num in draw_mains:
                    if main_last_seen[num] >= 0:
                        gap = idx - main_last_seen[num]
                        main_gaps[num].append(gap)
                    main_last_seen[num] = idx
            
            # Process lucky number
            lucky_num = row['Lucky']
            if lucky_last_seen[lucky_num] >= 0:
                gap = idx - lucky_last_seen[lucky_num]
                lucky_gaps[lucky_num].append(gap)
            lucky_last_seen[lucky_num] = idx
        
        # Calculate current gaps
        current_draw = len(self.df) - 1
        main_current_gaps = {num: current_draw - main_last_seen[num] 
                           for num in range(1, 50)}
        lucky_current_gaps = {num: current_draw - lucky_last_seen[num] 
                            for num in range(1, 14)}
        
        return main_current_gaps, lucky_current_gaps, main_gaps, lucky_gaps
    
    def pattern_analysis(self):
        """Analyze number patterns"""
        print("\n🔍 Pattern Analysis")
        
        patterns = {
            'consecutive_pairs': 0,
            'odd_even_ratio': [],
            'high_low_ratio': [],
            'sum_ranges': []
        }
        
        for _, row in self.df.iterrows():
            main_nums = sorted([row[f'Main{i}'] for i in range(1, 6)])
            
            # Consecutive pairs
            consecutives = sum(1 for i in range(len(main_nums)-1) 
                             if main_nums[i+1] - main_nums[i] == 1)
            patterns['consecutive_pairs'] += consecutives
            
            # Odd/Even ratio
            odds = sum(1 for n in main_nums if n % 2 == 1)
            patterns['odd_even_ratio'].append(f"{odds}:{5-odds}")
            
            # High/Low ratio (1-24 low, 25-49 high)
            lows = sum(1 for n in main_nums if n <= 24)
            patterns['high_low_ratio'].append(f"{lows}:{5-lows}")
            
            # Sum of numbers
            patterns['sum_ranges'].append(sum(main_nums))
        
        print(f"Average consecutive pairs per draw: {patterns['consecutive_pairs'] / len(self.df):.2f}")
        print(f"Most common odd:even ratio: {Counter(patterns['odd_even_ratio']).most_common(3)}")
        print(f"Most common high:low ratio: {Counter(patterns['high_low_ratio']).most_common(3)}")
        print(f"Sum range: {min(patterns['sum_ranges'])}-{max(patterns['sum_ranges'])}, avg: {np.mean(patterns['sum_ranges']):.1f}")
        
        return patterns
    
    def temporal_analysis(self):
        """Analyze temporal patterns"""
        print("\n📅 Temporal Analysis")
        
        # Day of week analysis (should be mostly Wed/Sat for Totoloto)
        day_counts = self.df['day_name'].value_counts()
        print(f"Draws by day: {day_counts.to_dict()}")
        
        # Month analysis
        month_counts = self.df['month_name'].value_counts()
        print(f"Most active months: {month_counts.head(3).to_dict()}")
        
        # Season analysis
        season_counts = self.df['season'].value_counts()
        print(f"Draws by season: {season_counts.to_dict()}")
        
        return {
            'day_patterns': day_counts,
            'month_patterns': month_counts,
            'season_patterns': season_counts
        }
    
    def physical_bias_detection(self):
        """Detect potential physical biases in the drawing"""
        print("\n⚖️ Physical Bias Detection")
        
        # Position bias (are certain positions more likely to have certain ranges?)
        position_analysis = {}
        for pos in range(1, 6):
            values = self.df[f'Main{pos}'].tolist()
            position_analysis[f'Main{pos}'] = {
                'mean': np.mean(values),
                'std': np.std(values),
                'low_freq': sum(1 for v in values if v <= 24) / len(values),
                'high_freq': sum(1 for v in values if v > 24) / len(values)
            }
        
        # Lucky number bias
        lucky_values = self.df['Lucky'].tolist()
        lucky_analysis = {
            'mean': np.mean(lucky_values),
            'std': np.std(lucky_values),
            'distribution': Counter(lucky_values)
        }
        
        print("Position bias analysis:")
        for pos, stats in position_analysis.items():
            print(f"  {pos}: mean={stats['mean']:.1f}, low%={stats['low_freq']:.2f}")
        
        print(f"Lucky number: mean={lucky_analysis['mean']:.1f}, std={lucky_analysis['std']:.1f}")
        
        return position_analysis, lucky_analysis
    
    def generate_frequency_prediction(self, main_freq, lucky_freq):
        """Generate prediction based on frequency analysis"""
        weight = self.strategy_weights['frequency']
        
        # Weight influences how many top numbers to consider and randomness
        top_count = max(10, int(20 * (weight / 50.0)))  # More weight = more top numbers
        randomness_factor = max(1, int(10 * (50.0 / weight)))  # Less weight = more randomness
        
        main_candidates = []
        for num, freq in main_freq.most_common(top_count):
            main_candidates.extend([num] * max(1, freq // randomness_factor))
        
        prediction_main = sorted(random.sample(main_candidates, 5))
        
        # Lucky number based on frequency with weight influence
        lucky_top_count = max(4, int(8 * (weight / 50.0)))
        lucky_candidates = []
        for num, freq in lucky_freq.most_common(lucky_top_count):
            lucky_candidates.extend([num] * max(1, freq // max(1, randomness_factor // 2)))
        
        prediction_lucky = random.choice(lucky_candidates)
        
        return prediction_main, prediction_lucky
    
    def generate_gap_prediction(self, main_gaps, lucky_gaps):
        """Generate prediction based on gap analysis"""
        weight = self.strategy_weights['gap']
        
        # Weight influences how strictly we follow gap analysis
        gap_scores = [(num, gap) for num, gap in main_gaps.items()]
        gap_scores.sort(key=lambda x: x[1], reverse=True)
        
        # Higher weight = focus more on top overdue numbers
        top_overdue_count = max(8, int(15 * (weight / 40.0)))
        randomness_pool = max(5, int(25 * (40.0 / weight)))
        
        # Take top overdue numbers but add controlled randomness based on weight
        overdue_main = [num for num, gap in gap_scores[:top_overdue_count]]
        if len(overdue_main) < 5:
            # Add some less overdue numbers if needed
            additional = [num for num, gap in gap_scores[top_overdue_count:randomness_pool]]
            overdue_main.extend(additional)
        
        prediction_main = sorted(random.sample(overdue_main[:randomness_pool], 5))
        
        # Lucky number based on gap with weight influence
        lucky_scores = [(num, gap) for num, gap in lucky_gaps.items()]
        lucky_scores.sort(key=lambda x: x[1], reverse=True)
        lucky_pool_size = max(3, int(5 * (weight / 40.0)))
        prediction_lucky = random.choice([num for num, gap in lucky_scores[:lucky_pool_size]])
        
        return prediction_main, prediction_lucky
    
    def generate_pattern_prediction(self, patterns):
        """Generate prediction based on pattern analysis"""
        weight = self.strategy_weights['pattern']
        
        # Weight influences how strictly we follow historical patterns
        prediction_main = []
        
        # Analyze most common odd/even ratios from patterns
        ratio_counts = Counter(patterns['odd_even_ratio'])
        most_common_ratios = [ratio.split(':') for ratio, _ in ratio_counts.most_common(3)]
        
        if weight > 30:
            # Higher weight = stick more to historical patterns
            odds_needed = int(random.choice(most_common_ratios)[0])
        else:
            # Lower weight = more random pattern selection
            odds_needed = random.choice([1, 2, 3, 4])
        
        evens_needed = 5 - odds_needed
        
        # Weight affects number range selection
        if weight > 35:
            # Higher weight = consider high/low balance from patterns
            high_low_counts = Counter(patterns['high_low_ratio'])
            common_high_low = [ratio.split(':') for ratio, _ in high_low_counts.most_common(2)]
            try:
                lows_needed = int(random.choice(common_high_low)[0])
                highs_needed = 5 - lows_needed
                
                # Generate numbers respecting both odd/even and high/low patterns
                low_odds = [i for i in range(1, 25, 2)]
                low_evens = [i for i in range(2, 25, 2)]
                high_odds = [i for i in range(25, 50, 2)]
                high_evens = [i for i in range(26, 50, 2)]
                
                selected_numbers = []
                odds_from_low = min(odds_needed, lows_needed)
                evens_from_low = min(evens_needed, lows_needed - odds_from_low)
                
                if odds_from_low > 0:
                    selected_numbers.extend(random.sample(low_odds, min(odds_from_low, len(low_odds))))
                if evens_from_low > 0:
                    selected_numbers.extend(random.sample(low_evens, min(evens_from_low, len(low_evens))))
                
                remaining_odds = odds_needed - odds_from_low
                remaining_evens = evens_needed - evens_from_low
                
                if remaining_odds > 0:
                    selected_numbers.extend(random.sample(high_odds, min(remaining_odds, len(high_odds))))
                if remaining_evens > 0:
                    selected_numbers.extend(random.sample(high_evens, min(remaining_evens, len(high_evens))))
                
                prediction_main = sorted(selected_numbers[:5])
            except (ValueError, IndexError):
                # Fallback to simple odd/even generation
                odds = random.sample([i for i in range(1, 50, 2)], odds_needed)
                evens = random.sample([i for i in range(2, 50, 2)], evens_needed)
                prediction_main = sorted(odds + evens)
        else:
            # Lower weight = simpler random generation
            odds = random.sample([i for i in range(1, 50, 2)], odds_needed)
            evens = random.sample([i for i in range(2, 50, 2)], evens_needed)
            prediction_main = sorted(odds + evens)
        
        # Lucky number selection influenced by weight
        if weight > 25:
            # Higher weight = slightly bias towards middle range lucky numbers
            prediction_lucky = random.choice([4, 5, 6, 7, 8, 9, 10] + list(range(1, 14)))
        else:
            # Lower weight = completely random
            prediction_lucky = random.randint(1, 13)
        
        return prediction_main, prediction_lucky
    
    
    def normalize_data(self, data):
        """Normalize lottery data for neural network input"""
        normalized_data = data.copy()
        # Normalize main numbers (1-49 -> 0-1)
        normalized_data[:, :5] = normalized_data[:, :5] / 49.0
        # Normalize lucky number (1-13 -> 0-1)
        normalized_data[:, 5:] = normalized_data[:, 5:] / 13.0
        return normalized_data
    
    def denormalize_prediction(self, prediction):
        """Denormalize neural network prediction"""
        main_pred = prediction[:5] * 49.0
        lucky_pred = prediction[5] * 13.0
        return main_pred, lucky_pred
    
    def generate_neural_prediction(self):
        """Generate prediction using trained neural network model"""
        weight = self.strategy_weights['neural']
        
        if not TF_AVAILABLE or self.model is None:
            # Fallback to weight-influenced random prediction
            if weight > 30:
                # Higher neural weight = more structured random selection
                prediction_main = sorted(random.sample(range(5, 45), 5))  # Avoid extreme numbers
                prediction_lucky = random.choice([3, 4, 5, 6, 7, 8, 9, 10, 11])  # Avoid extremes
            else:
                # Lower weight = completely random
                prediction_main = sorted(random.sample(range(1, 50), 5))
                prediction_lucky = random.randint(1, 13)
            return prediction_main, prediction_lucky
        
        try:
            # Prepare data - use last 15 draws as sequence (matching training)
            sequence_length = 15
            
            if len(self.df) < sequence_length:
                print("⚠️  Not enough historical data for neural prediction, using fallback")
                prediction_main = sorted(random.sample(range(1, 50), 5))
                prediction_lucky = random.randint(1, 13)
                return prediction_main, prediction_lucky
            
            # Extract recent draws
            recent_data = []
            for _, row in self.df.tail(sequence_length).iterrows():
                numbers = [
                    row['Main1'], row['Main2'], row['Main3'], row['Main4'], row['Main5'],
                    row['Lucky']
                ]
                recent_data.append(numbers)
            
            recent_data = np.array(recent_data, dtype=np.float32)
            normalized_data = self.normalize_data(recent_data)
            
            # Prepare input sequence for model
            input_sequence = normalized_data.flatten().reshape(1, -1)
            
            # Make prediction
            prediction = self.model.predict(input_sequence, verbose=0)[0]
            
            # Denormalize prediction
            main_pred, lucky_pred = self.denormalize_prediction(prediction)
            
            # Convert to valid lottery numbers
            main_numbers = []
            lucky_number = int(np.clip(np.round(lucky_pred), 1, 13))
            
            # For main numbers (1-49), select 5 unique numbers
            main_candidates = np.clip(np.round(main_pred), 1, 49).astype(int)
            
            # Weight influences how strictly we follow neural network predictions
            if weight > 40:
                # Higher weight = follow neural predictions more closely
                all_main = list(range(1, 50))
                all_main.sort(key=lambda x: min(abs(x - candidate) for candidate in main_candidates))
                
                for num in all_main:
                    if num not in main_numbers:
                        main_numbers.append(num)
                    if len(main_numbers) == 5:
                        break
            else:
                # Lower weight = add more randomness to neural predictions
                # Use neural predictions as guidance but add randomness
                close_numbers = []
                for candidate in main_candidates[:5]:
                    # Add some nearby numbers to create a pool
                    nearby = list(range(max(1, candidate-3), min(50, candidate+4)))
                    close_numbers.extend(nearby)
                
                # Remove duplicates and select randomly from the extended pool
                close_numbers = list(set(close_numbers))
                main_numbers = sorted(random.sample(close_numbers, min(5, len(close_numbers))))
                
                # Fill remaining slots if needed
                while len(main_numbers) < 5:
                    available = [n for n in range(1, 50) if n not in main_numbers]
                    main_numbers.append(random.choice(available))
                main_numbers = sorted(main_numbers)
            
            return sorted(main_numbers), lucky_number
            
        except Exception as e:
            print(f"⚠️  Error in neural prediction: {e}")
            # Fallback to weight-influenced random prediction
            if weight > 30:
                # Higher neural weight = more structured random selection
                prediction_main = sorted(random.sample(range(5, 45), 5))  # Avoid extreme numbers
                prediction_lucky = random.choice([3, 4, 5, 6, 7, 8, 9, 10, 11])  # Avoid extremes
            else:
                # Lower weight = completely random
                prediction_main = sorted(random.sample(range(1, 50), 5))
                prediction_lucky = random.randint(1, 13)
            return prediction_main, prediction_lucky
    
    
    def weighted_ensemble_prediction(self, predictions):
        """Combine multiple predictions using weighted voting"""
        print("\n🎯 Generating Weighted Ensemble Prediction")
        
        # Count votes for each number
        main_votes = defaultdict(float)
        lucky_votes = defaultdict(float)
        
        for strategy, (main_nums, lucky_num) in predictions.items():
            weight = self.strategy_weights[strategy] / 100.0
            
            for num in main_nums:
                main_votes[num] += weight
            
            lucky_votes[lucky_num] += weight
        
        # Select top 5 main numbers
        main_sorted = sorted(main_votes.items(), key=lambda x: x[1], reverse=True)
        final_main = sorted([num for num, votes in main_sorted[:5]])
        
        # Select lucky number with highest votes
        lucky_sorted = sorted(lucky_votes.items(), key=lambda x: x[1], reverse=True)
        final_lucky = lucky_sorted[0][0]
        
        print(f"Final prediction: {final_main} + Lucky: {final_lucky}")
        
        return final_main, final_lucky
    
    def predict(self, num_predictions=1, num_keys=1, check_keys=False):
        """Generate comprehensive predictions"""
        print(f"\n🔮 Generating {num_predictions} Totoloto Prediction(s)")
        if num_keys > 1:
            print(f"🔑 Generating {num_keys} key variations per prediction")
        if check_keys:
            print("🔍 Will validate keys against historical data")
        print("="*50)
        
        all_predictions = []
        
        for pred_num in range(num_predictions):
            print(f"\n--- Prediction #{pred_num + 1} ---")
            
            # Run all analyses
            main_freq, lucky_freq = self.frequency_analysis()
            main_gaps, lucky_gaps, _, _ = self.gap_analysis()
            patterns = self.pattern_analysis()
            
            # Generate predictions from each strategy
            predictions = {}
            
            predictions['frequency'] = self.generate_frequency_prediction(main_freq, lucky_freq)
            predictions['gap'] = self.generate_gap_prediction(main_gaps, lucky_gaps)
            predictions['pattern'] = self.generate_pattern_prediction(patterns)
            predictions['neural'] = self.generate_neural_prediction()
            
            # Show individual predictions
            print("\n📊 Individual Strategy Predictions:")
            for strategy, (main_nums, lucky_num) in predictions.items():
                weight = self.strategy_weights[strategy]
                print(f"  {strategy.capitalize():<12} ({weight:4.1f}%): {main_nums} + Lucky: {lucky_num}")
            
            # Generate final weighted ensemble
            final_main, final_lucky = self.weighted_ensemble_prediction(predictions)
            
            # Generate key variations
            key_variations = self.generate_key_variations(final_main, final_lucky, num_keys)
            
            # Check keys against history if requested
            validated_keys = []
            for key_num, (main_nums, lucky_num) in enumerate(key_variations):
                key_data = {
                    'key_number': key_num + 1,
                    'main_numbers': main_nums,
                    'lucky_number': lucky_num
                }
                
                if check_keys:
                    print(f"\n🔑 Key #{key_num + 1}: {main_nums} + Lucky: {lucky_num}")
                    stats, matches = self.check_key_against_history(main_nums, lucky_num, show_details=True)
                    key_data['validation_stats'] = stats
                    key_data['historical_matches'] = len(matches)
                else:
                    print(f"🔑 Key #{key_num + 1}: {main_nums} + Lucky: {lucky_num}")
                
                validated_keys.append(key_data)
            
            prediction_data = {
                'prediction_number': pred_num + 1,
                'timestamp': datetime.now().isoformat(),
                'base_prediction': {
                    'main_numbers': final_main,
                    'lucky_number': final_lucky
                },
                'keys': validated_keys,
                'individual_predictions': predictions,
                'strategy_weights': self.strategy_weights
            }
            
            all_predictions.append(prediction_data)
        
        return all_predictions
    
    def save_predictions(self, predictions, filename=None):
        """Save predictions to JSON file"""
        if filename is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f"predictions/totoloto_predictions_{timestamp}.json"
        
        os.makedirs(os.path.dirname(filename), exist_ok=True)
        
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(predictions, f, indent=2, ensure_ascii=False)
        
        print(f"\n💾 Predictions saved to: {filename}")
        return filename
    
    def check_key_against_history(self, main_numbers, lucky_number, show_details=True):
        """Check how a key performs against historical draws"""
        if show_details:
            print(f"\n🔍 Checking key: {main_numbers} + Lucky: {lucky_number}")
        
        matches = []
        total_draws = len(self.df)
        
        for idx, row in self.df.iterrows():
            historical_main = set([row[f'Main{i}'] for i in range(1, 6)])
            historical_lucky = row['Lucky']
            
            predicted_main = set(main_numbers)
            main_matches = len(historical_main.intersection(predicted_main))
            lucky_match = 1 if historical_lucky == lucky_number else 0
            
            if main_matches > 0 or lucky_match > 0:
                matches.append({
                    'date': row['Date'].date(),
                    'main_matches': main_matches,
                    'lucky_match': lucky_match,
                    'historical_main': sorted(list(historical_main)),
                    'historical_lucky': historical_lucky
                })
        
        # Calculate statistics
        stats = {
            'total_draws': total_draws,
            'total_matches': len(matches),
            'exact_matches': sum(1 for m in matches if m['main_matches'] == 5 and m['lucky_match'] == 1),
            'main_5_matches': sum(1 for m in matches if m['main_matches'] == 5),
            'main_4_matches': sum(1 for m in matches if m['main_matches'] == 4),
            'main_3_matches': sum(1 for m in matches if m['main_matches'] == 3),
            'main_2_matches': sum(1 for m in matches if m['main_matches'] == 2),
            'main_1_matches': sum(1 for m in matches if m['main_matches'] == 1),
            'lucky_only_matches': sum(1 for m in matches if m['main_matches'] == 0 and m['lucky_match'] == 1)
        }
        
        if show_details:
            print("\n📊 Match Statistics:")
            print(f"  Exact matches (5+1): {stats['exact_matches']}")
            print(f"  5 main numbers: {stats['main_5_matches']}")
            print(f"  4 main numbers: {stats['main_4_matches']}")
            print(f"  3 main numbers: {stats['main_3_matches']}")
            print(f"  2 main numbers: {stats['main_2_matches']}")
            print(f"  1 main number: {stats['main_1_matches']}")
            print(f"  Lucky only: {stats['lucky_only_matches']}")
            print(f"  Total partial matches: {stats['total_matches']}")
            
            if stats['exact_matches'] > 0:
                print("\n🎉 EXACT MATCHES FOUND:")
                for match in matches:
                    if match['main_matches'] == 5 and match['lucky_match'] == 1:
                        print(f"  {match['date']}: {match['historical_main']} + Lucky: {match['historical_lucky']}")
            
            # Show recent significant matches
            recent_significant = [m for m in matches if m['main_matches'] >= 3][-5:]
            if recent_significant:
                print(f"\n🔥 Recent significant matches (3+ main numbers):")
                for match in recent_significant:
                    print(f"  {match['date']}: {match['main_matches']} main + {'✓' if match['lucky_match'] else '✗'} lucky")
        
        return stats, matches
    
    def generate_key_variations(self, base_main, base_lucky, num_keys):
        """Generate multiple key variations based on a base prediction"""
        if num_keys <= 1:
            return [(base_main, base_lucky)]
        
        variations = [(base_main, base_lucky)]  # Include original
        
        for i in range(num_keys - 1):
            # Create variation by slightly modifying the base prediction
            var_main = base_main.copy()
            var_lucky = base_lucky
            
            # Randomly replace 1-2 numbers
            num_replacements = random.randint(1, 2)
            positions_to_replace = random.sample(range(5), num_replacements)
            
            for pos in positions_to_replace:
                # Find a replacement number not already in the list
                available = [n for n in range(1, 50) if n not in var_main]
                if available:
                    var_main[pos] = random.choice(available)
            
            # Occasionally change lucky number
            if random.random() < 0.3:  # 30% chance
                var_lucky = random.randint(1, 13)
            
            variations.append((sorted(var_main), var_lucky))
        
        return variations

def parse_key_string(key_string):
    """Parse key string format: main1,main2,main3,main4,main5:lucky"""
    try:
        if ':' not in key_string:
            raise ValueError("Key format should be main1,main2,main3,main4,main5:lucky")
        
        main_part, lucky_part = key_string.split(':', 1)
        
        # Parse main numbers
        main_numbers = [int(x.strip()) for x in main_part.split(',')]
        
        # Parse lucky number
        lucky_number = int(lucky_part.strip())
        
        # Validate
        if len(main_numbers) != 5:
            raise ValueError("Must provide exactly 5 main numbers")
        
        if not all(1 <= num <= 49 for num in main_numbers):
            raise ValueError("Main numbers must be between 1 and 49")
        
        if len(set(main_numbers)) != 5:
            raise ValueError("Main numbers must be unique")
        
        if not (1 <= lucky_number <= 13):
            raise ValueError("Lucky number must be between 1 and 13")
        
        return sorted(main_numbers), lucky_number
        
    except Exception as e:
        print(f"❌ Error parsing key '{key_string}': {e}")
        print("Format should be: main1,main2,main3,main4,main5:lucky")
        print("Example: 2,3,4,5,6:1 or 10,20,30,40,49:13")
        return None, None

def load_prediction_file(file_path):
    """Load and parse a saved prediction JSON file"""
    try:
        if not os.path.exists(file_path):
            print(f"❌ Prediction file not found: {file_path}")
            return None
        
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Extract all keys from all predictions
        all_keys = []
        for pred in data:
            if 'keys' in pred:
                for key in pred['keys']:
                    key_info = {
                        'prediction_number': pred['prediction_number'],
                        'key_number': key['key_number'],
                        'main_numbers': key['main_numbers'],
                        'lucky_number': key['lucky_number'],
                        'timestamp': pred.get('timestamp', 'Unknown')
                    }
                    all_keys.append(key_info)
        
        if not all_keys:
            print(f"❌ No keys found in prediction file: {file_path}")
            return None
        
        print(f"📁 Loaded {len(all_keys)} keys from prediction file")
        return all_keys
        
    except json.JSONDecodeError as e:
        print(f"❌ Error parsing JSON file: {e}")
        return None
    except Exception as e:
        print(f"❌ Error loading prediction file: {e}")
        return None

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Unified Totoloto Predictor System')
    parser.add_argument('-n', '--num-predictions', type=int, default=1,
                        help='Number of predictions to generate (default: 1)')
    parser.add_argument('-k', '--num-keys', type=int, default=1,
                        help='Number of key sets to generate per prediction (default: 1)')
    parser.add_argument('-d', '--data-file', type=str, default='data/scraped_totoloto_results.csv',
                        help='Path to CSV data file')
    parser.add_argument('--frequency-weight', type=float, default=30.0,
                        help='Weight for frequency analysis (default: 30.0)')
    parser.add_argument('--gap-weight', type=float, default=25.0,
                        help='Weight for gap analysis (default: 25.0)')
    parser.add_argument('--pattern-weight', type=float, default=20.0,
                        help='Weight for pattern analysis (default: 20.0)')
    parser.add_argument('--neural-weight', type=float, default=25.0,
                        help='Weight for neural network (default: 25.0)')
    parser.add_argument('--model-path', type=str, default='models/totoloto_model.keras',
                        help='Path to trained neural network model (default: models/totoloto_model.keras)')
    parser.add_argument('--check-keys', action='store_true',
                        help='Validate generated keys against historical data')
    parser.add_argument('--check-key', type=str, default=None,
                        help='Check a specific key against history (format: main1,main2,main3,main4,main5:lucky, e.g., 2,3,4,5,6:1)')
    parser.add_argument('--prediction-file', type=str, default=None,
                        help='Check keys from a saved prediction file (use with --check-key to validate all keys in file)')
    
    args = parser.parse_args()
    
    # Handle prediction file checking
    if args.prediction_file:
        keys_to_check = load_prediction_file(args.prediction_file)
        if keys_to_check is None:
            return
        
        # Create predictor for key checking
        predictor = UnifiedTotolotoPredictor(
            data_file=args.data_file,
            frequency_weight=args.frequency_weight,
            gap_weight=args.gap_weight,
            pattern_weight=args.pattern_weight,
            neural_weight=args.neural_weight,
            model_path=args.model_path
        )
        
        # If specific key provided, check only that one from the file
        if args.check_key:
            main_numbers, lucky_number = parse_key_string(args.check_key)
            if main_numbers is None or lucky_number is None:
                return
            
            # Find matching key in the file
            matching_keys = [k for k in keys_to_check 
                           if k['main_numbers'] == main_numbers and k['lucky_number'] == lucky_number]
            
            if not matching_keys:
                print(f"❌ Key {main_numbers} + Lucky: {lucky_number} not found in prediction file")
                print("Keys in file:")
                for key in keys_to_check[:5]:  # Show first 5 keys
                    print(f"  🔑 {key['main_numbers']} + Lucky: {key['lucky_number']}")
                if len(keys_to_check) > 5:
                    print(f"  ... and {len(keys_to_check) - 5} more keys")
                return
            
            print(f"\n🎯 Checking Key from Prediction File")
            print(f"📁 File: {args.prediction_file}")
            print(f"🔑 Prediction #{matching_keys[0]['prediction_number']}, Key #{matching_keys[0]['key_number']}")
            print("="*50)
            
            # Check the specific key
            stats, matches = predictor.check_key_against_history(main_numbers, lucky_number, show_details=True)
            
        else:
            # Check all keys in the file
            print(f"\n🎯 Checking All Keys from Prediction File")
            print(f"📁 File: {args.prediction_file}")
            print("="*50)
            
            best_keys = []
            total_winners = 0
            
            for i, key_info in enumerate(keys_to_check):
                main_numbers = key_info['main_numbers']
                lucky_number = key_info['lucky_number']
                
                print(f"\n🔑 Key #{i+1}: Pred {key_info['prediction_number']}.{key_info['key_number']} - {main_numbers} + Lucky: {lucky_number}")
                
                stats, matches = predictor.check_key_against_history(main_numbers, lucky_number, show_details=False)
                
                # Track performance
                any_prize = len([m for m in matches if (m['main_matches'] >= 3 or (m['main_matches'] >= 1 and m['lucky_match'] == 1))])
                hit_rate = (any_prize / stats['total_draws'] * 100) if stats['total_draws'] > 0 else 0
                
                if stats['exact_matches'] > 0:
                    total_winners += 1
                    print(f"   🎉 WINNER! {stats['exact_matches']} exact match(es)")
                    best_keys.append((key_info, stats, 'winner'))
                elif stats['main_4_matches'] >= 3 or hit_rate >= 5:
                    print(f"   ⭐ Strong performer: {stats['main_4_matches']} x 4-match, {hit_rate:.1f}% hit rate")
                    best_keys.append((key_info, stats, 'strong'))
                elif any_prize >= 10:
                    print(f"   ✓ Good: {any_prize} prizes, {hit_rate:.1f}% hit rate")
                else:
                    print(f"   • Standard: {any_prize} prizes, {hit_rate:.1f}% hit rate")
            
            # Summary
            print(f"\n📊 File Summary:")
            print(f"   Total keys analyzed: {len(keys_to_check)}")
            print(f"   Winning keys (5+1): {total_winners}")
            print(f"   Strong performers: {len([k for k in best_keys if k[2] == 'strong'])}")
            
            if best_keys:
                print(f"\n🏆 Top Performing Keys:")
                for key_info, stats, category in sorted(best_keys, key=lambda x: (x[1]['exact_matches'], x[1]['main_4_matches']), reverse=True)[:5]:
                    symbol = "🎉" if category == 'winner' else "⭐"
                    print(f"   {symbol} Pred {key_info['prediction_number']}.{key_info['key_number']}: {key_info['main_numbers']} + Lucky: {key_info['lucky_number']}")
                    if stats['exact_matches'] > 0:
                        print(f"      💰 {stats['exact_matches']} jackpot win(s)")
                    else:
                        any_prize = len([m for m in matches if (m['main_matches'] >= 3 or (m['main_matches'] >= 1 and m['lucky_match'] == 1))])
                        print(f"      🎯 {stats['main_4_matches']} x 4-match, {any_prize} total prizes")
        
        return
    
    # Handle specific key checking (without prediction file)
    if args.check_key:
        main_numbers, lucky_number = parse_key_string(args.check_key)
        if main_numbers is None or lucky_number is None:
            return  # Error already printed in parse_key_string
        
        # Create predictor just for key checking
        predictor = UnifiedTotolotoPredictor(
            data_file=args.data_file,
            frequency_weight=args.frequency_weight,
            gap_weight=args.gap_weight,
            pattern_weight=args.pattern_weight,
            neural_weight=args.neural_weight,
            model_path=args.model_path
        )
        
        print(f"\n🎯 Checking Specific Key Against Historical Data")
        print("="*50)
        
        # Check the specific key
        stats, matches = predictor.check_key_against_history(main_numbers, lucky_number, show_details=True)
        
        # Enhanced summary for specific key
        print(f"\n📈 Performance Summary for {main_numbers} + Lucky: {lucky_number}")
        print("="*50)
        
        if stats['exact_matches'] > 0:
            print(f"🎉 WINNER! This key would have won {stats['exact_matches']} time(s)!")
            winning_dates = [m['date'] for m in matches if m['main_matches'] == 5 and m['lucky_match'] == 1]
            for date in winning_dates:
                print(f"   💰 Winning date: {date}")
        
        # Prize tier analysis
        print(f"\n🏆 Prize Tier Performance:")
        print(f"   1st Prize (5+1): {stats['exact_matches']} times")
        print(f"   2nd Prize (5+0): {stats['main_5_matches'] - stats['exact_matches']} times")
        print(f"   3rd Prize (4+1): {sum(1 for m in matches if m['main_matches'] == 4 and m['lucky_match'] == 1)} times")
        print(f"   4th Prize (4+0): {sum(1 for m in matches if m['main_matches'] == 4 and m['lucky_match'] == 0)} times")
        print(f"   5th Prize (3+1): {sum(1 for m in matches if m['main_matches'] == 3 and m['lucky_match'] == 1)} times")
        print(f"   6th Prize (3+0): {sum(1 for m in matches if m['main_matches'] == 3 and m['lucky_match'] == 0)} times")
        print(f"   7th Prize (1+1): {sum(1 for m in matches if m['main_matches'] == 1 and m['lucky_match'] == 1)} times")
        print(f"   8th Prize (2+1): {sum(1 for m in matches if m['main_matches'] == 2 and m['lucky_match'] == 1)} times")
        
        print(f"\n📊 Overall Statistics:")
        print(f"   Total draws analyzed: {stats['total_draws']}")
        print(f"   Any prize won: {len([m for m in matches if (m['main_matches'] >= 3 or (m['main_matches'] >= 1 and m['lucky_match'] == 1))])} times")
        print(f"   Hit rate: {(len([m for m in matches if (m['main_matches'] >= 3 or (m['main_matches'] >= 1 and m['lucky_match'] == 1))]) / stats['total_draws'] * 100):.2f}%")
        
        return
    
    # Create predictor for normal prediction mode
    predictor = UnifiedTotolotoPredictor(
        data_file=args.data_file,
        frequency_weight=args.frequency_weight,
        gap_weight=args.gap_weight,
        pattern_weight=args.pattern_weight,
        neural_weight=args.neural_weight,
        model_path=args.model_path
    )
    
    # Generate predictions
    predictions = predictor.predict(args.num_predictions, args.num_keys, args.check_keys)
    
    # Save predictions
    filename = predictor.save_predictions(predictions)
    
    # Summary
    print(f"\n🎊 Totoloto Prediction Complete!")
    print("="*50)
    
    total_keys = 0
    for pred in predictions:
        print(f"\n📋 Prediction #{pred['prediction_number']} - {len(pred['keys'])} keys:")
        for key in pred['keys']:
            total_keys += 1
            validation_info = ""
            if 'validation_stats' in key:
                stats = key['validation_stats']
                if stats['exact_matches'] > 0:
                    validation_info = f" ✨ ({stats['exact_matches']} exact matches!)"
                elif stats['main_4_matches'] > 0 or stats['main_3_matches'] > 5:
                    validation_info = f" ⭐ ({stats['main_4_matches']} x 4-match, {stats['main_3_matches']} x 3-match)"
            
            print(f"  🔑 Key {key['key_number']}: {key['main_numbers']} + Lucky: {key['lucky_number']}{validation_info}")
    
    print(f"\n📊 Total keys generated: {total_keys}")
    print(f"💾 Results saved to: {filename}")
    print(f"\nRemember: Totoloto draws occur on Wednesdays and Saturdays")
    print(f"Good luck! 🍀")

if __name__ == "__main__":
    main()