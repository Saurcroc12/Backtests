# ==========================================
# WALK-FORWARD OPTIMIZATION - FONCTIONS ENCAPSULÉES
# ==========================================
# Pour exécuter l'optimisation walk-forward, il suffit de décommenter
# les appels de fonctions dans les cellules correspondantes du notebook

from dataclasses import dataclass, field
from typing import List, Dict, Tuple
import itertools
from tqdm.notebook import tqdm
import warnings
import gc
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter
import ast
warnings.filterwarnings('ignore')

# ==========================================
# CONFIGURATION ET CLASSES
# ==========================================

@dataclass
class WalkForwardConfig:
    """Configuration for walk-forward optimization"""
    train_months: int = 12
    test_months: int = 3
    step_months: int = 3
    anchored: bool = True  # If True, training always starts from beginning
    test_first_coin_only: bool = False  # If True, optimize only the first coin for quick testing
    parameter_ranges: dict = field(default_factory=lambda: {
        'bb_window': [50, 75, 100, 125, 150, 200],
        'bb_std': [1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0],
        'long_ma_window': [200, 300, 400, 500, 600, 700],
        'wallet_exposure': [0.05, 0.075, 0.1, 0.125, 0.15]
    })

class ParameterGrid:
    """Generate and manage parameter combinations for grid search"""

    def __init__(self, ranges: dict):
        self.ranges = ranges
        self.combinations = list(itertools.product(*ranges.values()))
        self.param_names = list(ranges.keys())

    def __len__(self):
        return len(self.combinations)

    def get_params(self, index: int) -> dict:
        """Get parameter dictionary at given index"""
        return dict(zip(self.param_names, self.combinations[index]))

    def all_params(self) -> List[dict]:
        """Get all parameter combinations as list of dicts"""
        return [self.get_params(i) for i in range(len(self))]

class WindowManager:
    """Manage walk-forward window creation and data slicing"""

    def __init__(self, df_list: dict, config: WalkForwardConfig, oldest_pair: str):
        self.df_list = df_list
        self.config = config
        self.oldest_pair = oldest_pair
        self.full_data = df_list[oldest_pair]

    def create_windows(self) -> List[dict]:
        """Create walk-forward window definitions"""
        windows = []
        start_date = self.full_data.index[0]
        end_date = self.full_data.index[-1]

        # Convert months to approximate hours (30 days per month, 24 hours per day)
        train_hours = self.config.train_months * 30 * 24
        test_hours = self.config.test_months * 30 * 24
        step_hours = self.config.step_months * 30 * 24

        window_id = 0
        current_train_end = start_date + pd.Timedelta(hours=train_hours)

        while True:
            test_start = current_train_end
            test_end = test_start + pd.Timedelta(hours=test_hours)

            # Stop if test period goes beyond available data
            if test_end > end_date:
                break

            # Anchored: training always starts from beginning
            # Rolling: training window slides forward
            train_start = start_date if self.config.anchored else current_train_end - pd.Timedelta(hours=train_hours)

            windows.append({
                'window_id': window_id,
                'train_start': train_start,
                'train_end': current_train_end,
                'test_start': test_start,
                'test_end': test_end
            })

            window_id += 1
            current_train_end += pd.Timedelta(hours=step_hours)

        return windows

    def get_window_data(self, window: dict) -> Tuple[dict, dict]:
        """Extract train/test data for all pairs for a given window"""
        train_data = {}
        test_data = {}

        for pair in self.df_list:
            df = self.df_list[pair]
            # Slice data using date range
            train_data[pair] = df.loc[window['train_start']:window['train_end']].copy()
            test_data[pair] = df.loc[window['test_start']:window['test_end']].copy()

        return train_data, test_data

class WalkForwardOptimizer:
    """Core walk-forward optimization engine"""

    def __init__(self, config: WalkForwardConfig, pair_list: List[str], oldest_pair: str, BollingerTrend):
        self.config = config
        self.pair_list = pair_list
        self.oldest_pair = oldest_pair
        self.param_grid = ParameterGrid(config.parameter_ranges)
        self.BollingerTrend = BollingerTrend

    def calculate_composite_score(self, metrics: dict) -> float:
        """
        Calculate composite score: Sharpe + Calmar - (MaxDD / 100)
        Higher score = better risk-adjusted performance
        """
        if metrics is None:
            return -np.inf

        sharpe = metrics.get('sharpe_ratio', 0)
        max_dd = metrics.get('max_drawdown', 0)  # Already negative (e.g., -40)

        # Calculate Calmar ratio: (annual return) / abs(max_drawdown)
        # Using daily returns from backtest
        try:
            if 'days' in metrics:
                df_days = metrics['days'].copy()
                df_days['evolution'] = df_days['wallet'].diff()
                df_days['daily_return'] = df_days['evolution'] / df_days['wallet'].shift(1)
                calmar = (df_days["daily_return"].mean() * 365) / abs(max_dd) if max_dd != 0 else 0
            else:
                calmar = 0
        except:
            calmar = 0

        # Composite score: higher is better
        score = sharpe + calmar - (max_dd / 100)

        return score if not np.isnan(score) and not np.isinf(score) else -np.inf

    def create_params_coin_for_test(self, target_coin: str, test_params: dict, default_params: dict) -> dict:
        """
        Create params_coin dict with test params for target coin, defaults for others
        """
        params_coin = {}
        for pair in self.pair_list:
            if pair == target_coin:
                params_coin[pair] = test_params.copy()
            else:
                params_coin[pair] = default_params.copy()
        return params_coin

    def optimize_coin_on_window(self, coin: str, train_data: dict, test_data: dict,
                                 window_info: dict, default_params: dict) -> dict:
        """
        Optimize parameters for a single coin on one window
        """
        best_score = -np.inf
        best_params = None
        best_train_metrics = None

        # Grid search on training data
        for params_dict in tqdm(self.param_grid.all_params(),
                                desc=f"Window {window_info['window_id']}, {coin}",
                                leave=False):
            try:
                # Create params_coin with test params for target coin
                params_coin = self.create_params_coin_for_test(coin, params_dict, default_params)

                # Run backtest on TRAIN data only
                strat = self.BollingerTrend(
                    df_list=train_data,
                    oldest_pair=self.oldest_pair,
                    parameters_obj=params_coin,
                    type=["long", "short"]
                )
                strat.populate_indicators()
                strat.populate_buy_sell()
                bt_result = strat.run_backtest(initial_wallet=1000, leverage=3, max_var=0)

                if bt_result is None:
                    continue

                # Calculate score
                score = self.calculate_composite_score(bt_result)

                # Update best if better
                if score > best_score:
                    best_score = score
                    best_params = params_dict.copy()
                    best_train_metrics = bt_result.copy()

                # Clean up
                del strat, bt_result

            except Exception as e:
                continue

        # If no valid config found, return None
        if best_params is None:
            return None

        # Now test best params on TEST data (out-of-sample)
        try:
            params_coin_test = self.create_params_coin_for_test(coin, best_params, default_params)
            strat_test = self.BollingerTrend(
                df_list=test_data,
                oldest_pair=self.oldest_pair,
                parameters_obj=params_coin_test,
                type=["long", "short"]
            )
            strat_test.populate_indicators()
            strat_test.populate_buy_sell()
            bt_result_test = strat_test.run_backtest(initial_wallet=1000, leverage=3, max_var=0)

            if bt_result_test is None:
                test_metrics = None
                test_score = -np.inf
            else:
                test_score = self.calculate_composite_score(bt_result_test)
                test_metrics = bt_result_test.copy()

            del strat_test

        except Exception as e:
            test_metrics = None
            test_score = -np.inf

        # Package results
        return {
            'window_id': window_info['window_id'],
            'coin': coin,
            'train_start': window_info['train_start'],
            'train_end': window_info['train_end'],
            'test_start': window_info['test_start'],
            'test_end': window_info['test_end'],
            'best_params': best_params,
            'train_score': best_score,
            'train_sharpe': best_train_metrics.get('sharpe_ratio', 0) if best_train_metrics else 0,
            'train_max_dd': best_train_metrics.get('max_drawdown', 0) if best_train_metrics else 0,
            'train_total_trades': best_train_metrics.get('total_trades', 0) if best_train_metrics else 0,
            'train_win_rate': best_train_metrics.get('win_rate', 0) if best_train_metrics else 0,
            'train_avg_profit': best_train_metrics.get('avg_profit', 0) if best_train_metrics else 0,
            'test_score': test_score,
            'test_sharpe': test_metrics.get('sharpe_ratio', 0) if test_metrics else 0,
            'test_max_dd': test_metrics.get('max_drawdown', 0) if test_metrics else 0,
            'test_total_trades': test_metrics.get('total_trades', 0) if test_metrics else 0,
            'test_win_rate': test_metrics.get('win_rate', 0) if test_metrics else 0,
            'test_avg_profit': test_metrics.get('avg_profit', 0) if test_metrics else 0,
        }

    def run_optimization(self, df_list: dict, default_params: dict = None) -> pd.DataFrame:
        """
        Run full walk-forward optimization
        """
        if default_params is None:
            default_params = {
                "wallet_exposure": 0.1,
                "bb_window": 100,
                "bb_std": 2.25,
                "long_ma_window": 500
            }

        # Create windows
        window_manager = WindowManager(df_list, self.config, self.oldest_pair)
        windows = window_manager.create_windows()

        print(f"Created {len(windows)} walk-forward windows")
        print(f"Training: {self.config.train_months} months, Testing: {self.config.test_months} months")
        print(f"Parameter combinations per coin: {len(self.param_grid)}")

        # Determine which coins to optimize
        coins_to_optimize = [self.pair_list[0]] if self.config.test_first_coin_only else self.pair_list
        coins_count = len(coins_to_optimize)

        print(f"Coins to optimize: {coins_count} ({'FIRST COIN ONLY: ' + coins_to_optimize[0] if self.config.test_first_coin_only else 'all coins'})")
        print(f"Total backtests: {len(windows) * coins_count * len(self.param_grid):,}")
        print("\nStarting optimization...\n")

        all_results = []

        # Iterate through windows
        for window in tqdm(windows, desc="Windows"):
            # Get train/test data for this window
            train_data, test_data = window_manager.get_window_data(window)

            # Optimize each coin
            for coin in coins_to_optimize:
                result = self.optimize_coin_on_window(coin, train_data, test_data, window, default_params)

                if result is not None:
                    all_results.append(result)

            # Memory cleanup
            del train_data, test_data
            gc.collect()

            # Save checkpoint every 5 windows
            if (window['window_id'] + 1) % 5 == 0:
                checkpoint_df = pd.DataFrame(all_results)
                checkpoint_df.to_csv(f'wfo_checkpoint_window_{window["window_id"]}.csv', index=False)
                print(f"\nCheckpoint saved at window {window['window_id']}")

        # Create final DataFrame
        results_df = pd.DataFrame(all_results)

        # Calculate score degradation
        results_df['score_degradation_pct'] = ((results_df['train_score'] - results_df['test_score']) /
                                                results_df['train_score'] * 100)

        print("\n\nOptimization complete!")
        print(f"Total results: {len(results_df)} (windows × coins)")

        return results_df

class ResultsAnalyzer:
    """Analyze and visualize walk-forward optimization results"""

    def __init__(self, results_df: pd.DataFrame):
        self.results_df = results_df

    def generate_summary_table(self) -> pd.DataFrame:
        """Generate summary table by coin"""
        summary = []

        for coin in self.results_df['coin'].unique():
            coin_data = self.results_df[self.results_df['coin'] == coin]

            # Calculate parameter stability (mode frequency)
            param_cols = ['bb_window', 'bb_std', 'long_ma_window', 'wallet_exposure']
            stability_scores = []

            for param in param_cols:
                param_values = [row['best_params'][param] for _, row in coin_data.iterrows()]
                if len(param_values) > 0:
                    mode_freq = Counter(param_values).most_common(1)[0][1] / len(param_values)
                    stability_scores.append(mode_freq)

            avg_stability = np.mean(stability_scores) if stability_scores else 0

            if avg_stability > 0.5:
                stability_label = "High"
            elif avg_stability > 0.3:
                stability_label = "Medium"
            else:
                stability_label = "Low"

            summary.append({
                'Coin': coin,
                'Avg Train Score': coin_data['train_score'].mean(),
                'Avg Test Score': coin_data['test_score'].mean(),
                'Avg Test Sharpe': coin_data['test_sharpe'].mean(),
                'Avg Test MaxDD': coin_data['test_max_dd'].mean(),
                'Score Degrad %': coin_data['score_degradation_pct'].mean(),
                'Param Stability': stability_label,
                'Windows Count': len(coin_data)
            })

        summary_df = pd.DataFrame(summary)
        summary_df = summary_df.sort_values('Avg Test Score', ascending=False)

        return summary_df

    def get_most_stable_parameters(self, coin: str) -> dict:
        """Get most stable (mode) parameters for a coin"""
        coin_data = self.results_df[self.results_df['coin'] == coin]

        # Get all parameter values
        bb_windows = [row['best_params']['bb_window'] for _, row in coin_data.iterrows()]
        bb_stds = [row['best_params']['bb_std'] for _, row in coin_data.iterrows()]
        long_mas = [row['best_params']['long_ma_window'] for _, row in coin_data.iterrows()]
        exposures = [row['best_params']['wallet_exposure'] for _, row in coin_data.iterrows()]

        # Find mode (most common value)
        stable_params = {
            'bb_window': Counter(bb_windows).most_common(1)[0][0] if bb_windows else 100,
            'bb_std': Counter(bb_stds).most_common(1)[0][0] if bb_stds else 2.25,
            'long_ma_window': Counter(long_mas).most_common(1)[0][0] if long_mas else 500,
            'wallet_exposure': Counter(exposures).most_common(1)[0][0] if exposures else 0.1
        }

        return stable_params

# ==========================================
# FONCTIONS D'EXÉCUTION ENCAPSULÉES
# ==========================================

def run_walk_forward_optimization(df_list, pair_list, oldest_pair, BollingerTrend, config=None):
    """
    Fonction principale pour exécuter l'optimisation walk-forward

    Args:
        df_list: Dictionnaire des données
        pair_list: Liste des paires
        oldest_pair: Paire la plus ancienne
        BollingerTrend: Classe de stratégie
        config: Configuration (optionnel)

    Returns:
        DataFrame avec les résultats
    """
    if config is None:
        config = WalkForwardConfig(
            train_months=12,
            test_months=3,
            step_months=3,
            anchored=True,
            test_first_coin_only=True,
            parameter_ranges={
                'bb_window': [75, 100, 125],
                'bb_std': [2.0, 2.25, 2.5],
                'long_ma_window': [400, 500, 600],
                'wallet_exposure': [0.075, 0.1, 0.125]
            }
        )

    default_params = {
        "wallet_exposure": 0.1,
        "bb_window": 100,
        "bb_std": 2.25,
        "long_ma_window": 500
    }

    optimizer = WalkForwardOptimizer(
        config=config,
        pair_list=pair_list,
        oldest_pair=oldest_pair,
        BollingerTrend=BollingerTrend
    )

    results_df = optimizer.run_optimization(df_list, default_params)
    results_df.to_csv('walk_forward_optimization_results.csv', index=False)
    print("\n✅ Résultats sauvegardés dans 'walk_forward_optimization_results.csv'")

    return results_df

def analyze_walk_forward_results(results_csv='walk_forward_optimization_results.csv'):
    """
    Analyser les résultats de l'optimisation walk-forward

    Args:
        results_csv: Chemin vers le fichier CSV des résultats

    Returns:
        Dictionnaire avec les paramètres optimisés par coin
    """
    results_df = pd.read_csv(results_csv)
    results_df['best_params'] = results_df['best_params'].apply(ast.literal_eval)

    analyzer = ResultsAnalyzer(results_df)

    # 1. Tableau récapitulatif
    print("=" * 80)
    print("TABLEAU RÉCAPITULATIF PAR COIN")
    print("=" * 80)
    summary = analyzer.generate_summary_table()
    print(summary.to_string(index=False))

    # 2. Paramètres optimisés
    print("\n\nPARAMÈTRES OPTIMISÉS RECOMMANDÉS:")
    print("=" * 80)
    optimized_params_coin = {}
    for coin in results_df['coin'].unique():
        stable_params = analyzer.get_most_stable_parameters(coin)
        optimized_params_coin[coin] = {
            "wallet_exposure": stable_params['wallet_exposure'],
            "bb_window": stable_params['bb_window'],
            "bb_std": stable_params['bb_std'],
            "long_ma_window": stable_params['long_ma_window']
        }
        print(f"{coin}: {optimized_params_coin[coin]}")

    return optimized_params_coin

print("✅ Walk-Forward Optimization functions loaded successfully")
print("   Pour exécuter: run_walk_forward_optimization(df_list, pair_list, oldest_pair, BollingerTrend)")
print("   Pour analyser: analyze_walk_forward_results('walk_forward_optimization_results.csv')")
