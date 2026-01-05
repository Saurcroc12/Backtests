# ==========================================
# OPTIMIZER SIMPLE AVEC HEATMAPS GAUSSIENNES
# ==========================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.ndimage import gaussian_filter
from tqdm.notebook import tqdm
import warnings
warnings.filterwarnings('ignore')

class SimpleParameterOptimizer:
    """
    Optimiseur simple qui teste des plages de paramètres avec incréments personnalisables
    et affiche des heatmaps filtrées pour visualiser les zones optimales
    """

    def __init__(self, df_list, pair_list, oldest_pair, BollingerTrend,
                 initial_wallet=1000, leverage=3, max_var=0):
        """
        Args:
            df_list: Dictionnaire des DataFrames par paire
            pair_list: Liste des paires à trader
            oldest_pair: Paire la plus ancienne (référence temporelle)
            BollingerTrend: Classe de stratégie
            initial_wallet: Capital initial
            leverage: Effet de levier
            max_var: VaR maximale (0 pour désactiver)
        """
        self.df_list = df_list
        self.pair_list = pair_list
        self.oldest_pair = oldest_pair
        self.BollingerTrend = BollingerTrend
        self.initial_wallet = initial_wallet
        self.leverage = leverage
        self.max_var = max_var

    def create_parameter_ranges(self,
                                bb_window_range=(50, 200, 10),
                                bb_std_range=(1.5, 3.5, 0.25),
                                long_ma_window_range=(200, 800, 50),
                                wallet_exposure=0.1,
                                optimize_coin=None):
        """
        Créer les plages de paramètres à tester

        Args:
            bb_window_range: (min, max, step) pour bb_window
            bb_std_range: (min, max, step) pour bb_std
            long_ma_window_range: (min, max, step) pour long_ma_window
            wallet_exposure: Exposition du wallet (fixe)
            optimize_coin: Coin à optimiser (None = tous les coins utilisent les mêmes params)

        Returns:
            dict avec les plages générées
        """
        self.optimize_coin = optimize_coin if optimize_coin else self.pair_list[0]
        self.wallet_exposure = wallet_exposure

        # Générer les plages
        bb_windows = np.arange(bb_window_range[0], bb_window_range[1] + bb_window_range[2], bb_window_range[2])
        bb_stds = np.arange(bb_std_range[0], bb_std_range[1] + bb_std_range[2], bb_std_range[2])
        long_ma_windows = np.arange(long_ma_window_range[0], long_ma_window_range[1] + long_ma_window_range[2], long_ma_window_range[2])

        self.param_ranges = {
            'bb_window': bb_windows.tolist(),
            'bb_std': np.round(bb_stds, 2).tolist(),
            'long_ma_window': long_ma_windows.tolist()
        }

        total_combinations = len(self.param_ranges['bb_window']) * \
                           len(self.param_ranges['bb_std']) * \
                           len(self.param_ranges['long_ma_window'])

        print(f"Plages de paramètres créées:")
        print(f"  bb_window: {len(self.param_ranges['bb_window'])} valeurs ({self.param_ranges['bb_window'][0]} à {self.param_ranges['bb_window'][-1]})")
        print(f"  bb_std: {len(self.param_ranges['bb_std'])} valeurs ({self.param_ranges['bb_std'][0]} à {self.param_ranges['bb_std'][-1]})")
        print(f"  long_ma_window: {len(self.param_ranges['long_ma_window'])} valeurs ({self.param_ranges['long_ma_window'][0]} à {self.param_ranges['long_ma_window'][-1]})")
        print(f"  wallet_exposure: {wallet_exposure} (fixe)")
        print(f"  Coin optimisé: {self.optimize_coin}")
        print(f"\nTotal de combinaisons à tester: {total_combinations:,}")

        return self.param_ranges

    def run_optimization(self):
        """
        Exécuter l'optimisation complète sur toutes les combinaisons de paramètres

        Returns:
            DataFrame avec les résultats de chaque combinaison
        """
        if not hasattr(self, 'param_ranges'):
            raise ValueError("Appelez d'abord create_parameter_ranges()")

        results = []
        total_combinations = len(self.param_ranges['bb_window']) * \
                           len(self.param_ranges['bb_std']) * \
                           len(self.param_ranges['long_ma_window'])

        print(f"\nDémarrage de l'optimisation...")
        print(f"Cela peut prendre plusieurs minutes selon le nombre de combinaisons.\n")

        # Créer une barre de progression
        with tqdm(total=total_combinations, desc="Optimisation") as pbar:
            for bb_window in self.param_ranges['bb_window']:
                for bb_std in self.param_ranges['bb_std']:
                    for long_ma_window in self.param_ranges['long_ma_window']:
                        try:
                            # Créer params_coin
                            params_coin = {}
                            for pair in self.pair_list:
                                if pair == self.optimize_coin:
                                    params_coin[pair] = {
                                        'bb_window': int(bb_window),
                                        'bb_std': float(bb_std),
                                        'long_ma_window': int(long_ma_window),
                                        'wallet_exposure': self.wallet_exposure
                                    }
                                else:
                                    # Paramètres par défaut pour les autres coins
                                    params_coin[pair] = {
                                        'bb_window': 100,
                                        'bb_std': 2.25,
                                        'long_ma_window': 500,
                                        'wallet_exposure': self.wallet_exposure
                                    }

                            # Exécuter le backtest
                            strat = self.BollingerTrend(
                                df_list=self.df_list,
                                oldest_pair=self.oldest_pair,
                                parameters_obj=params_coin,
                                type=["long", "short"]
                            )
                            strat.populate_indicators()
                            strat.populate_buy_sell()
                            bt_result = strat.run_backtest(
                                initial_wallet=self.initial_wallet,
                                leverage=self.leverage,
                                max_var=self.max_var
                            )

                            if bt_result is not None:
                                # Calculer le Calmar ratio
                                df_days = bt_result['days'].copy()
                                df_days['evolution'] = df_days['wallet'].diff()
                                df_days['daily_return'] = df_days['evolution'] / df_days['wallet'].shift(1)
                                calmar = (df_days["daily_return"].mean() * 365) / abs(bt_result['max_drawdown']) \
                                         if bt_result['max_drawdown'] != 0 else 0

                                results.append({
                                    'bb_window': int(bb_window),
                                    'bb_std': float(bb_std),
                                    'long_ma_window': int(long_ma_window),
                                    'sharpe_ratio': bt_result.get('sharpe_ratio', 0),
                                    'calmar_ratio': calmar,
                                    'max_drawdown': bt_result.get('max_drawdown', 0),
                                    'total_trades': bt_result.get('total_trades', 0),
                                    'win_rate': bt_result.get('win_rate', 0),
                                    'avg_profit': bt_result.get('avg_profit', 0),
                                    'final_wallet': bt_result.get('wallet', self.initial_wallet)
                                })
                            else:
                                # Pas de trades = résultat invalide
                                results.append({
                                    'bb_window': int(bb_window),
                                    'bb_std': float(bb_std),
                                    'long_ma_window': int(long_ma_window),
                                    'sharpe_ratio': -999,
                                    'calmar_ratio': -999,
                                    'max_drawdown': -999,
                                    'total_trades': 0,
                                    'win_rate': 0,
                                    'avg_profit': 0,
                                    'final_wallet': self.initial_wallet
                                })

                            del strat, bt_result

                        except Exception as e:
                            # En cas d'erreur, enregistrer un résultat invalide
                            results.append({
                                'bb_window': int(bb_window),
                                'bb_std': float(bb_std),
                                'long_ma_window': int(long_ma_window),
                                'sharpe_ratio': -999,
                                'calmar_ratio': -999,
                                'max_drawdown': -999,
                                'total_trades': 0,
                                'win_rate': 0,
                                'avg_profit': 0,
                                'final_wallet': self.initial_wallet
                            })

                        pbar.update(1)

        self.results_df = pd.DataFrame(results)

        # Filtrer les résultats invalides pour l'analyse
        self.valid_results = self.results_df[self.results_df['sharpe_ratio'] != -999].copy()

        # Calculer le pourcentage de gains pour tous les résultats valides
        self.valid_results['gain_pct'] = ((self.valid_results['final_wallet'] - self.initial_wallet) / self.initial_wallet) * 100
        self.results_df['gain_pct'] = ((self.results_df['final_wallet'] - self.initial_wallet) / self.initial_wallet) * 100

        print(f"\n✅ Optimisation terminée!")
        print(f"   Combinaisons testées: {len(self.results_df)}")
        print(f"   Résultats valides: {len(self.valid_results)} ({len(self.valid_results)/len(self.results_df)*100:.1f}%)")

        return self.results_df

    def plot_heatmaps_with_gaussian_filter(self, sigma=1.0, metric='sharpe_ratio'):
        """
        Créer des heatmaps avec filtre gaussien pour visualiser les zones optimales

        Args:
            sigma: Écart-type du filtre gaussien (plus élevé = plus de lissage)
            metric: Métrique à afficher ('sharpe_ratio', 'calmar_ratio', 'gain_pct', 'max_drawdown', etc.)
        """
        if not hasattr(self, 'valid_results'):
            raise ValueError("Appelez d'abord run_optimization()")

        # Calculer le pourcentage de gains si pas déjà fait
        if 'gain_pct' not in self.valid_results.columns:
            self.valid_results.loc[:, 'gain_pct'] = ((self.valid_results['final_wallet'] - self.initial_wallet) / self.initial_wallet) * 100

        metric_labels = {
            'sharpe_ratio': 'Sharpe Ratio',
            'calmar_ratio': 'Calmar Ratio',
            'max_drawdown': 'Max Drawdown (%)',
            'gain_pct': 'Gain (%)',
            'win_rate': 'Win Rate',
            'final_wallet': 'Final Wallet ($)'
        }

        fig = plt.figure(figsize=(20, 12))
        fig.suptitle(f'Heatmaps avec Filtre Gaussien (σ={sigma}) - {metric_labels.get(metric, metric)} - Coin: {self.optimize_coin}',
                    fontsize=16, fontweight='bold')

        # 1. bb_window vs bb_std
        ax1 = plt.subplot(2, 3, 1)
        self._create_heatmap(ax1, 'bb_window', 'bb_std', 'long_ma_window', metric, sigma)

        # 2. bb_window vs long_ma_window
        ax2 = plt.subplot(2, 3, 2)
        self._create_heatmap(ax2, 'bb_window', 'long_ma_window', 'bb_std', metric, sigma)

        # 3. bb_std vs long_ma_window
        ax3 = plt.subplot(2, 3, 3)
        self._create_heatmap(ax3, 'bb_std', 'long_ma_window', 'bb_window', metric, sigma)

        # 4-6: Même chose mais pour une valeur médiane du 3ème paramètre
        ax4 = plt.subplot(2, 3, 4)
        self._create_heatmap_at_median(ax4, 'bb_window', 'bb_std', 'long_ma_window', metric, sigma)

        ax5 = plt.subplot(2, 3, 5)
        self._create_heatmap_at_median(ax5, 'bb_window', 'long_ma_window', 'bb_std', metric, sigma)

        ax6 = plt.subplot(2, 3, 6)
        self._create_heatmap_at_median(ax6, 'bb_std', 'long_ma_window', 'bb_window', metric, sigma)

        plt.tight_layout()
        plt.show()

    def _create_heatmap(self, ax, param1, param2, param3, metric, sigma):
        """Créer une heatmap moyennée sur param3"""
        # Grouper par param1 et param2, moyenner param3
        grouped = self.valid_results.groupby([param1, param2])[metric].mean().unstack(fill_value=np.nan)

        # Appliquer filtre gaussien
        if not grouped.empty:
            data_filtered = gaussian_filter(grouped.fillna(grouped.mean()).values, sigma=sigma)

            # Créer heatmap
            im = ax.imshow(data_filtered, cmap='RdYlGn', aspect='auto', origin='lower',
                          vmin=np.nanpercentile(self.valid_results[metric], 5),
                          vmax=np.nanpercentile(self.valid_results[metric], 95))

            # Labels
            ax.set_xticks(range(len(grouped.columns)))
            ax.set_yticks(range(len(grouped.index)))
            ax.set_xticklabels(grouped.columns, rotation=45, ha='right', fontsize=8)
            ax.set_yticklabels(grouped.index, fontsize=8)
            ax.set_xlabel(param2, fontsize=10, fontweight='bold')
            ax.set_ylabel(param1, fontsize=10, fontweight='bold')
            ax.set_title(f'{param1} vs {param2}\n(moyenné sur {param3})', fontsize=10)

            # Colorbar
            plt.colorbar(im, ax=ax, label=metric)

    def _create_heatmap_at_median(self, ax, param1, param2, param3, metric, sigma):
        """Créer une heatmap à la valeur médiane de param3"""
        median_value = self.valid_results[param3].median()
        closest_value = min(self.valid_results[param3].unique(), key=lambda x: abs(x - median_value))

        # Filtrer pour la valeur médiane de param3
        subset = self.valid_results[self.valid_results[param3] == closest_value]

        if not subset.empty:
            grouped = subset.groupby([param1, param2])[metric].mean().unstack(fill_value=np.nan)

            # Appliquer filtre gaussien
            data_filtered = gaussian_filter(grouped.fillna(grouped.mean()).values, sigma=sigma)

            # Créer heatmap
            im = ax.imshow(data_filtered, cmap='RdYlGn', aspect='auto', origin='lower',
                          vmin=np.nanpercentile(self.valid_results[metric], 5),
                          vmax=np.nanpercentile(self.valid_results[metric], 95))

            # Labels
            ax.set_xticks(range(len(grouped.columns)))
            ax.set_yticks(range(len(grouped.index)))
            ax.set_xticklabels(grouped.columns, rotation=45, ha='right', fontsize=8)
            ax.set_yticklabels(grouped.index, fontsize=8)
            ax.set_xlabel(param2, fontsize=10, fontweight='bold')
            ax.set_ylabel(param1, fontsize=10, fontweight='bold')
            ax.set_title(f'{param1} vs {param2}\n({param3}={closest_value})', fontsize=10)

            # Colorbar
            plt.colorbar(im, ax=ax, label=metric)

    def get_best_parameters(self, top_n=5, metric='sharpe_ratio'):
        """
        Obtenir les meilleures combinaisons de paramètres

        Args:
            top_n: Nombre de meilleures combinaisons à retourner
            metric: Métrique à optimiser

        Returns:
            DataFrame avec les top_n meilleures combinaisons
        """
        if not hasattr(self, 'valid_results'):
            raise ValueError("Appelez d'abord run_optimization()")

        # Trier par la métrique
        ascending = True if 'drawdown' in metric.lower() else False
        best_results = self.valid_results.sort_values(metric, ascending=ascending).head(top_n)

        print(f"\n{'='*80}")
        print(f"TOP {top_n} COMBINAISONS DE PARAMÈTRES (métrique: {metric})")
        print(f"{'='*80}\n")

        for idx, (i, row) in enumerate(best_results.iterrows(), 1):
            print(f"{idx}. {metric} = {row[metric]:.3f}")
            print(f"   bb_window = {int(row['bb_window'])}")
            print(f"   bb_std = {row['bb_std']:.2f}")
            print(f"   long_ma_window = {int(row['long_ma_window'])}")
            print(f"   Sharpe: {row['sharpe_ratio']:.2f} | Calmar: {row['calmar_ratio']:.2f} | MaxDD: {row['max_drawdown']:.2f}%")
            print(f"   Trades: {int(row['total_trades'])} | Win Rate: {row['win_rate']*100:.1f}% | Final: ${row['final_wallet']:,.2f}")
            print()

        return best_results

    def get_best_by_criteria(self, top_n=3):
        """
        Afficher les meilleurs paramètres selon différents critères

        Args:
            top_n: Nombre de résultats à afficher par critère

        Returns:
            Dict avec les meilleurs résultats par critère
        """
        if not hasattr(self, 'valid_results'):
            raise ValueError("Appelez d'abord run_optimization()")

        # Calculer le pourcentage de gains si pas déjà fait
        if 'gain_pct' not in self.valid_results.columns:
            self.valid_results.loc[:, 'gain_pct'] = ((self.valid_results['final_wallet'] - self.initial_wallet) / self.initial_wallet) * 100

        print(f"\n{'='*100}")
        print(f"MEILLEURS PARAMÈTRES PAR CRITÈRE (Top {top_n})")
        print(f"{'='*100}\n")

        results = {}

        # 1. Plus gros gains (%)
        print("🚀 1. PLUS GROS GAINS (%) - Maximum de profit")
        print("-" * 100)
        best_gains = self.valid_results.nlargest(top_n, 'gain_pct')
        results['best_gains'] = best_gains
        for idx, (i, row) in enumerate(best_gains.iterrows(), 1):
            print(f"\n  {idx}. Gain: +{row['gain_pct']:.2f}% (${self.initial_wallet:,.0f} → ${row['final_wallet']:,.2f})")
            print(f"     bb_window={int(row['bb_window'])}, bb_std={row['bb_std']:.2f}, long_ma={int(row['long_ma_window'])}, exposure={self.wallet_exposure:.3f}")
            print(f"     Sharpe: {row['sharpe_ratio']:.2f} | MaxDD: {row['max_drawdown']:.2f}% | Trades: {int(row['total_trades'])} | WinRate: {row['win_rate']*100:.1f}%")

        # 2. Plus faible drawdown (moins risqué)
        print(f"\n\n🛡️  2. PLUS FAIBLE DRAWDOWN - Minimum de risque")
        print("-" * 100)
        best_dd = self.valid_results.nlargest(top_n, 'max_drawdown')  # nlargest car DD est négatif
        results['best_drawdown'] = best_dd
        for idx, (i, row) in enumerate(best_dd.iterrows(), 1):
            print(f"\n  {idx}. MaxDD: {row['max_drawdown']:.2f}% (risque minimal)")
            print(f"     bb_window={int(row['bb_window'])}, bb_std={row['bb_std']:.2f}, long_ma={int(row['long_ma_window'])}, exposure={self.wallet_exposure:.3f}")
            print(f"     Sharpe: {row['sharpe_ratio']:.2f} | Gain: +{row['gain_pct']:.2f}% | Trades: {int(row['total_trades'])} | WinRate: {row['win_rate']*100:.1f}%")

        # 3. Meilleur Sharpe Ratio (meilleur risk-adjusted return)
        print(f"\n\n⚡ 3. MEILLEUR SHARPE RATIO - Meilleur rendement ajusté au risque")
        print("-" * 100)
        best_sharpe = self.valid_results.nlargest(top_n, 'sharpe_ratio')
        results['best_sharpe'] = best_sharpe
        for idx, (i, row) in enumerate(best_sharpe.iterrows(), 1):
            print(f"\n  {idx}. Sharpe: {row['sharpe_ratio']:.2f} (excellent risk/reward)")
            print(f"     bb_window={int(row['bb_window'])}, bb_std={row['bb_std']:.2f}, long_ma={int(row['long_ma_window'])}, exposure={self.wallet_exposure:.3f}")
            print(f"     Gain: +{row['gain_pct']:.2f}% | MaxDD: {row['max_drawdown']:.2f}% | Trades: {int(row['total_trades'])} | WinRate: {row['win_rate']*100:.1f}%")

        # 4. Meilleur Calmar Ratio
        print(f"\n\n📊 4. MEILLEUR CALMAR RATIO - Rendement par unité de drawdown")
        print("-" * 100)
        best_calmar = self.valid_results.nlargest(top_n, 'calmar_ratio')
        results['best_calmar'] = best_calmar
        for idx, (i, row) in enumerate(best_calmar.iterrows(), 1):
            print(f"\n  {idx}. Calmar: {row['calmar_ratio']:.2f}")
            print(f"     bb_window={int(row['bb_window'])}, bb_std={row['bb_std']:.2f}, long_ma={int(row['long_ma_window'])}, exposure={self.wallet_exposure:.3f}")
            print(f"     Gain: +{row['gain_pct']:.2f}% | MaxDD: {row['max_drawdown']:.2f}% | Trades: {int(row['total_trades'])} | WinRate: {row['win_rate']*100:.1f}%")

        # 5. Meilleur Win Rate
        print(f"\n\n🎯 5. MEILLEUR WIN RATE - Maximum de trades gagnants")
        print("-" * 100)
        best_winrate = self.valid_results.nlargest(top_n, 'win_rate')
        results['best_winrate'] = best_winrate
        for idx, (i, row) in enumerate(best_winrate.iterrows(), 1):
            print(f"\n  {idx}. Win Rate: {row['win_rate']*100:.1f}%")
            print(f"     bb_window={int(row['bb_window'])}, bb_std={row['bb_std']:.2f}, long_ma={int(row['long_ma_window'])}, exposure={self.wallet_exposure:.3f}")
            print(f"     Gain: +{row['gain_pct']:.2f}% | Sharpe: {row['sharpe_ratio']:.2f} | MaxDD: {row['max_drawdown']:.2f}% | Trades: {int(row['total_trades'])}")

        print(f"\n\n{'='*100}")
        print("💡 CONSEIL:")
        print("  • Plus gros gains = Maximum profit mais peut-être plus risqué")
        print("  • Plus faible DD = Sécurité maximale mais gains potentiellement plus faibles")
        print("  • Meilleur Sharpe = Bon compromis rendement/risque (RECOMMANDÉ)")
        print("  • Meilleur Calmar = Optimise le rendement par rapport au drawdown")
        print("  • Meilleur Win Rate = Trades souvent gagnants mais pas forcément les plus profitables")
        print(f"{'='*100}\n")

        return results

    def recommend_parameters(self):
        """
        Analyser les résultats et proposer des paramètres optimaux
        basés sur plusieurs métriques et la robustesse
        """
        if not hasattr(self, 'valid_results'):
            raise ValueError("Appelez d'abord run_optimization()")

        print(f"\n{'='*80}")
        print(f"RECOMMANDATION DE PARAMÈTRES OPTIMAUX")
        print(f"{'='*80}\n")

        # 1. Meilleur Sharpe
        best_sharpe_idx = self.valid_results['sharpe_ratio'].idxmax()
        best_sharpe = self.valid_results.loc[best_sharpe_idx]

        # 2. Meilleur Calmar
        best_calmar_idx = self.valid_results['calmar_ratio'].idxmax()
        best_calmar = self.valid_results.loc[best_calmar_idx]

        # 3. Meilleur drawdown (moins négatif)
        best_dd_idx = self.valid_results['max_drawdown'].idxmax()
        best_dd = self.valid_results.loc[best_dd_idx]

        # 4. Score composite (Sharpe + Calmar - abs(DD)/100)
        self.valid_results['composite_score'] = (
            self.valid_results['sharpe_ratio'] +
            self.valid_results['calmar_ratio'] -
            abs(self.valid_results['max_drawdown']) / 100
        )
        best_composite_idx = self.valid_results['composite_score'].idxmax()
        best_composite = self.valid_results.loc[best_composite_idx]

        print("1️⃣  MEILLEUR SHARPE RATIO:")
        self._print_params(best_sharpe)

        print("\n2️⃣  MEILLEUR CALMAR RATIO:")
        self._print_params(best_calmar)

        print("\n3️⃣  MEILLEUR DRAWDOWN (moins profond):")
        self._print_params(best_dd)

        print("\n4️⃣  MEILLEUR SCORE COMPOSITE (recommandé):")
        print("    → Score = Sharpe + Calmar - abs(MaxDD)/100")
        self._print_params(best_composite)

        # 5. Analyse de robustesse
        print(f"\n{'='*80}")
        print("ANALYSE DE ROBUSTESSE")
        print(f"{'='*80}\n")

        # Paramètres qui apparaissent fréquemment dans le top 10%
        top_10_pct = int(len(self.valid_results) * 0.1)
        top_performers = self.valid_results.nlargest(top_10_pct, 'composite_score')

        print(f"Analyse des {top_10_pct} meilleures combinaisons (top 10%):\n")

        for param in ['bb_window', 'bb_std', 'long_ma_window']:
            value_counts = top_performers[param].value_counts()
            most_common = value_counts.index[0]
            frequency = value_counts.iloc[0] / len(top_performers) * 100

            print(f"  {param}:")
            print(f"    Valeur la plus fréquente: {most_common} (apparaît dans {frequency:.1f}% du top 10%)")
            print(f"    Plage: {top_performers[param].min()} - {top_performers[param].max()}")
            print(f"    Médiane: {top_performers[param].median()}")
            print()

        # Recommandation finale
        print(f"{'='*80}")
        print("🎯 RECOMMANDATION FINALE")
        print(f"{'='*80}\n")
        print("Pour un bon équilibre entre performance et robustesse,")
        print("utilisez les paramètres du MEILLEUR SCORE COMPOSITE (4️⃣ ci-dessus)")
        print("\nParamètres recommandés:")
        print(f"  bb_window = {int(best_composite['bb_window'])}")
        print(f"  bb_std = {best_composite['bb_std']:.2f}")
        print(f"  long_ma_window = {int(best_composite['long_ma_window'])}")
        print(f"  wallet_exposure = {self.wallet_exposure}")

        return {
            'bb_window': int(best_composite['bb_window']),
            'bb_std': float(best_composite['bb_std']),
            'long_ma_window': int(best_composite['long_ma_window']),
            'wallet_exposure': self.wallet_exposure
        }

    def _print_params(self, row):
        """Afficher les paramètres et métriques d'une ligne"""
        print(f"    bb_window = {int(row['bb_window'])}")
        print(f"    bb_std = {row['bb_std']:.2f}")
        print(f"    long_ma_window = {int(row['long_ma_window'])}")
        print(f"    → Sharpe: {row['sharpe_ratio']:.2f} | Calmar: {row['calmar_ratio']:.2f} | MaxDD: {row['max_drawdown']:.2f}%")
        print(f"    → Trades: {int(row['total_trades'])} | Win Rate: {row['win_rate']*100:.1f}% | Final: ${row['final_wallet']:,.2f}")

    def save_results(self, filename='simple_optimization_results.csv'):
        """Sauvegarder les résultats dans un fichier CSV"""
        if hasattr(self, 'results_df'):
            self.results_df.to_csv(filename, index=False)
            print(f"\n✅ Résultats sauvegardés dans '{filename}'")
        else:
            print("❌ Aucun résultat à sauvegarder. Exécutez d'abord run_optimization()")

print("✅ SimpleParameterOptimizer class loaded successfully")
