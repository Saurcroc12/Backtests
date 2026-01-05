# Guide d'intégration des optimizers

## Structure du notebook mise à jour

### Cellules 1-6: Inchangées
- Cell 0: Imports
- Cell 1: ValueAtRisk class
- Cell 2: BollingerTrend class
- Cell 3: Chargement des données
- Cell 4: Backtest de base
- Cell 5-6: Visualisations

### Nouvelle Cellule 7: Simple Optimizer (NOUVEAU - AVANT walk-forward)

```python
# ==========================================
# OPTIMIZER SIMPLE AVEC HEATMAPS GAUSSIENNES
# ==========================================

# Importer l'optimizer simple
from simple_optimizer import SimpleParameterOptimizer

# Créer l'optimizer
simple_opt = SimpleParameterOptimizer(
    df_list=df_list,
    pair_list=pair_list,
    oldest_pair=oldest_pair,
    BollingerTrend=BollingerTrend,
    initial_wallet=1000,
    leverage=3,
    max_var=1
)

# Définir les plages de paramètres à tester
# AJUSTEZ CES VALEURS SELON VOS BESOINS
simple_opt.create_parameter_ranges(
    bb_window_range=(50, 200, 25),           # (min, max, step) → teste 50, 75, 100, 125, 150, 175, 200
    bb_std_range=(1.5, 3.5, 0.5),            # → teste 1.5, 2.0, 2.5, 3.0, 3.5
    long_ma_window_range=(200, 800, 100),    # → teste 200, 300, 400, 500, 600, 700, 800
    wallet_exposure=0.1,                     # Fixe
    optimize_coin="BTC/USDT"                 # Coin à optimiser (les autres utilisent params par défaut)
)

# DÉCOMMENTEZ POUR EXÉCUTER L'OPTIMISATION
# results_df = simple_opt.run_optimization()
# simple_opt.save_results('simple_optimization_results.csv')
```

### Nouvelle Cellule 8: Visualisation Heatmaps (NOUVEAU)

```python
# ==========================================
# VISUALISATION DES HEATMAPS AVEC FILTRE GAUSSIEN
# ==========================================

# DÉCOMMENTEZ POUR AFFICHER LES HEATMAPS

# 1. Heatmaps du Sharpe Ratio (recommandé)
# simple_opt.plot_heatmaps_with_gaussian_filter(sigma=1.0, metric='sharpe_ratio')

# 2. Heatmaps du Calmar Ratio
# simple_opt.plot_heatmaps_with_gaussian_filter(sigma=1.0, metric='calmar_ratio')

# 3. Heatmaps du Max Drawdown
# simple_opt.plot_heatmaps_with_gaussian_filter(sigma=1.0, metric='max_drawdown')

# 4. Afficher les meilleures combinaisons
# best_params = simple_opt.get_best_parameters(top_n=5, metric='sharpe_ratio')

# 5. Obtenir la recommandation finale
# recommended_params = simple_opt.recommend_parameters()
```

### Nouvelle Cellule 9: Walk-Forward Optimization (ENCAPSULÉ)

```python
# ==========================================
# WALK-FORWARD OPTIMIZATION (ENCAPSULÉ)
# ==========================================

# Importer les fonctions walk-forward
from walk_forward_functions import (
    WalkForwardConfig,
    run_walk_forward_optimization,
    analyze_walk_forward_results
)

# Configuration walk-forward
wf_config = WalkForwardConfig(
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

# DÉCOMMENTEZ POUR EXÉCUTER L'OPTIMISATION WALK-FORWARD
# wf_results = run_walk_forward_optimization(
#     df_list=df_list,
#     pair_list=pair_list,
#     oldest_pair=oldest_pair,
#     BollingerTrend=BollingerTrend,
#     config=wf_config
# )
```

### Nouvelle Cellule 10: Analyse Walk-Forward Results (ENCAPSULÉ)

```python
# ==========================================
# ANALYSE DES RÉSULTATS WALK-FORWARD (ENCAPSULÉ)
# ==========================================

# DÉCOMMENTEZ POUR ANALYSER LES RÉSULTATS
# optimized_params = analyze_walk_forward_results('walk_forward_optimization_results.csv')
```

## Workflow recommandé

### Phase 1: Optimisation simple (rapide)
1. **Décommentez la Cellule 7** pour créer et exécuter l'optimizer simple
2. **Décommentez la Cellule 8** pour visualiser les heatmaps
3. **Analysez les résultats** pour identifier les zones optimales
4. **Utilisez les paramètres recommandés** comme point de départ

### Phase 2: Validation walk-forward (plus long, plus robuste)
1. **Optionnel**: Utilisez les résultats de l'optimizer simple pour réduire les plages dans walk-forward
2. **Décommentez la Cellule 9** pour exécuter l'optimisation walk-forward
3. **Décommentez la Cellule 10** pour analyser les résultats
4. **Comparez** les paramètres walk-forward avec les résultats de l'optimizer simple

## Exemples d'utilisation

### Exemple 1: Optimisation rapide pour tests
```python
# Cell 7
simple_opt.create_parameter_ranges(
    bb_window_range=(75, 125, 25),      # Seulement 3 valeurs: 75, 100, 125
    bb_std_range=(2.0, 2.5, 0.25),      # Seulement 3 valeurs: 2.0, 2.25, 2.5
    long_ma_window_range=(400, 600, 100), # Seulement 3 valeurs: 400, 500, 600
)
# Total: 3 × 3 × 3 = 27 combinaisons (~5 minutes)
```

### Exemple 2: Optimisation complète
```python
# Cell 7
simple_opt.create_parameter_ranges(
    bb_window_range=(50, 200, 10),      # 16 valeurs
    bb_std_range=(1.5, 3.5, 0.25),      # 9 valeurs
    long_ma_window_range=(200, 800, 50), # 13 valeurs
)
# Total: 16 × 9 × 13 = 1,872 combinaisons (~1-2 heures)
```

### Exemple 3: Affinage autour d'une zone optimale
```python
# Après avoir identifié une zone optimale avec l'optimizer simple
# Par exemple: bb_window~100, bb_std~2.25, long_ma~500

simple_opt.create_parameter_ranges(
    bb_window_range=(80, 120, 5),       # 9 valeurs autour de 100
    bb_std_range=(2.0, 2.75, 0.125),    # 7 valeurs autour de 2.25
    long_ma_window_range=(400, 600, 25), # 9 valeurs autour de 500
)
# Total: 9 × 7 × 9 = 567 combinaisons (~30 minutes)
```

## Interprétation des heatmaps

### Filtre Gaussien (sigma)
- **sigma = 0.5**: Peu de lissage, détails précis mais bruité
- **sigma = 1.0**: Bon équilibre (recommandé)
- **sigma = 2.0**: Beaucoup de lissage, tendances générales

### Zones à rechercher
- **Zones vertes/jaunes**: Bonnes performances
- **Zones rouges**: Mauvaises performances
- **Plateaux verts**: Zones robustes (paramètres stables)
- **Pics isolés**: Risque d'overfitting

### Recommandations
1. Privilégiez les **zones larges** de couleur chaude (robustesse)
2. Évitez les **pics isolés** entourés de rouge (instabilité)
3. Comparez **plusieurs métriques** (Sharpe, Calmar, Drawdown)
4. Validez avec **walk-forward** pour éviter l'overfitting

## Différences entre les deux optimizers

| Critère | Simple Optimizer | Walk-Forward Optimizer |
|---------|-----------------|------------------------|
| Vitesse | Rapide (minutes à heures) | Lent (heures à jours) |
| Overfitting | Risque élevé | Risque faible (validation out-of-sample) |
| Usage | Exploration initiale | Validation finale |
| Visualisation | Heatmaps gaussiennes | Évolution temporelle |
| Complexité | Simple | Complexe |

## Recommandation finale

1. **Commencez** avec le Simple Optimizer pour explorer rapidement
2. **Identifiez** les zones optimales via les heatmaps
3. **Affinez** avec une optimisation plus précise dans ces zones
4. **Validez** avec le Walk-Forward Optimizer sur les paramètres prometteurs
5. **Utilisez** les paramètres qui performent bien dans les DEUX optimizers

---

**Note**: Pour éviter de déclencher accidentellement des optimisations longues,
**TOUTES les lignes d'exécution sont commentées par défaut**.
Décommentez uniquement quand vous êtes prêt à lancer l'optimisation.
