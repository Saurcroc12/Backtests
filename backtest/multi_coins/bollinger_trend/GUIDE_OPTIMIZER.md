# 📊 Guide d'utilisation du Simple Optimizer

## ✅ Nouvelles fonctionnalités ajoutées

### 1. **Heatmaps multi-critères**
Les heatmaps peuvent maintenant afficher 4 métriques différentes :

#### **Sharpe Ratio** (Rendement ajusté au risque) ⭐ RECOMMANDÉ
```python
simple_opt.plot_heatmaps_with_gaussian_filter(sigma=1.0, metric='sharpe_ratio')
```
- **Usage** : Bon compromis entre rendement et risque
- **Couleurs chaudes** (vert/jaune) : Meilleur ratio rendement/risque
- **À privilégier pour** : Trading régulier et stable

#### **Gain %** (Maximum de profit) 🚀
```python
simple_opt.plot_heatmaps_with_gaussian_filter(sigma=1.0, metric='gain_pct')
```
- **Usage** : Maximiser les gains absolus
- **Couleurs chaudes** : Plus gros gains en %
- **Attention** : Peut être plus risqué (drawdown élevé possible)

#### **Max Drawdown** (Minimum de risque) 🛡️
```python
simple_opt.plot_heatmaps_with_gaussian_filter(sigma=1.0, metric='max_drawdown')
```
- **Usage** : Minimiser les pertes maximales
- **Couleurs chaudes** : Drawdown le moins profond (ex: -10% vs -50%)
- **À privilégier pour** : Trading conservateur et protection du capital

#### **Calmar Ratio** (Rendement/Drawdown) 📊
```python
simple_opt.plot_heatmaps_with_gaussian_filter(sigma=1.0, metric='calmar_ratio')
```
- **Usage** : Optimise le rendement par rapport au drawdown
- **Couleurs chaudes** : Meilleur rendement par unité de risque
- **Bon pour** : Équilibrer gains et sécurité

---

### 2. **Analyse par critères multiples** ⭐ NOUVEAU

```python
best_by_criteria = simple_opt.get_best_by_criteria(top_n=5)
```

Cette fonction affiche **automatiquement** le TOP 5 des meilleurs paramètres selon **5 critères** :

#### 🚀 **1. Plus gros gains (%)**
- Paramètres qui ont généré le **maximum de profit**
- Exemple : +2,500% de gains
- **Utiliser si** : Vous visez le profit maximum (attention au risque)

#### 🛡️ **2. Plus faible drawdown**
- Paramètres avec le **risque minimal**
- Exemple : MaxDD = -15% au lieu de -45%
- **Utiliser si** : Vous voulez protéger votre capital

#### ⚡ **3. Meilleur Sharpe Ratio**
- **RECOMMANDÉ** : Meilleur compromis rendement/risque
- Exemple : Sharpe = 2.5 (excellent)
- **Utiliser si** : Vous voulez un trading équilibré

#### 📊 **4. Meilleur Calmar Ratio**
- Optimise rendement par unité de drawdown
- Exemple : Calmar = 3.0 (très bon)
- **Utiliser si** : Vous voulez maximiser le rendement tout en limitant les DD

#### 🎯 **5. Meilleur Win Rate**
- Paramètres avec le **maximum de trades gagnants**
- Exemple : Win Rate = 65%
- **Attention** : Beaucoup de gains petits ≠ profit total élevé

---

## 📖 Exemple d'utilisation complète

### Étape 1 : Exécuter l'optimisation
```python
# Dans la cellule 8 du notebook
simple_opt.create_parameter_ranges(
    bb_window_range=(50, 200, 25),
    bb_std_range=(1.5, 3.5, 0.5),
    long_ma_window_range=(200, 800, 100),
    wallet_exposure=0.1,
    optimize_coin="BTC/USDT"
)

results_df = simple_opt.run_optimization()
```

### Étape 2 : Visualiser les heatmaps (choix de la métrique)
```python
# Dans la cellule 9 du notebook

# Option A : Optimiser le Sharpe Ratio (RECOMMANDÉ)
simple_opt.plot_heatmaps_with_gaussian_filter(sigma=1.0, metric='sharpe_ratio')

# Option B : Maximiser les gains
simple_opt.plot_heatmaps_with_gaussian_filter(sigma=1.0, metric='gain_pct')

# Option C : Minimiser le drawdown (sécurité)
simple_opt.plot_heatmaps_with_gaussian_filter(sigma=1.0, metric='max_drawdown')
```

### Étape 3 : Analyser les meilleurs paramètres par critère
```python
# Affiche automatiquement TOP 5 pour chaque critère
best_by_criteria = simple_opt.get_best_by_criteria(top_n=5)
```

**Output example** :
```
🚀 1. PLUS GROS GAINS (%)
  1. Gain: +2,847.56% ($1,000 → $29,475.60)
     bb_window=100, bb_std=2.5, long_ma=700, exposure=0.100
     Sharpe: 1.85 | MaxDD: -42.5% | Trades: 245 | WinRate: 38.4%

🛡️ 2. PLUS FAIBLE DRAWDOWN
  1. MaxDD: -18.23% (risque minimal)
     bb_window=150, bb_std=3.0, long_ma=800, exposure=0.100
     Sharpe: 1.12 | Gain: +856.34% | Trades: 178 | WinRate: 45.2%

⚡ 3. MEILLEUR SHARPE RATIO
  1. Sharpe: 2.34 (excellent risk/reward)
     bb_window=125, bb_std=2.5, long_ma=650, exposure=0.100
     Gain: +1,985.67% | MaxDD: -28.4% | Trades: 212 | WinRate: 41.5%
```

### Étape 4 : Obtenir la recommandation finale
```python
recommended_params = simple_opt.recommend_parameters()
```

---

## 💡 Comment choisir les bons paramètres ?

### Scénario 1 : **Trading agressif** (Maximum profit)
```python
# 1. Regarder les heatmaps de gain_pct
simple_opt.plot_heatmaps_with_gaussian_filter(sigma=1.0, metric='gain_pct')

# 2. Prendre les paramètres des "Plus gros gains"
best_by_criteria = simple_opt.get_best_by_criteria(top_n=3)
# → Utiliser les paramètres du #1 dans "Plus gros gains"
```
**✅ Avantage** : Profit maximum
**⚠️ Risque** : Drawdown potentiellement élevé

---

### Scénario 2 : **Trading conservateur** (Sécurité du capital)
```python
# 1. Regarder les heatmaps de max_drawdown
simple_opt.plot_heatmaps_with_gaussian_filter(sigma=1.0, metric='max_drawdown')

# 2. Prendre les paramètres du "Plus faible drawdown"
best_by_criteria = simple_opt.get_best_by_criteria(top_n=3)
# → Utiliser les paramètres du #1 dans "Plus faible drawdown"
```
**✅ Avantage** : Risque minimal
**⚠️ Inconvénient** : Gains potentiellement plus faibles

---

### Scénario 3 : **Trading équilibré** (RECOMMANDÉ) ⭐
```python
# 1. Regarder les heatmaps de sharpe_ratio
simple_opt.plot_heatmaps_with_gaussian_filter(sigma=1.0, metric='sharpe_ratio')

# 2. Prendre les paramètres du "Meilleur Sharpe Ratio"
best_by_criteria = simple_opt.get_best_by_criteria(top_n=3)
# → Utiliser les paramètres du #1 dans "Meilleur Sharpe Ratio"

# OU utiliser la recommandation automatique (score composite)
recommended_params = simple_opt.recommend_parameters()
```
**✅ Avantage** : Bon compromis rendement/risque
**✅ Robustesse** : Performances stables

---

## 🔍 Interprétation des heatmaps

### Zones vertes larges (plateaux) ✅
```
  bb_std
    ^
3.5 | 🟢🟢🟢
3.0 | 🟢🟢🟢  ← Zone stable et robuste
2.5 | 🟢🟢🟢
    +----------> bb_window
      100  125  150
```
**Bon signe** : Paramètres robustes, peu sensibles aux variations

### Pics isolés ⚠️
```
  bb_std
    ^
3.5 | 🔴🔴🔴
3.0 | 🔴🟢🔴  ← Pic isolé (risque overfitting)
2.5 | 🔴🔴🔴
    +----------> bb_window
      100  125  150
```
**Attention** : Overfitting probable, éviter ces paramètres

---

## 📊 Tableau de décision rapide

| Objectif | Heatmap à regarder | Critère à utiliser | Exemple params |
|----------|-------------------|-------------------|----------------|
| **Max profit** | `gain_pct` | Plus gros gains | bb_window=100, bb_std=2.5, long_ma=700 |
| **Min risque** | `max_drawdown` | Plus faible DD | bb_window=150, bb_std=3.0, long_ma=800 |
| **Équilibré** ⭐ | `sharpe_ratio` | Meilleur Sharpe | bb_window=125, bb_std=2.5, long_ma=650 |
| **Rendement/DD** | `calmar_ratio` | Meilleur Calmar | bb_window=125, bb_std=2.5, long_ma=700 |

---

## 🎯 Workflow recommandé

1. **Exécuter l'optimisation** (Cellule 8)
   ```python
   results_df = simple_opt.run_optimization()
   ```

2. **Visualiser TOUTES les heatmaps** (Cellule 9)
   ```python
   simple_opt.plot_heatmaps_with_gaussian_filter(sigma=1.0, metric='sharpe_ratio')
   simple_opt.plot_heatmaps_with_gaussian_filter(sigma=1.0, metric='gain_pct')
   simple_opt.plot_heatmaps_with_gaussian_filter(sigma=1.0, metric='max_drawdown')
   ```

3. **Comparer les critères**
   ```python
   best_by_criteria = simple_opt.get_best_by_criteria(top_n=5)
   ```

4. **Choisir selon votre profil**
   - Agressif → Plus gros gains
   - Conservateur → Plus faible DD
   - Équilibré → Meilleur Sharpe (recommandé)

5. **Valider avec Walk-Forward** (optionnel mais recommandé)
   - Utiliser les paramètres identifiés dans le Walk-Forward
   - Vérifier la robustesse sur différentes périodes

---

## 🚀 Exemple concret

```python
# 1. Optimiser
results_df = simple_opt.run_optimization()

# 2. Voir toutes les heatmaps
simple_opt.plot_heatmaps_with_gaussian_filter(sigma=1.0, metric='sharpe_ratio')
simple_opt.plot_heatmaps_with_gaussian_filter(sigma=1.0, metric='gain_pct')
simple_opt.plot_heatmaps_with_gaussian_filter(sigma=1.0, metric='max_drawdown')

# 3. Analyser tous les critères
best_by_criteria = simple_opt.get_best_by_criteria(top_n=5)

# 4. Décision : Je veux un bon équilibre
# → Je prends les paramètres du "Meilleur Sharpe Ratio"
# → bb_window=125, bb_std=2.5, long_ma=650

# 5. Appliquer ces paramètres
params_coin = create_params_coin(
    pair_list=pair_list,
    default_params={
        "wallet_exposure": 0.15,
        "bb_window": 125,
        "bb_std": 2.5,
        "long_ma_window": 650
    }
)

# 6. Lancer le backtest avec les nouveaux paramètres
strat = BollingerTrend(df_list=df_list, oldest_pair=oldest_pair, parameters_obj=params_coin, type=["long","short"])
strat.populate_indicators()
strat.populate_buy_sell()
bt_result = strat.run_backtest(initial_wallet=1000, leverage=2, max_var=3)
```

---

**Bon trading ! 📈💰**
