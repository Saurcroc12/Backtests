# Envelope Strategy - Multi Coins

Stratégie d'enveloppes avec DCA intelligent pour le trading multi-paires.

## 📁 Structure des fichiers

### `envelope_strategy.py`
Fichier Python contenant la classe `Strategy` avec le système de DCA intelligent.

**Fonctionnalités:**
- Support des poids pyramidaux (`position_weights`)
- Trading LONG et SHORT
- Gestion automatique des stop-loss
- Validation des paramètres

### `multi_envelope.ipynb`
Notebook de **backtesting manuel** pour tester votre stratégie avec des paramètres personnalisés.

**Usage:**
- Tester rapidement une configuration spécifique
- Analyser les résultats (trades, equity curve, etc.)
- Visualiser les performances

**Configuration par défaut:**
```python
position_weights: [0.2, 0.3, 0.5]  # DCA pyramidal progressif
envelopes: [0.07, 0.1, 0.15]
```

### `optimize_weights.ipynb`
Notebook d'**optimisation** pour trouver les meilleurs `position_weights`.

**Fonctionnalités:**
- Test de configurations prédéfinies
- Grid search exhaustif
- Visualisations (heatmaps, comparaisons)
- Score composite (Performance × Sharpe / |DD|)
- Recommandation finale

**Output:**
- Top 10 configurations
- Heatmaps de performance
- Meilleurs paramètres pour chaque métrique

### `optimize_envelopes.ipynb`
Notebook d'**optimisation** pour comparer les modes d'enveloppes et trouver les meilleurs paramètres.

**Fonctionnalités:**
- Test de 3 modes d'enveloppes (fixed, dynamic_atr, dynamic_bollinger)
- Configurations prédéfinies pour chaque mode
- Grid search pour ATR et Bollinger
- Persistence des résultats en CSV
- Comparaisons visuelles entre modes
- Recommandation finale

**Output:**
- Top 10 configurations globales
- Meilleure configuration par mode
- Graphiques de comparaison (boxplots, scatter plots)
- Sauvegarde dans optimization_results.csv

## 🚀 Quick Start

### 1. Backtesting Manuel

```python
# Dans multi_envelope.ipynb

# Modifier les weights si nécessaire
default_params = {
    "position_weights": [0.2, 0.3, 0.5],  # Modifier ici
    "envelopes": [0.07, 0.1, 0.15],
    ...
}

# Personnaliser par paire (optionnel)
params["BTC/USDT"]["position_weights"] = [0.15, 0.25, 0.6]

# Lancer le backtest
strat = Strategy(df_list, oldest_pair, type=["long","short"], params=params)
bt_result = strat.run_backtest(initial_wallet=1000, leverage=4, sl=0.4)
```

### 2. Optimisation des Weights

```python
# Dans optimize_weights.ipynb

# Exécuter toutes les cellules pour:
# 1. Tester les configurations prédéfinies
# 2. Lancer le grid search
# 3. Visualiser les heatmaps
# 4. Obtenir la recommandation finale
```

### 3. Optimisation des Enveloppes

```python
# Dans optimize_envelopes.ipynb

# Exécuter toutes les cellules pour:
# 1. Tester les configurations prédéfinies (fixed, ATR, Bollinger)
# 2. Lancer les grid searches ATR et Bollinger
# 3. Comparer les 3 modes visuellement
# 4. Obtenir la meilleure configuration globale
# 5. Sauvegarder tous les résultats en CSV
```

## 📊 Stratégies de Weights

### Distribution Égale (défaut classique)
```python
[0.333, 0.333, 0.334]
```
- Même montant sur chaque niveau
- Risk/reward équilibré

### Pyramide Progressive (recommandé)
```python
[0.2, 0.3, 0.5]
```
- Plus de capital sur les niveaux bas
- Meilleur prix moyen si continuation de la baisse
- Bon équilibre risk/reward

### Pyramide Aggressive
```python
[0.15, 0.25, 0.6]
```
- Concentration sur le dernier niveau
- Maximum d'opportunité sur les creux
- Plus de risque

### Pyramide Inversée
```python
[0.5, 0.3, 0.2]
```
- Plus conservateur
- Entrées précoces
- Moins d'optimisation du prix moyen

## 🔧 Paramètres de la Stratégie

### Gestion Différenciée LONG/SHORT avec MA200

**Observation**: Win rate LONG = 82%, SHORT = 71%

La stratégie permet de différencier les types de positions (LONG/SHORT) en fonction de la position du prix par rapport à la MA200, pour exploiter le biais haussier long terme de la crypto.

#### Paramètres

```python
strat = Strategy(
    df_list=df_list,
    oldest_pair=oldest_pair,
    type=["long", "short"],
    typeActivatedAboveMA200=["long"],          # Types autorisés quand prix > MA200
    typeActivatedBelowMA200=["long", "short"], # Types autorisés quand prix < MA200
    params=params
)
```

#### Exemples de Configurations

**1. LONG uniquement (recommandé pour marchés haussiers)**
```python
typeActivatedAboveMA200=["long"]
typeActivatedBelowMA200=["long"]
```
- ✅ Exploite le biais haussier long terme
- ✅ Win rate élevé (82%)
- ⚠️ Moins de trades

**2. LONG above, LONG+SHORT below (équilibré)**
```python
typeActivatedAboveMA200=["long"]
typeActivatedBelowMA200=["long", "short"]
```
- ✅ LONG dans les tendances haussières
- ✅ Opportunités SHORT dans les corrections
- ⚡ Équilibre risk/reward

**3. Both directions partout (par défaut)**
```python
# Ne pas définir ces paramètres, ou:
typeActivatedAboveMA200=["long", "short"]
typeActivatedBelowMA200=["long", "short"]
```
- ✅ Maximum d'opportunités
- ⚠️ Win rate SHORT plus faible (71%)

#### Avantages
- Réduit l'exposition SHORT en bull market
- Améliore le win rate global
- S'adapte automatiquement au contexte de marché
- Exploite le biais haussier long terme des cryptos

### Position Weights
```python
"position_weights": [w1, w2, w3]
```
- `w1`: Poids pour le 1er niveau d'enveloppe
- `w2`: Poids pour le 2ème niveau
- `w3`: Poids pour le 3ème niveau
- **Contrainte:** w1 + w2 + w3 = 1.0

### Modes d'Enveloppes

#### 1. Mode FIXED (par défaut)
Enveloppes en pourcentage fixe par rapport à la MA.

```python
{
    "envelope_mode": "fixed",
    "envelopes": [0.07, 0.1, 0.15]  # 7%, 10%, 15%
}
```
- **Avantage**: Simple, prévisible
- **Inconvénient**: Ne s'adapte pas à la volatilité du marché

#### 2. Mode DYNAMIC ATR
Enveloppes basées sur l'ATR (Average True Range) pour s'adapter à la volatilité.

```python
{
    "envelope_mode": "dynamic_atr",
    "atr_window": 14,                    # Période de l'ATR
    "atr_multipliers": [1.5, 2.5, 3.5]   # Multiplicateurs ATR
}
```
- **Calcul**: `ma_base ± (ATR × multiplier)`
- **Avantage**: S'adapte automatiquement à la volatilité
- **Inconvénient**: Plus complexe, peut être trop volatile

**Exemples de configurations ATR:**
- Conservative: `atr_multipliers: [1.0, 1.5, 2.0]`
- Default: `atr_multipliers: [1.5, 2.5, 3.5]`
- Aggressive: `atr_multipliers: [2.0, 3.0, 4.0]`

#### 3. Mode DYNAMIC BOLLINGER
Enveloppes basées sur les Bollinger Bands pour suivre la volatilité statistique.

```python
{
    "envelope_mode": "dynamic_bollinger",
    "bollinger_window": 20,                  # Période des Bollinger Bands
    "bollinger_std": 2,                      # Écart-type (généralement 2)
    "bollinger_multipliers": [0.5, 1.0, 1.5] # Multiplicateurs de largeur BB
}
```
- **Calcul**: `ma_base ± (BB_width × multiplier)`
- **Avantage**: Suit la volatilité statistique du prix
- **Inconvénient**: Peut donner des signaux retardés

**Exemples de configurations Bollinger:**
- Conservative: `bollinger_multipliers: [0.3, 0.6, 1.0]`
- Default: `bollinger_multipliers: [0.5, 1.0, 1.5]`
- Aggressive: `bollinger_multipliers: [0.7, 1.2, 1.8]`

### Autres Paramètres
```python
{
    "src": "close",              # Source de prix
    "ma_base_window": 7,         # Période de la MA
    "size": 1/n_pairs,           # Allocation par paire
}
```

## 📈 Métriques d'Optimisation

- **Performance**: Rendement total (%)
- **Sharpe Ratio**: Rendement ajusté au risque
- **Win Rate**: Pourcentage de trades gagnants
- **Max Drawdown**: Perte maximale depuis le ATH
- **Composite Score**: Performance × Sharpe / |MaxDD|

## 💡 Best Practices

1. **Toujours optimiser** avant de trader en réel
2. **Tester sur plusieurs périodes** pour valider la robustesse
3. **Privilégier le Sharpe** plutôt que la performance brute
4. **Limiter le drawdown** (< 40-50%)
5. **Diversifier** les paires pour réduire le risque
6. **Comparer les modes d'enveloppes** avec optimize_envelopes.ipynb
7. **Utiliser le mode dynamique** pour s'adapter à la volatilité changeante du marché

## ⚠️ Notes Importantes

### Poids de Position
- Les poids doivent sommer à 1.0
- Le nombre de poids doit correspondre au nombre d'enveloppes (ou de multiplicateurs pour les modes dynamiques)

### Levier et Liquidation
**ATTENTION: Le système détecte et simule les liquidations!**

Le levier a un impact direct sur le risque de liquidation:
- **Levier 2x**: Liquidation à ~50% de perte
- **Levier 3x**: Liquidation à ~33% de perte
- **Levier 4x**: Liquidation à ~25% de perte
- **Levier 5x**: Liquidation à ~20% de perte

**Si votre SL est au-delà du seuil de liquidation**, vous serez liquidé AVANT que le SL ne se déclenche, entraînant une **perte de 100% du capital engagé** sur cette position.

**Exemple problématique:**
```python
leverage = 4  # Liquidation à ~25%
sl = 0.5      # SL à 50%
# ❌ Vous serez liquidé à -25% avec perte totale
# Le SL à -50% ne servira jamais
```

**Configuration recommandée:**
```python
leverage = 2   # Liquidation à ~50%
sl = 0.4       # SL à 40% (sécuritaire)
# ✅ Le SL se déclenchera avant la liquidation
```

### Métriques de Liquidation
Le backtest affiche automatiquement:
- Nombre total de liquidations
- % de liquidations par rapport aux trades
- Capital perdu aux liquidations
- Répartition LONG/SHORT des liquidations

### Autres Notes
- Le backtesting ne garantit pas les performances futures
- Adaptez le levier et le SL selon votre profil de risque
- Privilégiez des leviers faibles (2-3x) pour réduire le risque de liquidation
