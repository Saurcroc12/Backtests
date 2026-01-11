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

### Position Weights
```python
"position_weights": [w1, w2, w3]
```
- `w1`: Poids pour le 1er niveau d'enveloppe
- `w2`: Poids pour le 2ème niveau
- `w3`: Poids pour le 3ème niveau
- **Contrainte:** w1 + w2 + w3 = 1.0

### Envelopes
```python
"envelopes": [0.07, 0.1, 0.15]
```
- Distances par rapport à la MA (7%, 10%, 15%)
- Niveaux d'entrée en position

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

## ⚠️ Notes Importantes

### Poids de Position
- Les poids doivent sommer à 1.0
- Le nombre de poids doit correspondre au nombre d'enveloppes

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
