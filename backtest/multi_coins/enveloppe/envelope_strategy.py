import pandas as pd
import numpy as np
import ta
from utilities.custom_indicators import get_n_columns
from utilities.bt_analysis import get_metrics


class Strategy:
    def __init__(
        self,
        df_list,
        oldest_pair,
        type=["long"],
        typeActivatedAboveMA200=None,
        typeActivatedBelowMA200=None,
        use_partial_exit=False,
        partial_exit_percentages=None,
        params={},
    ):
        self.df_list = df_list
        self.oldest_pair = oldest_pair
        self.use_long = True if "long" in type else False
        self.use_short = True if "short" in type else False
        # MA200-based type filtering
        self.typeActivatedAboveMA200 = typeActivatedAboveMA200 if typeActivatedAboveMA200 is not None else type
        self.typeActivatedBelowMA200 = typeActivatedBelowMA200 if typeActivatedBelowMA200 is not None else type
        # Partial exit configuration
        self.use_partial_exit = use_partial_exit
        self.partial_exit_percentages = partial_exit_percentages
        self.params = params

        # Validate envelope configuration and position weights
        for pair in params:
            mode = params[pair].get("envelope_mode", "fixed")

            if mode == "fixed":
                if "envelopes" not in params[pair]:
                    raise ValueError(f"envelope_mode='fixed' requires 'envelopes' for {pair}")
                num_levels = len(params[pair]["envelopes"])

            elif mode == "dynamic_atr":
                if "atr_multipliers" not in params[pair]:
                    raise ValueError(f"envelope_mode='dynamic_atr' requires 'atr_multipliers' for {pair}")
                if "atr_window" not in params[pair]:
                    raise ValueError(f"envelope_mode='dynamic_atr' requires 'atr_window' for {pair}")
                num_levels = len(params[pair]["atr_multipliers"])

            elif mode == "dynamic_bollinger":
                if "bollinger_multipliers" not in params[pair]:
                    raise ValueError(f"envelope_mode='dynamic_bollinger' requires 'bollinger_multipliers' for {pair}")
                if "bollinger_window" not in params[pair]:
                    raise ValueError(f"envelope_mode='dynamic_bollinger' requires 'bollinger_window' for {pair}")
                num_levels = len(params[pair]["bollinger_multipliers"])
            else:
                raise ValueError(f"Invalid envelope_mode '{mode}' for {pair}")

            # Validate position_weights match envelope count
            if "position_weights" in params[pair]:
                weights = params[pair]["position_weights"]
                if len(weights) != num_levels:
                    raise ValueError(
                        f"position_weights length ({len(weights)}) must match "
                        f"number of envelope levels ({num_levels}) for {pair}"
                    )
                if abs(sum(weights) - 1.0) > 0.001:
                    raise ValueError(
                        f"position_weights must sum to 1.0 (currently {sum(weights)}) for {pair}"
                    )

    def _get_num_levels(self, params):
        """Helper function to get number of envelope levels based on mode"""
        mode = params.get("envelope_mode", "fixed")
        if mode == "fixed":
            return len(params["envelopes"])
        elif mode == "dynamic_atr":
            return len(params["atr_multipliers"])
        elif mode == "dynamic_bollinger":
            return len(params["bollinger_multipliers"])
        return 3  # Default fallback

    def populate_indicators(self):
        for pair in self.df_list:
            params = self.params[pair]
            df = self.df_list[pair]
            df.drop(
                columns=df.columns.difference(
                    ["open", "high", "low", "close", "volume"]
                ),
                inplace=True,
            )

            # -- Populate indicators --
            if params["src"] == "close":
                src = df["close"]
            elif params["src"] == "ohlc4":
                src = (df["close"] + df["high"] + df["low"] + df["open"]) / 4

            df["ma_base"] = ta.trend.sma_indicator(
                close=src, window=params["ma_base_window"]
            ).shift(1)

            # -- MA200 for LONG/SHORT filtering --
            df["ma_200"] = ta.trend.sma_indicator(
                close=df["close"], window=50
            ).shift(1)

            # -- ENVELOPE MODE SELECTION --
            mode = params.get("envelope_mode", "fixed")

            if mode == "fixed":
                # Mode FIXED: Enveloppes en pourcentage fixe
                high_envelopes = [round(1 / (1 - e) - 1, 3) for e in params["envelopes"]]
                num_levels = len(params["envelopes"])

                for i in range(1, num_levels + 1):
                    df[f"ma_high_{i}"] = df["ma_base"] * (1 + high_envelopes[i - 1])
                    df[f"ma_low_{i}"] = df["ma_base"] * (1 - params["envelopes"][i - 1])

            elif mode == "dynamic_atr":
                # Mode DYNAMIC ATR: Enveloppes basées sur l'ATR
                atr = ta.volatility.average_true_range(
                    high=df["high"],
                    low=df["low"],
                    close=df["close"],
                    window=params["atr_window"]
                ).shift(1)

                num_levels = len(params["atr_multipliers"])

                for i in range(1, num_levels + 1):
                    multiplier = params["atr_multipliers"][i - 1]
                    df[f"ma_high_{i}"] = df["ma_base"] + (atr * multiplier)
                    df[f"ma_low_{i}"] = df["ma_base"] - (atr * multiplier)

            elif mode == "dynamic_bollinger":
                # Mode DYNAMIC BOLLINGER: Enveloppes basées sur Bollinger Bands
                bb_indicator = ta.volatility.BollingerBands(
                    close=src,
                    window=params["bollinger_window"],
                    window_dev=params["bollinger_std"]
                )

                bb_high = bb_indicator.bollinger_hband().shift(1)
                bb_low = bb_indicator.bollinger_lband().shift(1)

                # Calculer les distances depuis ma_base
                distance_high = bb_high - df["ma_base"]
                distance_low = df["ma_base"] - bb_low

                num_levels = len(params["bollinger_multipliers"])

                for i in range(1, num_levels + 1):
                    multiplier = params["bollinger_multipliers"][i - 1]
                    df[f"ma_high_{i}"] = df["ma_base"] + (distance_high * multiplier)
                    df[f"ma_low_{i}"] = df["ma_base"] - (distance_low * multiplier)

            # Shift des enveloppes (pour toutes les méthodes)
            for i in range(1, num_levels + 1):
                df = get_n_columns(df, [f"ma_high_{i}", f"ma_low_{i}"], 1)

            df = get_n_columns(df, ["low", "high"], 1)

            self.df_list[pair] = df

        return self.df_list[self.oldest_pair]

    def populate_buy_sell(self):
        full_list = []

        for pair, df in self.df_list.items():
            params = self.params[pair]
            df["pair"] = pair
            df["open_long_any"] = False
            df["open_short_any"] = False

            # Determine number of envelope levels based on mode
            mode = params.get("envelope_mode", "fixed")
            if mode == "fixed":
                num_levels = len(params["envelopes"])
            elif mode == "dynamic_atr":
                num_levels = len(params["atr_multipliers"])
            elif mode == "dynamic_bollinger":
                num_levels = len(params["bollinger_multipliers"])

            # Determine if LONG/SHORT are allowed based on MA200 position
            df["allow_long"] = np.where(
                df["close"] > df["ma_200"],
                "long" in self.typeActivatedAboveMA200,
                "long" in self.typeActivatedBelowMA200
            )
            df["allow_short"] = np.where(
                df["close"] > df["ma_200"],
                "short" in self.typeActivatedAboveMA200,
                "short" in self.typeActivatedBelowMA200
            )

            for i in range(1, num_levels + 1):
                df[f"open_long_{i}"] = np.where(
                    (df["low"] <= df[f"ma_low_{i}"])
                    & (df["n1_low"] > df[f"n1_ma_low_{i}"])
                    & df["allow_long"],
                    True,
                    False,
                )
                df[f"open_short_{i}"] = np.where(
                    (df['high'] >= df[f'ma_high_{i}'])
                    & (df['n1_high'] < df[f'n1_ma_high_{i}'])
                    & df["allow_short"],
                    True,
                    False,
                )

            df["open_long_any"] = df[[f"open_long_{i}" for i in range(1, num_levels + 1)]].any(axis=1)
            df["open_short_any"] = df[[f"open_short_{i}" for i in range(1, num_levels + 1)]].any(axis=1)

            # -- Partial exits or full exit at MA --
            if self.use_partial_exit:
                # Create partial exit signals for each envelope level
                for i in range(1, num_levels + 1):
                    df[f"partial_close_long_{i}"] = np.where(
                        (df['high'] >= df[f'ma_high_{i}'])
                        & (df['n1_high'] < df[f'n1_ma_high_{i}']),
                        True,
                        False,
                    )
                    df[f"partial_close_short_{i}"] = np.where(
                        (df['low'] <= df[f'ma_low_{i}'])
                        & (df['n1_low'] > df[f'n1_ma_low_{i}']),
                        True,
                        False,
                    )

            # Full exit at MA base (always available)
            df[f"close_long"] = np.where(
                (df['high'] >= df['ma_base']),
                True,
                False,
            )
            df[f"close_short"] = np.where(
                (df['low'] <= df['ma_base']),
                True,
                False,
            )
            self.df_list[pair] = df
            full_list.append(df)

        df_full = pd.concat(full_list)
        df_full = df_full.sort_index()
        self.open_long_obj = df_full[df_full['open_long_any']].groupby('date')['pair'].apply(list).to_dict() if self.use_long else {}
        self.close_long_obj = df_full[df_full['close_long']].groupby('date')['pair'].apply(list).to_dict() if self.use_long else {}
        self.open_short_obj = df_full[df_full['open_short_any']].groupby('date')['pair'].apply(list).to_dict() if self.use_short else {}
        self.close_short_obj = df_full[df_full['close_short']].groupby('date')['pair'].apply(list).to_dict() if self.use_short else {}

        return self.df_list[self.oldest_pair]

    def run_backtest(self, initial_wallet=1000, leverage=1, sl=0.3,
                     enable_leverage_boost=False, boost_levels=None):
        """
        Run backtest with leverage and liquidation management.

        Parameters:
        -----------
        initial_wallet : float
            Starting capital
        leverage : int/float
            Leverage multiplier (WARNING: Higher leverage = Higher liquidation risk)
            - Leverage 2x: Liquidation at ~50% loss
            - Leverage 3x: Liquidation at ~33% loss
            - Leverage 4x: Liquidation at ~25% loss
            - Leverage 5x: Liquidation at ~20% loss
        sl : float
            Stop loss as decimal (0.3 = 30% loss)
            WARNING: If SL > liquidation threshold, you will be liquidated before SL triggers!
        enable_leverage_boost : bool
            Enable leverage boost after drawdown (default: False)
        boost_levels : list of dict
            Multi-level boost configuration. Each level is a dict with:
            - trigger_dd: Drawdown threshold (e.g., -0.10 for -10%)
            - leverage: Leverage to apply during this boost level
            - duration_days: Duration of boost in days
            - delay_days: Days to wait before activating this level
            - sl: (optional) Stop loss specific to this boost level. If not specified, uses base sl

            Example:
            [
                {"trigger_dd": -0.10, "leverage": 3, "duration_days": 60, "delay_days": 7, "sl": 0.35},
                {"trigger_dd": -0.20, "leverage": 4, "duration_days": 90, "delay_days": 5, "sl": 0.30},
                {"trigger_dd": -0.35, "leverage": 5, "duration_days": 120, "delay_days": 3, "sl": 0.25}
            ]

            If None and enable_leverage_boost=True, uses default single level:
            [{"trigger_dd": -0.15, "leverage": leverage*2, "duration_days": 90, "delay_days": 7}]
        """
        params = self.params
        df_ini = self.df_list[self.oldest_pair][:]
        wallet = initial_wallet
        long_exposition = 0
        short_exposition = 0
        maker_fee = 0.00015
        taker_fee = 0.00045
        trades = []
        days = []
        current_day = 0
        previous_day = 0
        positions = {}

        # Leverage boost configuration
        if enable_leverage_boost:
            if boost_levels is None:
                # Default single-level configuration for backward compatibility
                boost_levels = [{
                    "trigger_dd": -0.15,
                    "leverage": leverage * 2,
                    "duration_days": 90,
                    "delay_days": 7
                }]

            # Validate and sort boost levels by trigger_dd (ascending: -0.10, -0.20, -0.35)
            boost_levels = sorted(boost_levels, key=lambda x: x["trigger_dd"], reverse=True)

            for i, level in enumerate(boost_levels):
                if level["leverage"] <= leverage:
                    raise ValueError(f"Level {i+1}: leverage ({level['leverage']}) must be > base leverage ({leverage})")
                if level["trigger_dd"] >= 0:
                    raise ValueError(f"Level {i+1}: trigger_dd ({level['trigger_dd']}) must be negative")
                if "delay_days" not in level:
                    level["delay_days"] = 7  # Default delay
                if "duration_days" not in level:
                    level["duration_days"] = 90  # Default duration
                if "sl" not in level:
                    level["sl"] = sl  # Use base SL if not specified

        # Leverage boost state machine
        wallet_ath = initial_wallet
        boost_state = "IDLE"  # "IDLE" | "PENDING_LEVEL_X" | "ACTIVE_LEVEL_X"
        boost_pending_date = None
        boost_active_date = None
        current_boost_level = None  # Index of current boost level (0, 1, 2, ...)
        current_leverage = leverage
        current_sl = sl  # Track current stop loss

        # Statistics per level
        boost_level_stats = {}
        if enable_leverage_boost:
            for i in range(len(boost_levels)):
                boost_level_stats[i] = {
                    "activations": 0,
                    "extensions": 0,
                    "total_days": 0,
                }

        # Calculate liquidation threshold (95% of theoretical to add safety margin)
        liquidation_distance = 0.95 / leverage

        # Warning if SL is beyond liquidation threshold
        if sl > liquidation_distance:
            print("⚠️  WARNING: Stop Loss ({:.1%}) is beyond liquidation threshold ({:.1%})".format(sl, liquidation_distance))
            print("   Positions will be LIQUIDATED (100% loss) before SL triggers!")
            print("   Consider reducing leverage or decreasing SL.\n")

        if enable_leverage_boost:
            print(f"🚀 Leverage Boost ENABLED ({len(boost_levels)} level(s)):")
            for i, level in enumerate(boost_levels, 1):
                print(f"   Level {i}: DD {level['trigger_dd']:.1%} → {level['leverage']}x for {level['duration_days']}d (delay: {level['delay_days']}d, SL: {level['sl']:.1%})")
            print()

        for index, ini_row in df_ini.iterrows():
            # -- Multi-Level Leverage Boost State Machine --
            if enable_leverage_boost:
                # Update wallet ATH
                if wallet > wallet_ath:
                    wallet_ath = wallet

                # Calculate current drawdown
                current_drawdown = (wallet - wallet_ath) / wallet_ath if wallet_ath > 0 else 0

                # Determine which level should be triggered based on current DD
                # Find the DEEPEST matching level (most severe DD)
                triggered_level = None
                for i, level in enumerate(boost_levels):
                    if current_drawdown <= level["trigger_dd"]:
                        triggered_level = i  # Keep updating to get the deepest level

                # State machine logic
                if boost_state == "IDLE":
                    # Check if any level is triggered
                    if triggered_level is not None:
                        current_boost_level = triggered_level
                        boost_state = "PENDING"
                        boost_pending_date = index
                        level = boost_levels[triggered_level]
                        print(f"⏳ Leverage Boost Level {triggered_level+1} PENDING at {index} | DD: {current_drawdown:.2%} | Will activate in {level['delay_days']}d")

                elif boost_state == "PENDING":
                    # Check if a higher level is triggered (upgrade pending level)
                    if triggered_level is not None and triggered_level > current_boost_level:
                        old_level = current_boost_level
                        current_boost_level = triggered_level
                        boost_pending_date = index  # Reset countdown
                        level = boost_levels[triggered_level]
                        print(f"⏫ Leverage Boost upgraded: Level {old_level+1} → Level {triggered_level+1} PENDING at {index} | DD: {current_drawdown:.2%} | New {level['delay_days']}d countdown")

                    # Check if delay has elapsed
                    level = boost_levels[current_boost_level]
                    if (index - boost_pending_date).days >= level["delay_days"]:
                        boost_state = "ACTIVE"
                        boost_active_date = index
                        current_leverage = level["leverage"]
                        current_sl = level["sl"]  # Apply level's stop loss to NEW positions only
                        liquidation_distance = 0.95 / current_leverage
                        boost_level_stats[current_boost_level]["activations"] += 1

                        # NOTE: We DON'T update SL for existing positions to avoid immediate liquidations
                        # Only new positions opened after this point will use the new SL

                        print(f"🚀 Leverage Boost Level {current_boost_level+1} ACTIVATED at {index} | Leverage: {leverage}x → {level['leverage']}x | SL: {sl:.1%} → {level['sl']:.1%} (applies to new positions only)")

                elif boost_state == "ACTIVE":
                    level = boost_levels[current_boost_level]

                    # Check if a higher level is triggered (upgrade to pending that level)
                    if triggered_level is not None and triggered_level > current_boost_level:
                        old_level = current_boost_level
                        current_boost_level = triggered_level
                        boost_state = "PENDING"
                        boost_pending_date = index
                        current_leverage = leverage  # Return to normal during pending!
                        current_sl = sl  # Return to base SL for NEW positions during pending!
                        liquidation_distance = 0.95 / current_leverage

                        # NOTE: We DON'T update SL for existing positions to avoid immediate liquidations
                        # Only new positions opened after this point will use the base SL

                        new_level = boost_levels[triggered_level]
                        print(f"⏫ Leverage Boost upgraded: Level {old_level+1} → Level {triggered_level+1} PENDING at {index} | DD: {current_drawdown:.2%}")
                        print(f"   ⚠️  Leverage returned to {leverage}x during {new_level['delay_days']}d countdown (new positions will use base SL {sl:.1%})")

                    # Check if same level DD extends the boost (same behavior as before)
                    elif triggered_level == current_boost_level:
                        days_elapsed = (index - boost_active_date).days
                        if days_elapsed > 0:
                            boost_active_date = index
                            boost_level_stats[current_boost_level]["extensions"] += 1
                            print(f"🔄 Leverage Boost Level {current_boost_level+1} EXTENDED at {index} | DD: {current_drawdown:.2%} | New {level['duration_days']}d duration")

                    # Check if boost duration has elapsed
                    if (index - boost_active_date).days >= level["duration_days"]:
                        deactivated_level = current_boost_level + 1
                        boost_state = "IDLE"
                        current_boost_level = None
                        current_leverage = leverage
                        current_sl = sl  # Return to base SL for NEW positions
                        liquidation_distance = 0.95 / current_leverage

                        # NOTE: We DON'T update SL for existing positions to avoid immediate liquidations
                        # Only new positions opened after this point will use the base SL

                        print(f"📉 Leverage Boost Level {deactivated_level} DEACTIVATED at {index} | Leverage: {level['leverage']}x → {leverage}x (new positions will use base SL {sl:.1%})")

            # -- Add daily report --
            current_day = index.day
            if previous_day != current_day:
                temp_wallet = wallet
                for pair in positions:
                    row = self.df_list[pair].loc[index]
                    position = positions[pair]
                    if position["side"] == "LONG":
                        close_price = row["open"]
                        trade_result = (close_price - position["price"]) / position[
                            "price"
                        ]
                        close_size = position["size"] + position["size"] * trade_result
                        fee = close_size * taker_fee
                        temp_wallet += close_size - position["size"] - fee
                    elif position["side"] == "SHORT":
                        close_price = row["open"]
                        trade_result = (position["price"] - close_price) / position[
                            "price"
                        ]
                        close_size = position["size"] + position["size"] * trade_result
                        fee = close_size * taker_fee
                        temp_wallet += close_size - position["size"] - fee

                day_data = {
                    "day": str(index.year)
                    + "-"
                    + str(index.month)
                    + "-"
                    + str(index.day),
                    "wallet": temp_wallet,
                    "price": ini_row["open"],
                    "long_exposition": 0,
                    "short_exposition": 0,
                    "risk": 0,
                }

                # Add leverage boost metrics if enabled
                if enable_leverage_boost:
                    day_data["leverage_applied"] = current_leverage
                    day_data["boost_active"] = 1 if boost_state == "ACTIVE" else 0
                    day_data["boost_pending"] = 1 if boost_state == "PENDING" else 0
                    day_data["boost_level"] = current_boost_level if current_boost_level is not None else -1
                    day_data["current_drawdown"] = (temp_wallet - wallet_ath) / wallet_ath if wallet_ath > 0 else 0

                    # Count days for each level statistics
                    if boost_state == "ACTIVE" and current_boost_level is not None:
                        boost_level_stats[current_boost_level]["total_days"] += 1

                days.append(day_data)
            previous_day = current_day

            close_long_row = self.close_long_obj[index] if index in self.close_long_obj else []
            close_short_row = self.close_short_obj[index] if index in self.close_short_obj else []
            closed_pair = []
            if len(positions) > 0:
                # -- Close SL or LIQUIDATION (check which happens first) --
                for pair in positions.copy():
                    row = self.df_list[pair].loc[index]
                    position = positions[pair]

                    # Calculate both thresholds
                    sl_price = position["stop_loss_price"]

                    if position["side"] == "LONG":
                        liquidation_price = position["price"] * (1 - liquidation_distance)

                        # For LONG: which price is HIGHER? (will be hit first on the way down)
                        if sl_price > liquidation_price:
                            # SL will be hit FIRST
                            if row["low"] <= sl_price:
                                close_price = min(sl_price, row["open"])
                                close_reason = "SL"
                                # Calculate partial loss based on SL
                                trade_result = (close_price - position["price"]) / position["price"]
                                close_size = position["size"] + position["size"] * trade_result
                                fee = close_size * maker_fee
                                wallet += close_size - position["size"] - fee

                                trades.append(
                                    {
                                        "pair": pair,
                                        "open_date": position["date"],
                                        "close_date": index,
                                        "position": position["side"],
                                        "open_reason": position["reason"],
                                        "close_reason": close_reason,
                                        "open_price": position["price"],
                                        "close_price": close_price,
                                        "open_fee": position["fee"],
                                        "close_fee": fee,
                                        "open_trade_size": position["size"],
                                        "close_trade_size": close_size,
                                        "wallet": wallet,
                                    }
                                )
                                del positions[pair]
                                closed_pair.append(pair)
                        else:
                            # LIQUIDATION will be hit FIRST
                            if row["low"] <= liquidation_price:
                                close_price = min(liquidation_price, row["open"])
                                close_reason = "LIQUIDATION"
                                # Total loss
                                fee = 0
                                wallet -= position["size"]

                                trades.append(
                                    {
                                        "pair": pair,
                                        "open_date": position["date"],
                                        "close_date": index,
                                        "position": position["side"],
                                        "open_reason": position["reason"],
                                        "close_reason": close_reason,
                                        "open_price": position["price"],
                                        "close_price": close_price,
                                        "open_fee": position["fee"],
                                        "close_fee": fee,
                                        "open_trade_size": position["size"],
                                        "close_trade_size": 0,
                                        "wallet": wallet,
                                    }
                                )
                                del positions[pair]
                                closed_pair.append(pair)

                    elif position["side"] == "SHORT":
                        liquidation_price = position["price"] * (1 + liquidation_distance)

                        # For SHORT: which price is LOWER? (will be hit first on the way up)
                        if sl_price < liquidation_price:
                            # SL will be hit FIRST
                            if row["high"] >= sl_price:
                                close_price = max(sl_price, row["open"])
                                close_reason = "SL"
                                # Calculate partial loss based on SL
                                trade_result = (position["price"] - close_price) / position["price"]
                                close_size = position["size"] + position["size"] * trade_result
                                fee = close_size * taker_fee
                                wallet += close_size - position["size"] - fee

                                trades.append(
                                    {
                                        "pair": pair,
                                        "open_date": position["date"],
                                        "close_date": index,
                                        "position": position["side"],
                                        "open_reason": position["reason"],
                                        "close_reason": close_reason,
                                        "open_price": position["price"],
                                        "close_price": close_price,
                                        "open_fee": position["fee"],
                                        "close_fee": fee,
                                        "open_trade_size": position["size"],
                                        "close_trade_size": close_size,
                                        "wallet": wallet,
                                    }
                                )
                                del positions[pair]
                                closed_pair.append(pair)
                        else:
                            # LIQUIDATION will be hit FIRST
                            if row["high"] >= liquidation_price:
                                close_price = max(liquidation_price, row["open"])
                                close_reason = "LIQUIDATION"
                                # Total loss
                                fee = 0
                                wallet -= position["size"]

                                trades.append(
                                    {
                                        "pair": pair,
                                        "open_date": position["date"],
                                        "close_date": index,
                                        "position": position["side"],
                                        "open_reason": position["reason"],
                                        "close_reason": close_reason,
                                        "open_price": position["price"],
                                        "close_price": close_price,
                                        "open_fee": position["fee"],
                                        "close_fee": fee,
                                        "open_trade_size": position["size"],
                                        "close_trade_size": 0,
                                        "wallet": wallet,
                                    }
                                )
                                del positions[pair]
                                closed_pair.append(pair)
                # -- Close LONG --
                long_position_to_close = set(
                    {k: v for k, v in positions.items() if v["side"] == "LONG"}
                ).intersection(set(close_long_row))
                for pair in long_position_to_close:
                    if pair in closed_pair:
                        continue
                    row = self.df_list[pair].loc[index]
                    position = positions[pair]
                    close_price = row["ma_base"]
                    trade_result = (close_price - position["price"]) / position["price"]
                    close_size = position["size"] + position["size"] * trade_result
                    fee = close_size * maker_fee
                    wallet += close_size - position["size"] - fee
                    trades.append(
                        {
                            "pair": pair,
                            "open_date": position["date"],
                            "close_date": index,
                            "position": position["side"],
                            "open_reason": position["reason"],
                            "close_reason": "Market",
                            "open_price": position["price"],
                            "close_price": close_price,
                            "open_fee": position["fee"],
                            "close_fee": fee,
                            "open_trade_size": position["size"],
                            "close_trade_size": close_size,
                            "wallet": wallet,
                        }
                    )
                    del positions[pair]
                    closed_pair.append(pair)

                # -- Close SHORT market --
                short_position_to_close = set(
                    {k: v for k, v in positions.items() if v["side"] == "SHORT"}
                ).intersection(set(close_short_row))
                for pair in short_position_to_close:
                    if pair in closed_pair:
                        continue
                    row = self.df_list[pair].loc[index]
                    position = positions[pair]
                    close_price = row["ma_base"]
                    trade_result = (position["price"] - close_price) / position["price"]
                    close_size = position["size"] + position["size"] * trade_result
                    fee = close_size * taker_fee
                    wallet += close_size - position["size"] - fee
                    trades.append(
                        {
                            "pair": pair,
                            "open_date": position["date"],
                            "close_date": index,
                            "position": position["side"],
                            "open_reason": position["reason"],
                            "close_reason": "Market",
                            "open_price": position["price"],
                            "close_price": close_price,
                            "open_fee": position["fee"],
                            "close_fee": fee,
                            "open_trade_size": position["size"],
                            "close_trade_size": close_size,
                            "wallet": wallet,
                        }
                    )
                    del positions[pair]
                    closed_pair.append(pair)

            # -- Check for opening position --
            # -- Open LONG limit --
            open_long_row = self.open_long_obj[index] if index in self.open_long_obj else []
            for pair in open_long_row:
                position = None
                row = self.df_list[pair].loc[index]

                # Get position weights (default to equal distribution)
                position_weights = params[pair].get("position_weights", None)
                if position_weights is None:
                    # Equal distribution if not specified
                    num_envelopes = self._get_num_levels(params[pair])
                    position_weights = [1.0 / num_envelopes] * num_envelopes

                for i in range(1, self._get_num_levels(params[pair]) + 1):
                    if pair in positions:
                        position = positions[pair]
                    if (position and position["side"] == "SHORT") or (
                        pair in closed_pair
                    ):
                        break
                    if position and position["envelope"] >= i:
                        continue
                    if row[f"open_long_{i}"]:
                        open_price = min(row[f"ma_low_{i}"], row["open"])
                        # Use weighted position sizing with dynamic leverage
                        pos_size = (params[pair]["size"] * wallet * current_leverage) * position_weights[i - 1]
                        fee = pos_size * maker_fee
                        pos_size -= fee
                        wallet -= fee
                        if position:
                            position["price"] = (
                                position["size"] * position["price"]
                                + open_price * pos_size
                            ) / (position["size"] + pos_size)
                            position["size"] = position["size"] + pos_size
                            position["fee"] = position["fee"] + fee
                            position["envelope"] = i
                            position["reason"] = f"Limit Envelop {i}"
                        else:
                            stop_loss_price = open_price * (1 - current_sl)
                            positions[pair] = {
                                "size": pos_size,
                                "date": index,
                                "price": open_price,
                                "fee": fee,
                                "reason": f"Limit Envelop {i}",
                                "side": "LONG",
                                "envelope": i,
                                "stop_loss_price": stop_loss_price,
                            }
            # -- Open SHORT limit --
            open_short_row = self.open_short_obj[index] if index in self.open_short_obj else []
            for pair in open_short_row:
                position = None
                row = self.df_list[pair].loc[index]

                # Get position weights (default to equal distribution)
                position_weights = params[pair].get("position_weights", None)
                if position_weights is None:
                    # Equal distribution if not specified
                    num_envelopes = self._get_num_levels(params[pair])
                    position_weights = [1.0 / num_envelopes] * num_envelopes

                for i in range(1, self._get_num_levels(params[pair]) + 1):
                    if pair in positions:
                        position = positions[pair]
                    # if (position and position["side"] == "LONG") or row[f"open_short_{i}"] == False or (pair in closed_pair):
                    if (position and position["side"] == "LONG") or (
                        pair in closed_pair
                    ):
                        break
                    if position and position["envelope"] >= i:
                        continue
                    if row[f"open_short_{i}"]:
                        open_price = max(row[f"ma_high_{i}"], row["open"])
                        # Use weighted position sizing with dynamic leverage
                        pos_size = (params[pair]["size"] * wallet * current_leverage) * position_weights[i - 1]
                        fee = pos_size * maker_fee
                        pos_size -= fee
                        wallet -= fee

                        if position:
                            position["price"] = (
                                position["size"] * position["price"]
                                + open_price * pos_size
                            ) / (position["size"] + pos_size)
                            position["size"] = position["size"] + pos_size
                            position["fee"] = position["fee"] + fee
                            position["envelope"] = i
                            position["reason"] = f"Limit Envelop {i}"
                        else:
                            stop_loss_price = open_price * (1 + current_sl)
                            positions[pair] = {
                                "size": pos_size,
                                "date": index,
                                "price": open_price,
                                "fee": fee,
                                "reason": f"Limit Envelop {i}",
                                "side": "SHORT",
                                "envelope": i,
                                "stop_loss_price": stop_loss_price,
                            }

        df_days = pd.DataFrame(days)
        df_days["day"] = pd.to_datetime(df_days["day"])
        df_days = df_days.set_index(df_days["day"])

        df_trades = pd.DataFrame(trades)
        df_trades["open_date"] = pd.to_datetime(df_trades["open_date"])
        df_trades = df_trades.set_index(df_trades["open_date"])

        result = get_metrics(df_trades, df_days) | {
            "wallet": wallet,
            "trades": df_trades,
            "days": df_days,
        }

        # Add leverage boost statistics if enabled
        if enable_leverage_boost:
            total_boost_days = df_days["boost_active"].sum() if "boost_active" in df_days.columns else 0
            total_pending_days = df_days["boost_pending"].sum() if "boost_pending" in df_days.columns else 0

            # Calculate performance during boost vs normal periods
            if "boost_active" in df_days.columns and len(df_days) > 0:
                boost_days = df_days[df_days["boost_active"] == 1]
                normal_days = df_days[df_days["boost_active"] == 0]

                boost_performance = None
                normal_performance = None

                if len(boost_days) > 1:
                    boost_performance = ((boost_days["wallet"].iloc[-1] - boost_days["wallet"].iloc[0]) /
                                       boost_days["wallet"].iloc[0] * 100) if boost_days["wallet"].iloc[0] > 0 else 0

                if len(normal_days) > 1:
                    normal_performance = ((normal_days["wallet"].iloc[-1] - normal_days["wallet"].iloc[0]) /
                                        normal_days["wallet"].iloc[0] * 100) if normal_days["wallet"].iloc[0] > 0 else 0
            else:
                boost_performance = None
                normal_performance = None

            # Per-level statistics
            levels_stats = []
            for i, level in enumerate(boost_levels):
                stats = boost_level_stats[i]
                levels_stats.append({
                    "level": i + 1,
                    "trigger_dd": level["trigger_dd"],
                    "leverage": level["leverage"],
                    "duration_days": level["duration_days"],
                    "delay_days": level["delay_days"],
                    "sl": level["sl"],
                    "activations": stats["activations"],
                    "extensions": stats["extensions"],
                    "total_active_days": stats["total_days"],
                })

            result["leverage_boost_stats"] = {
                "total_boost_days": int(total_boost_days),
                "total_pending_days": int(total_pending_days),
                "boost_performance_pct": boost_performance,
                "normal_performance_pct": normal_performance,
                "levels": levels_stats,
            }

        return result
