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
        params={},
    ):
        self.df_list = df_list
        self.oldest_pair = oldest_pair
        self.use_long = True if "long" in type else False
        self.use_short = True if "short" in type else False
        self.params = params

        # Validate position weights for each pair
        for pair in params:
            if "position_weights" in params[pair]:
                weights = params[pair]["position_weights"]
                if len(weights) != len(params[pair]["envelopes"]):
                    raise ValueError(
                        f"position_weights length ({len(weights)}) must match "
                        f"envelopes length ({len(params[pair]['envelopes'])}) for {pair}"
                    )
                if abs(sum(weights) - 1.0) > 0.001:
                    raise ValueError(
                        f"position_weights must sum to 1.0 (currently {sum(weights)}) for {pair}"
                    )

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
            high_envelopes = [round(1 / (1 - e) - 1, 3) for e in params["envelopes"]]
            for i in range(1, len(params["envelopes"]) + 1):
                df[f"ma_high_{i}"] = df["ma_base"] * (1 + high_envelopes[i - 1])
                df[f"ma_low_{i}"] = df["ma_base"] * (1 - params["envelopes"][i - 1])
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
            for i in range(1, len(params["envelopes"]) + 1):
                df[f"open_long_{i}"] = np.where(
                    (df["low"] <= df[f"ma_low_{i}"])
                    & (df["n1_low"] > df[f"n1_ma_low_{i}"]),
                    True,
                    False,
                )
                df[f"open_short_{i}"] = np.where(
                    (df['high'] >= df[f'ma_high_{i}'])
                    & (df['n1_high'] < df[f'n1_ma_high_{i}']),
                    True,
                    False,
                )

            df["open_long_any"] = df[[f"open_long_{i}" for i in range(1, len(params["envelopes"]) + 1)]].any(axis=1)
            df["open_short_any"] = df[[f"open_short_{i}" for i in range(1, len(params["envelopes"]) + 1)]].any(axis=1)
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

    def run_backtest(self, initial_wallet=1000, leverage=1, sl=0.3):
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

        # Calculate liquidation threshold (95% of theoretical to add safety margin)
        liquidation_distance = 0.95 / leverage

        # Warning if SL is beyond liquidation threshold
        if sl > liquidation_distance:
            print("⚠️  WARNING: Stop Loss ({:.1%}) is beyond liquidation threshold ({:.1%})".format(sl, liquidation_distance))
            print("   Positions will be LIQUIDATED (100% loss) before SL triggers!")
            print("   Consider reducing leverage or decreasing SL.\n")

        for index, ini_row in df_ini.iterrows():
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

                days.append(
                    {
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
                )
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
                    num_envelopes = len(params[pair]["envelopes"])
                    position_weights = [1.0 / num_envelopes] * num_envelopes

                for i in range(1, len(params[pair]["envelopes"]) + 1):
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
                        # Use weighted position sizing
                        pos_size = (params[pair]["size"] * wallet * leverage) * position_weights[i - 1]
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
                            stop_loss_price = open_price * (1 - sl)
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
                    num_envelopes = len(params[pair]["envelopes"])
                    position_weights = [1.0 / num_envelopes] * num_envelopes

                for i in range(1, len(params[pair]["envelopes"]) + 1):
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
                        # Use weighted position sizing
                        pos_size = (params[pair]["size"] * wallet * leverage) * position_weights[i - 1]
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
                            stop_loss_price = open_price * (1 + sl)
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

        return get_metrics(df_trades, df_days) | {
            "wallet": wallet,
            "trades": df_trades,
            "days": df_days,
        }
