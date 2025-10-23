from collections import defaultdict

import pandas as pd

from reader import clock_time, get_order, line_reader

file_type = "Orders"
file_ext = "DAT.gz"
stock = "INFY"
date = "20082019"
padded_stock = stock.rjust(10, "b")
filename = f"CASH_{file_type}_{date}_{stock}.{file_ext}"

order_reader = line_reader(filename)


class PropAlgoAnalyzer:
    def __init__(self, past_orderbook_path, current_orderbook_path):
        """Initialize analyzer with order book data"""
        self.past_orderbook_df = pd.read_csv(past_orderbook_path)
        self.current_orderbook_df = pd.read_csv(current_orderbook_path)

        # Create minute lookup dictionary for faster access
        self.by_period = {}
        for _, row in self.current_orderbook_df.iterrows():
            key = row["period"]
            self.by_period[key] = row

        # Store incremental statistics
        self.period_stats = []
        self._create_feature_bins()

        # Conditional probability accumulators
        self.conditional_counts = defaultdict(lambda: {"prop_algo_sum": 0, "total": 0})

    def _create_feature_bins(self):
        """Create bins for discretizing continuous features"""
        self.feature_bins = {
            "imbalance": [-1, -0.5, -0.1, 0.1, 0.5, 1],
        }
        for feature in ["spread", "best_Bid", "best_Ask"]:
            _, bins = pd.qcut(
                self.past_orderbook_df[feature].dropna(),
                q=5,
                retbins=True,
                duplicates="drop",
            )
            self.feature_bins[feature] = bins

    def _get_period(self, order_time):
        """Convert jiffy to period key"""
        base_mins = 9 * 60 + 15
        order_mins = order_time.hour * 60 + order_time.minute
        return max(0, order_mins - base_mins)

    def _discretize_features(self, row):
        """Convert continuous features into discrete bins"""
        features = {}

        # Spread bins
        features["spread_bin"] = pd.cut(
            [row["spread"]],
            bins=self.feature_bins["spread"],
            labels=["very_tight", "tight", "medium", "wide", "very_wide"][
                : len(self.feature_bins["spread"]) - 1
            ],
        )[0]

        # Price level bins
        features["bid_level"] = pd.cut(
            [row["best_Bid"]],
            bins=self.feature_bins["best_Bid"],
            labels=["very_low", "low", "medium", "high", "very_high"][
                : len(self.feature_bins["best_Bid"]) - 1
            ],
        )[0]
        features["ask_level"] = pd.cut(
            [row["best_Ask"]],
            bins=self.feature_bins["best_Ask"],
            labels=["very_high", "high", "medium", "low", "very_low"][
                : len(self.feature_bins["best_Ask"]) - 1
            ],
        )[0]

        # Calculate order book imbalance (top of book)
        total_bid_qty = (
            row.get("CNA_Bid_1Q", 0)
            + row.get("PNA_Bid_1Q", 0)
            + row.get("RNA_Bid_1Q", 0)
        )
        total_ask_qty = (
            row.get("CNA_Ask_1Q", 0)
            + row.get("PNA_Ask_1Q", 0)
            + row.get("RNA_Ask_1Q", 0)
        )

        if total_bid_qty + total_ask_qty > 0:
            imbalance = (total_bid_qty - total_ask_qty) / (
                total_bid_qty + total_ask_qty
            )
        else:
            imbalance = 0

        features["imbalance_bin"] = pd.cut(
            [imbalance],
            bins=self.feature_bins["imbalance"],
            labels=["strong_sell", "sell", "balanced", "buy", "strong_buy"],
        )[0]

        # Depth features
        total_bid_5q = (
            row.get("CNA_Bid_5Q", 0)
            + row.get("PNA_Bid_5Q", 0)
            + row.get("RNA_Bid_5Q", 0)
        )
        total_ask_5q = (
            row.get("CNA_Ask_5Q", 0)
            + row.get("PNA_Ask_5Q", 0)
            + row.get("RNA_Ask_5Q", 0)
        )

        total_depth = total_bid_5q + total_ask_5q
        features["depth_level"] = (
            "low"
            if total_depth < 1000
            else ("medium" if total_depth < 5000 else "high")
        )

        return features

    def _update_conditional_stats(self, features, prop_algo_proportion):
        """Update conditional probability accumulators"""
        for feature_name, feature_value in features.items():
            key = (feature_name, str(feature_value))
            self.conditional_counts[key]["prop_algo_sum"] += prop_algo_proportion
            self.conditional_counts[key]["total"] += 1

    def record_period(self, prop_algo_count, order_count, period):
        prop_algo_proportion = prop_algo_count / order_count
        ob_row = self.by_period.get(period)
        features = self._discretize_features(ob_row)
        self._update_conditional_stats(features, prop_algo_proportion)
        period_stat = {
            "prop_algo_proportion": prop_algo_proportion,
            "prop_algo_count": prop_algo_count,
            "total_orders": order_count,
            "spread": ob_row["spread"],
            "best_bid": ob_row["best_Bid"],
            "best_ask": ob_row["best_Ask"],
            **{k: str(v) for k, v in features.items()},
        }
        self.period_stats.append(period_stat)

    def process_day(self, dat_gz_path, get_order):
        """
        Train initial probabilities using a full day of data

        Args:
            dat_gz_path: Path to DAT.gz file
            get_order: Function that takes order_reader and returns Order object
        """
        print(f"Training initial probabilities from {dat_gz_path}...")

        order_reader = line_reader(dat_gz_path)
        current_period = 0
        order = get_order(order_reader)
        prop_algo_count = int(order.is_prop_algo)
        order_count = 1

        while True:
            if order is None:
                self.record_period(prop_algo_count, order_count, current_period)
                break

            period = self._get_period(clock_time(order.order_time))
            if period != current_period:
                self.record_period(prop_algo_count, order_count, current_period)
                prop_algo_count = 0
                order_count = 0
                current_period = period

            prop_algo_count += int(order.is_prop_algo)
            order_count += 1
            order = get_order(order_reader)

        print(f"Total orders processed: {order_count:,}")
        print(f"Day Processed {len(self.period_stats)} minutes.")
        self.print_summary()

    def get_conditional_probabilities(self):
        """Get current conditional probabilities P(prop_algo | feature)"""
        probs = {}

        for (feature_name, feature_value), counts in self.conditional_counts.items():
            if counts["total"] > 0:
                avg_proportion = counts["prop_algo_sum"] / counts["total"]
                probs[(feature_name, feature_value)] = {
                    "mean_prop_algo_proportion": avg_proportion,
                    "sample_count": counts["total"],
                }

        return probs

    def print_summary(self):
        """Print summary of conditional probabilities"""
        probs = self.get_conditional_probabilities()

        print("\n" + "=" * 80)
        print("CONDITIONAL PROBABILITIES: P(Prop Algo Proportion | Feature)")
        print("=" * 80)

        # Group by feature name
        features_grouped = defaultdict(list)
        for (feature_name, feature_value), stats in probs.items():
            features_grouped[feature_name].append((feature_value, stats))

        for feature_name, values in sorted(features_grouped.items()):
            print(f"\n{feature_name.upper()}:")
            print("-" * 80)
            values_sorted = sorted(
                values, key=lambda x: x[1]["mean_prop_algo_proportion"], reverse=True
            )

            for feature_value, stats in values_sorted:
                print(
                    f"  {feature_value:20s} -> "
                    f"Avg Prop: {stats['mean_prop_algo_proportion']:.4f} "
                    f"(n={stats['sample_count']:,})"
                )

        print("\n" + "=" * 80)

        # Overall statistics
        df_stats = pd.DataFrame(self.period_stats)
        print(f"\nOVERALL STATISTICS:")
        print(f"  Total minutes analyzed: {len(self.period_stats):,}")
        print(
            f"  Average prop_algo proportion: {df_stats['prop_algo_proportion'].mean():.4f}"
        )
        print(f"  Std dev: {df_stats['prop_algo_proportion'].std():.4f}")
        print(f"  Min: {df_stats['prop_algo_proportion'].min():.4f}")
        print(f"  Max: {df_stats['prop_algo_proportion'].max():.4f}")

    def export_results(self, output_path="prop_algo_analysis.csv"):
        """Export minute-level results and probabilities"""
        # Minute-level data
        df_minutes = pd.DataFrame(self.period_stats)
        df_minutes.to_csv(output_path.replace(".csv", "_minutes.csv"), index=False)

        # Conditional probabilities
        probs = self.get_conditional_probabilities()
        prob_records = []
        for (feature_name, feature_value), stats in probs.items():
            prob_records.append(
                {
                    "feature": feature_name,
                    "value": feature_value,
                    "mean_prop_algo_proportion": stats["mean_prop_algo_proportion"],
                    "sample_count": stats["sample_count"],
                }
            )

        df_probs = pd.DataFrame(prob_records)
        df_probs.to_csv(output_path.replace(".csv", "_probabilities.csv"), index=False)

        print(f"\nResults exported to:")
        print(f"  - {output_path.replace('.csv', '_minutes.csv')}")
        print(f"  - {output_path.replace('.csv', '_probabilities.csv')}")


# Example usage
if __name__ == "__main__":
    # Initialize analyzer
    analyzer = PropAlgoAnalyzer(
        past_orderbook_path="LOB_19082019_INFY.csv",
        current_orderbook_path="LOB_20082019_INFY.csv",
    )

    # Phase 1: Train on Day 1
    analyzer.process_day(
        dat_gz_path="CASH_Orders_19082019_INFY.DAT.gz",
        get_order=get_order,
    )

    # Phase 2: Process Day 2 incrementally
    analyzer.process_day(
        dat_gz_path="CASH_Orders_20082019_INFY.DAT.gz",
        get_order=get_order,
    )

    # View final results
    analyzer.print_summary()
    analyzer.export_results()
