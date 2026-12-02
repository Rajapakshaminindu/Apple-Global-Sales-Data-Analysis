"""
Apple Global Sales - Exploratory Data Analysis (EDA) Module.

Provides reusable data loading, cleaning, statistical aggregation,
FX-distortion analysis, and visualization functions, plus a CLI runner.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

try:
    import seaborn as sns
except ImportError:  # pragma: no cover - fallback when seaborn is not installed
    sns = None


EXPECTED_OPTIONAL_COLUMNS = {
    "storage": "N/A",
    "previous_device_os": "Unknown",
}


def load_sales_data(filepath: str | Path) -> pd.DataFrame:
    """Load the Apple global sales CSV dataset and log basic dimensions."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Dataset '{path}' not found.")

    df = pd.read_csv(path)
    print(f"Dataset loaded successfully with {df.shape[0]} rows and {df.shape[1]} columns.")
    return df


def clean_sales_data(df: pd.DataFrame) -> pd.DataFrame:
    """Return a cleaned copy with parsed dates, derived metrics, and safe defaults."""
    cleaned = df.copy()

    if "sale_date" in cleaned.columns:
        cleaned["sale_date"] = pd.to_datetime(cleaned["sale_date"], errors="coerce")

    for col, fill_val in EXPECTED_OPTIONAL_COLUMNS.items():
        if col in cleaned.columns:
            cleaned[col] = cleaned[col].fillna(fill_val)

    if {"unit_price_usd", "discounted_price_usd"}.issubset(cleaned.columns):
        cleaned["discount_amount_usd"] = (
            cleaned["unit_price_usd"] - cleaned["discounted_price_usd"]
        ).round(2)

    if "return_status" in cleaned.columns:
        cleaned["is_returned"] = (
            cleaned["return_status"].astype(str).str.strip().str.lower().eq("returned")
        )

    return cleaned


def summarize_missing_values(df: pd.DataFrame) -> pd.Series:
    """Return and display missing-value counts across all columns."""
    missing = df.isnull().sum()
    non_zero = missing[missing > 0]
    if non_zero.empty:
        print("No missing values detected.")
    else:
        print("Missing values summary:\n", non_zero)
    return missing


def _aggregate_group_metrics(
    df: pd.DataFrame,
    group_col: str,
    revenue_col: str = "revenue_usd",
) -> pd.DataFrame:
    """Compute standardized sales KPIs grouped by a categorical column."""
    if group_col not in df.columns or revenue_col not in df.columns or df.empty:
        return pd.DataFrame()

    agg_spec: Dict[str, tuple[str, str]] = {
        "total_transactions": (revenue_col, "count"),
        "total_revenue": (revenue_col, "sum"),
        "avg_order_value": (revenue_col, "mean"),
    }

    if "units_sold" in df.columns:
        agg_spec["total_units"] = ("units_sold", "sum")
    if "discount_pct" in df.columns:
        agg_spec["avg_discount_pct"] = ("discount_pct", "mean")
    if "customer_rating" in df.columns:
        agg_spec["avg_customer_rating"] = ("customer_rating", "mean")
    if "return_status" in df.columns:
        temp = df.copy()
        temp["_is_returned"] = (
            temp["return_status"].astype(str).str.strip().str.lower().eq("returned")
        )
        agg_spec["return_rate_pct"] = ("_is_returned", lambda s: s.mean() * 100.0)
        df = temp

    summary = (
        df.groupby(group_col, dropna=False)
        .agg(**agg_spec)
        .reset_index()
        .sort_values("total_revenue", ascending=False)
        .reset_index(drop=True)
    )
    return summary


def compute_regional_revenue(
    df: pd.DataFrame,
    revenue_col: str = "revenue_usd",
) -> pd.DataFrame:
    """
    Aggregate sales revenue and order metrics by region.

    Defaults to ``revenue_usd`` to avoid summing across different local
    currencies, falling back to ``revenue_local_currency`` only if USD
    revenue is unavailable.
    """
    if "region" not in df.columns:
        return pd.DataFrame()

    target_col = revenue_col
    if target_col not in df.columns and "revenue_local_currency" in df.columns:
        target_col = "revenue_local_currency"

    return _aggregate_group_metrics(df, group_col="region", revenue_col=target_col)


def compute_category_performance(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate transactions, units, USD revenue, ratings, and returns by category."""
    return _aggregate_group_metrics(df, group_col="category", revenue_col="revenue_usd")


def compute_channel_and_segment_summary(
    df: pd.DataFrame,
    dimension: str = "sales_channel",
) -> pd.DataFrame:
    """Aggregate USD sales metrics by sales channel, customer segment, or payment method."""
    if dimension not in {"sales_channel", "customer_segment", "payment_method"}:
        raise ValueError(
            "dimension must be one of 'sales_channel', 'customer_segment', or 'payment_method'."
        )
    return _aggregate_group_metrics(df, group_col=dimension, revenue_col="revenue_usd")


def compute_temporal_trends(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate quarterly revenue and unit sales ordered chronologically."""
    required = {"year", "quarter", "revenue_usd"}
    if not required.issubset(df.columns) or df.empty:
        return pd.DataFrame()

    working = df.copy()
    working["_quarter_num"] = (
        working["quarter"].astype(str).str.extract(r"(\d+)", expand=False).astype(float)
    )

    agg_spec: Dict[str, tuple[str, str]] = {
        "total_transactions": ("revenue_usd", "count"),
        "total_revenue_usd": ("revenue_usd", "sum"),
        "avg_order_value_usd": ("revenue_usd", "mean"),
    }
    if "units_sold" in working.columns:
        agg_spec["total_units"] = ("units_sold", "sum")

    trends = (
        working.groupby(["year", "quarter", "_quarter_num"], dropna=False)
        .agg(**agg_spec)
        .reset_index()
        .sort_values(["year", "_quarter_num"])
        .drop(columns=["_quarter_num"])
        .reset_index(drop=True)
    )
    trends["period"] = trends["year"].astype(str) + "-" + trends["quarter"].astype(str)
    return trends


def analyze_fx_impact(df: pd.DataFrame) -> pd.DataFrame:
    """Compare USD revenue against local currency revenue by currency to surface FX effects."""
    required = {"currency", "fx_rate_to_usd", "revenue_usd", "revenue_local_currency"}
    if not required.issubset(df.columns) or df.empty:
        return pd.DataFrame()

    fx_summary = (
        df.groupby("currency", dropna=False)
        .agg(
            transactions=("revenue_usd", "count"),
            avg_fx_rate=("fx_rate_to_usd", "mean"),
            max_fx_rate=("fx_rate_to_usd", "max"),
            total_revenue_usd=("revenue_usd", "sum"),
            total_revenue_local=("revenue_local_currency", "sum"),
        )
        .reset_index()
        .sort_values("avg_fx_rate", ascending=False)
        .reset_index(drop=True)
    )
    return fx_summary


def _save_figure(fig: plt.Figure, output_path: str | Path) -> Path:
    """Ensure parent directories exist, save a Matplotlib figure, and close it."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved plot to {path}")
    return path


def _plot_categorical_scatter(
    ax: plt.Axes,
    df: pd.DataFrame,
    x: str,
    y: str,
    hue: Optional[str],
) -> None:
    """Plot a grouped scatter chart using seaborn if installed, otherwise Matplotlib."""
    if sns is not None:
        hue_col = hue if hue in df.columns else None
        sns.scatterplot(x=x, y=y, hue=hue_col, data=df, alpha=0.75, ax=ax)
        return

    if hue and hue in df.columns:
        for label, subset in df.groupby(hue):
            ax.scatter(subset[x], subset[y], label=str(label), alpha=0.75)
        ax.legend(title=hue, fontsize=8)
    else:
        ax.scatter(df[x], df[y], alpha=0.75)


def plot_price_vs_discount(
    df: pd.DataFrame,
    output_path: str | Path = "price_vs_discount.png",
    hue: str = "region",
) -> Path:
    """Visualize the relationship between unit price and discounted price in USD."""
    if not {"unit_price_usd", "discounted_price_usd"}.issubset(df.columns):
        raise ValueError("DataFrame must include 'unit_price_usd' and 'discounted_price_usd'.")

    fig, ax = plt.subplots(figsize=(8, 5))
    _plot_categorical_scatter(ax, df, x="unit_price_usd", y="discounted_price_usd", hue=hue)
    ax.set_title("Unit Price vs. Discounted Price (USD)")
    ax.set_xlabel("Unit Price (USD)")
    ax.set_ylabel("Discounted Price (USD)")
    ax.grid(True, linestyle="--", alpha=0.35)
    return _save_figure(fig, output_path)


def plot_revenue_by_region(
    df: pd.DataFrame,
    output_path: str | Path = "revenue_by_region.png",
) -> Path:
    """Plot a horizontal bar chart of total USD revenue by region."""
    regional = compute_regional_revenue(df, revenue_col="revenue_usd")
    if regional.empty:
        raise ValueError("Unable to compute regional revenue from the provided DataFrame.")

    ordered = regional.sort_values("total_revenue", ascending=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(ordered["region"], ordered["total_revenue"], color="#1f77b4")
    ax.set_title("Total Sales Revenue by Region (USD)")
    ax.set_xlabel("Total Revenue (USD)")
    ax.set_ylabel("Region")
    ax.grid(True, axis="x", linestyle="--", alpha=0.35)
    return _save_figure(fig, output_path)


def plot_category_performance(
    df: pd.DataFrame,
    output_path: str | Path = "category_performance.png",
) -> Path:
    """Plot total USD revenue across Apple product categories."""
    summary = compute_category_performance(df)
    if summary.empty:
        raise ValueError("Unable to compute category performance from the provided DataFrame.")

    ordered = summary.sort_values("total_revenue", ascending=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(ordered["category"], ordered["total_revenue"], color="#2ca02c")
    ax.set_title("Total Sales Revenue by Product Category (USD)")
    ax.set_xlabel("Total Revenue (USD)")
    ax.set_ylabel("Category")
    ax.grid(True, axis="x", linestyle="--", alpha=0.35)
    return _save_figure(fig, output_path)


def plot_quarterly_revenue_trend(
    df: pd.DataFrame,
    output_path: str | Path = "quarterly_revenue_trend.png",
) -> Path:
    """Plot quarterly USD revenue progression over time."""
    trends = compute_temporal_trends(df)
    if trends.empty:
        raise ValueError("Unable to compute temporal trends from the provided DataFrame.")

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(trends["period"], trends["total_revenue_usd"], marker="o", linewidth=2, color="#ff7f0e")
    ax.set_title("Quarterly Global Sales Revenue Trend (USD)")
    ax.set_xlabel("Period (Year-Quarter)")
    ax.set_ylabel("Total Revenue (USD)")
    ax.tick_params(axis="x", rotation=45)
    ax.grid(True, linestyle="--", alpha=0.35)
    return _save_figure(fig, output_path)


def run_full_analysis(
    filepath: str | Path,
    output_dir: str | Path = "outputs",
    generate_plots: bool = True,
) -> Dict[str, object]:
    """Execute the complete EDA pipeline and optionally save summary charts."""
    raw_df = load_sales_data(filepath)
    missing = summarize_missing_values(raw_df)
    df = clean_sales_data(raw_df)

    results: Dict[str, object] = {
        "row_count": len(df),
        "missing_values": missing,
        "regional_revenue": compute_regional_revenue(df),
        "category_performance": compute_category_performance(df),
        "channel_summary": compute_channel_and_segment_summary(df, "sales_channel"),
        "segment_summary": compute_channel_and_segment_summary(df, "customer_segment"),
        "temporal_trends": compute_temporal_trends(df),
        "fx_impact": analyze_fx_impact(df),
        "plots": [],
    }

    if generate_plots:
        out = Path(output_dir)
        plots = [
            plot_price_vs_discount(df, out / "price_vs_discount.png"),
            plot_revenue_by_region(df, out / "revenue_by_region.png"),
            plot_category_performance(df, out / "category_performance.png"),
            plot_quarterly_revenue_trend(df, out / "quarterly_revenue_trend.png"),
        ]
        results["plots"] = plots

    return results


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Apple Global Sales EDA.")
    parser.add_argument(
        "--data",
        default="apple_global_sales_dataset.csv",
        help="Path to the Apple global sales CSV file.",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs",
        help="Directory where generated charts will be saved.",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip generating PNG plots and print tabular summaries only.",
    )
    return parser


if __name__ == "__main__":
    args = _build_arg_parser().parse_args()
    try:
        analysis = run_full_analysis(
            filepath=args.data,
            output_dir=args.output_dir,
            generate_plots=not args.no_plots,
        )
        print("\n--- Regional Revenue Breakdown (USD) ---")
        print(analysis["regional_revenue"])
        print("\n--- Category Performance (USD) ---")
        print(analysis["category_performance"])
        print("\n--- Quarterly Revenue Trend (USD) ---")
        print(analysis["temporal_trends"])
    except FileNotFoundError as exc:
        print(f"{exc} Please provide a valid CSV path via --data.")
