"""Unit and integration tests for apple_sales_analysis."""

from pathlib import Path

import pandas as pd
import pytest

import apple_sales_analysis as asa


@pytest.fixture()
def sample_sales_df() -> pd.DataFrame:
    """Create a realistic sample DataFrame matching the 27-column dataset schema."""
    return pd.DataFrame(
        [
            {
                "sale_id": "APPL-00000001",
                "sale_date": "2022-01-03",
                "year": 2022,
                "quarter": "Q1",
                "month": "January",
                "country": "Argentina",
                "region": "South America",
                "city": "Buenos Aires",
                "product_name": "AirPods (3rd Gen)",
                "category": "AirPods",
                "storage": None,
                "color": "White",
                "unit_price_usd": 180.0,
                "discount_pct": 10,
                "units_sold": 2,
                "discounted_price_usd": 162.0,
                "revenue_usd": 324.0,
                "currency": "ARS",
                "fx_rate_to_usd": 900.0,
                "revenue_local_currency": 291600.0,
                "sales_channel": "Apple Store",
                "payment_method": "Credit Card",
                "customer_segment": "Individual",
                "customer_age_group": "18-24",
                "previous_device_os": None,
                "customer_rating": 4.5,
                "return_status": "Kept",
            },
            {
                "sale_id": "APPL-00000002",
                "sale_date": "2023-05-23",
                "year": 2023,
                "quarter": "Q2",
                "month": "May",
                "country": "Japan",
                "region": "Asia",
                "city": "Tokyo",
                "product_name": "MacBook Pro 14-inch (M3)",
                "category": "Mac",
                "storage": "512GB",
                "color": "Space Black",
                "unit_price_usd": 2000.0,
                "discount_pct": 5,
                "units_sold": 1,
                "discounted_price_usd": 1900.0,
                "revenue_usd": 1900.0,
                "currency": "JPY",
                "fx_rate_to_usd": 150.0,
                "revenue_local_currency": 285000.0,
                "sales_channel": "Authorized Reseller",
                "payment_method": "Debit Card",
                "customer_segment": "Business",
                "customer_age_group": "25-34",
                "previous_device_os": "Windows",
                "customer_rating": None,
                "return_status": "Returned",
            },
            {
                "sale_id": "APPL-00000003",
                "sale_date": "2023-01-15",
                "year": 2023,
                "quarter": "Q1",
                "month": "January",
                "country": "Japan",
                "region": "Asia",
                "city": "Osaka",
                "product_name": "iPhone 15 Pro",
                "category": "iPhone",
                "storage": "256GB",
                "color": "Natural Titanium",
                "unit_price_usd": 1000.0,
                "discount_pct": 0,
                "units_sold": 3,
                "discounted_price_usd": 1000.0,
                "revenue_usd": 3000.0,
                "currency": "JPY",
                "fx_rate_to_usd": 140.0,
                "revenue_local_currency": 420000.0,
                "sales_channel": "Apple Store",
                "payment_method": "Credit Card",
                "customer_segment": "Individual",
                "customer_age_group": "35-44",
                "previous_device_os": "Android",
                "customer_rating": 5.0,
                "return_status": "Kept",
            },
            {
                "sale_id": "APPL-00000004",
                "sale_date": "2024-11-10",
                "year": 2024,
                "quarter": "Q4",
                "month": "November",
                "country": "USA",
                "region": "North America",
                "city": "Cupertino",
                "product_name": "iPhone 15 Pro",
                "category": "iPhone",
                "storage": "128GB",
                "color": "Blue",
                "unit_price_usd": 900.0,
                "discount_pct": 0,
                "units_sold": 1,
                "discounted_price_usd": 900.0,
                "revenue_usd": 900.0,
                "currency": "USD",
                "fx_rate_to_usd": 1.0,
                "revenue_local_currency": 900.0,
                "sales_channel": "Corporate/B2B",
                "payment_method": "Net Banking",
                "customer_segment": "Business",
                "customer_age_group": "45-54",
                "previous_device_os": None,
                "customer_rating": 4.0,
                "return_status": "Kept",
            },
        ]
    )


def test_load_sales_data_reads_csv(tmp_path: Path, sample_sales_df: pd.DataFrame) -> None:
    csv_path = tmp_path / "sales.csv"
    sample_sales_df.to_csv(csv_path, index=False)

    loaded = asa.load_sales_data(csv_path)
    assert loaded.shape == sample_sales_df.shape
    assert list(loaded.columns) == list(sample_sales_df.columns)


def test_load_sales_data_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        asa.load_sales_data(tmp_path / "does_not_exist.csv")


def test_clean_sales_data_does_not_mutate_input(sample_sales_df: pd.DataFrame) -> None:
    original_missing = sample_sales_df["storage"].isna().sum()
    cleaned = asa.clean_sales_data(sample_sales_df)

    assert sample_sales_df["storage"].isna().sum() == original_missing
    assert cleaned["storage"].isna().sum() == 0
    assert cleaned["previous_device_os"].isna().sum() == 0
    assert pd.api.types.is_datetime64_any_dtype(cleaned["sale_date"])
    assert cleaned.loc[0, "discount_amount_usd"] == pytest.approx(18.0)
    assert bool(cleaned.loc[1, "is_returned"]) is True
    assert bool(cleaned.loc[0, "is_returned"]) is False


def test_summarize_missing_values(sample_sales_df: pd.DataFrame) -> None:
    missing = asa.summarize_missing_values(sample_sales_df)
    assert missing["storage"] == 1
    assert missing["previous_device_os"] == 2
    assert missing["customer_rating"] == 1
    assert missing["sale_id"] == 0


def test_compute_regional_revenue_uses_usd_by_default(sample_sales_df: pd.DataFrame) -> None:
    regional = asa.compute_regional_revenue(sample_sales_df)
    assert list(regional["region"]) == ["Asia", "North America", "South America"]
    asia_row = regional.loc[regional["region"] == "Asia"].iloc[0]
    assert asia_row["total_transactions"] == 2
    assert asia_row["total_revenue"] == pytest.approx(4900.0)
    assert asia_row["total_units"] == 4
    assert asia_row["return_rate_pct"] == pytest.approx(50.0)


def test_compute_regional_revenue_missing_column_returns_empty() -> None:
    df = pd.DataFrame({"foo": [1, 2]})
    assert asa.compute_regional_revenue(df).empty


def test_compute_category_performance(sample_sales_df: pd.DataFrame) -> None:
    cat = asa.compute_category_performance(sample_sales_df)
    assert cat.iloc[0]["category"] == "iPhone"
    assert cat.iloc[0]["total_revenue"] == pytest.approx(3900.0)
    assert cat.iloc[0]["total_units"] == 4


def test_compute_channel_and_segment_summary(sample_sales_df: pd.DataFrame) -> None:
    channels = asa.compute_channel_and_segment_summary(sample_sales_df, "sales_channel")
    assert channels.iloc[0]["sales_channel"] == "Apple Store"
    assert channels.iloc[0]["total_revenue"] == pytest.approx(3324.0)

    segments = asa.compute_channel_and_segment_summary(sample_sales_df, "customer_segment")
    assert set(segments["customer_segment"]) == {"Individual", "Business"}

    with pytest.raises(ValueError):
        asa.compute_channel_and_segment_summary(sample_sales_df, "invalid_dimension")


def test_compute_temporal_trends_chronological_order(sample_sales_df: pd.DataFrame) -> None:
    trends = asa.compute_temporal_trends(sample_sales_df)
    assert list(trends["period"]) == ["2022-Q1", "2023-Q1", "2023-Q2", "2024-Q4"]
    assert trends["total_revenue_usd"].sum() == pytest.approx(6124.0)


def test_analyze_fx_impact(sample_sales_df: pd.DataFrame) -> None:
    fx = asa.analyze_fx_impact(sample_sales_df)
    assert fx.iloc[0]["currency"] == "ARS"
    assert fx.iloc[0]["avg_fx_rate"] == pytest.approx(900.0)
    assert fx.iloc[0]["total_revenue_local"] == pytest.approx(291600.0)


def test_plot_functions_create_png_files(tmp_path: Path, sample_sales_df: pd.DataFrame) -> None:
    p1 = asa.plot_price_vs_discount(sample_sales_df, tmp_path / "p1.png")
    p2 = asa.plot_revenue_by_region(sample_sales_df, tmp_path / "p2.png")
    p3 = asa.plot_category_performance(sample_sales_df, tmp_path / "p3.png")
    p4 = asa.plot_quarterly_revenue_trend(sample_sales_df, tmp_path / "p4.png")

    for plot_path in (p1, p2, p3, p4):
        assert plot_path.exists()
        assert plot_path.stat().st_size > 0


def test_run_full_analysis_end_to_end(tmp_path: Path, sample_sales_df: pd.DataFrame) -> None:
    csv_path = tmp_path / "apple_global_sales_dataset.csv"
    sample_sales_df.to_csv(csv_path, index=False)
    out_dir = tmp_path / "charts"

    results = asa.run_full_analysis(csv_path, output_dir=out_dir, generate_plots=True)

    assert results["row_count"] == 4
    assert len(results["plots"]) == 4
    assert all(Path(p).exists() for p in results["plots"])
    assert not results["regional_revenue"].empty
    assert not results["category_performance"].empty
    assert not results["temporal_trends"].empty
    assert not results["fx_impact"].empty
