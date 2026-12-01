"""
Plotting utilities for the Portugal Real Estate price prediction project.
"""

import json
import requests
import geopandas as gpd
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats


def plot_listings_and_price_per_month(df, date_col="PublishDate", price_col="Price"):
    """
    Plots two side-by-side charts: number of listings per month (bar chart)
    and median price per month (line chart), both aggregated from date_col.

    Parameters:
        df: DataFrame containing the date and price columns
        date_col: name of the datetime column to group by month
        price_col: name of the price column to compute the median of
    """
    fig, axes = plt.subplots(1, 2, figsize=(18, 5))

    listings_per_month = df[date_col].dt.to_period("M").value_counts().sort_index()
    listings_per_month.plot(kind="bar", ax=axes[0])
    axes[0].set_title("Number of Listings per Month")
    axes[0].set_xlabel("Month")
    axes[0].set_ylabel("Number of Listings")
    axes[0].tick_params(axis="x", rotation=90)

    median_price_per_month = (
        df.groupby(df[date_col].dt.to_period("M"))[price_col].median().sort_index()
    )
    median_price_per_month.plot(kind="line", marker="o", ax=axes[1])
    axes[1].set_title("Median Price per Month")
    axes[1].set_xlabel("Month")
    axes[1].set_ylabel("Median Price (€)")
    axes[1].tick_params(axis="x", rotation=45)

    plt.tight_layout()
    plt.show()


def compute_district_summary(df, district_col="District", price_col="Price"):
    """
    Computes per-district listing counts and median price, with district
    names uppercased to match the geojson source's naming convention.

    Parameters:
        df: DataFrame containing the district and price columns
        district_col: name of the district column
        price_col: name of the price column to compute the median of

    Returns:
        (district_counts, district_median_price): two DataFrames, each with
        columns ['District', <value column>], ready for the choropleth map.
    """
    district_counts = df[district_col].str.upper().value_counts().reset_index()
    district_counts.columns = ["District", "Count"]

    district_median_price = df.groupby(district_col)[price_col].median().reset_index()
    district_median_price.columns = ["District", "Median_Price"]
    district_median_price["District"] = district_median_price["District"].str.upper()

    return district_counts, district_median_price


def fetch_portugal_districts_geojson(
    url="https://raw.githubusercontent.com/nmota/caop_GeoJSON/master/ContinenteDistritos.geojson",
    source_crs="EPSG:3763",
):
    """
    Fetches the Portugal mainland districts geojson, fixes its UTF-8 BOM
    encoding, and reprojects it from the source CRS (a Portuguese national
    grid, in meters) to standard WGS84 lat/lon so it renders correctly in
    Plotly.

    Parameters:
        url: raw geojson URL to fetch
        source_crs: the geojson's original coordinate reference system

    Returns:
        A geojson-compatible dict, reprojected to EPSG:4326.
    """
    response = requests.get(url, timeout=10)
    geojson_data = json.loads(response.content.decode("utf-8-sig"))

    gdf = gpd.GeoDataFrame.from_features(geojson_data["features"])
    gdf = gdf.set_crs(source_crs)
    gdf = gdf.to_crs("EPSG:4326")

    return json.loads(gdf.to_json())


def plot_district_choropleth(district_counts, district_median_price, geojson_fixed):
    """
    Plots two side-by-side choropleth maps of Portugal: number of listings
    per district, and median price per district.

    Parameters:
        district_counts: DataFrame with columns ['District', 'Count']
        district_median_price: DataFrame with columns ['District', 'Median_Price']
        geojson_fixed: a WGS84-projected geojson dict (see fetch_portugal_districts_geojson)
    """
    fig = make_subplots(
        rows=1,
        cols=2,
        specs=[[{"type": "choropleth"}, {"type": "choropleth"}]],
        subplot_titles=(
            "Number of Listings per District",
            "Median Price per District (€)",
        ),
    )

    fig.add_trace(
        go.Choropleth(
            geojson=geojson_fixed,
            locations=district_counts["District"],
            z=district_counts["Count"],
            featureidkey="properties.Distrito",
            colorscale="YlOrRd",
            colorbar=dict(title="Count", x=0.45),
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Choropleth(
            geojson=geojson_fixed,
            locations=district_median_price["District"],
            z=district_median_price["Median_Price"],
            featureidkey="properties.Distrito",
            colorscale="YlOrRd",
            colorbar=dict(title="Median Price (€)", x=1.02),
        ),
        row=1,
        col=2,
    )

    fig.update_geos(
        visible=False,
        lataxis_range=[36.5, 42.5],
        lonaxis_range=[-9.6, -6],
        projection_type="mercator",
    )

    fig.update_layout(
        height=600, width=1200, title_text="Listings Count vs Median Price by District"
    )
    fig.show()


def graph_data_normality(first_col, second_col, first_title, second_title):
    fig, axes = plt.subplots(1, 2, figsize=(12,5))
    stats.probplot(first_col, dist="norm", plot=axes[0])
    axes[0].set_title(first_title)
    stats.probplot(second_col, dist="norm", plot=axes[1])
    axes[1].set_title(second_title)
    plt.show()