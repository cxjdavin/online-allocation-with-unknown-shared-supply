"""
Taxi processing code from Mengchu
"""
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
import geopandas as gpd


# Folder containing the raw taxi data and geographic metadata.
DATA_DIR = Path("data")

# Folder where the processed taxi instance will be saved.
OUTPUT_DIR = Path("outputs/taxi_instance")

# Use all local 2026 yellow taxi parquet files in DATA_DIR.
# Example: yellow_tripdata_2026-01.parquet, yellow_tripdata_2026-02.parquet, etc.
TAXI_PARQUET_PATHS = sorted(DATA_DIR.glob("yellow_tripdata_2026-*.parquet"))

# Taxi location metadata.
ZONE_LOOKUP_PATH = DATA_DIR / "taxi_zone_lookup.csv"
TAXI_ZONES_ZIP_PATH = DATA_DIR / "taxi_zones.zip"

# Time window used for the taxi demand sequence.
# END_DATE is exclusive.
START_DATE = "2026-01-01"
END_DATE = "2026-04-01"


def validate_inputs():
    """
    Check that the required raw data files are available before processing.

    This function only checks file availability. It does not inspect the
    contents of the taxi files or validate the schema.
    """
    if not ZONE_LOOKUP_PATH.exists():
        raise FileNotFoundError(f"Missing zone lookup file: {ZONE_LOOKUP_PATH}")

    if not TAXI_ZONES_ZIP_PATH.exists():
        raise FileNotFoundError(
            f"Missing taxi zones shapefile archive: {TAXI_ZONES_ZIP_PATH}"
        )

    if len(TAXI_PARQUET_PATHS) == 0:
        raise FileNotFoundError(
            f"No yellow_tripdata_2026-*.parquet files found in {DATA_DIR}"
        )


def load_taxi_trips():
    """
    Load yellow taxi trip records and keep the fields needed for demand.

    The demand process uses pickup time and pickup location only:
        - tpep_pickup_datetime gives the time period;
        - PULocationID gives the pickup zone.
    """
    trip_columns = ["tpep_pickup_datetime", "PULocationID"]

    trip_frames = []
    for path in TAXI_PARQUET_PATHS:
        trips_one_month = pd.read_parquet(path, columns=trip_columns)
        trips_one_month["source_file"] = path.name
        trip_frames.append(trips_one_month)

    trips = pd.concat(trip_frames, ignore_index=True)

    # Convert pickup timestamps to pandas datetime format.
    trips["tpep_pickup_datetime"] = pd.to_datetime(
        trips["tpep_pickup_datetime"],
        errors="coerce",
    )

    # Keep pickups in the target time window.
    start_date = pd.Timestamp(START_DATE)
    end_date = pd.Timestamp(END_DATE)

    trips = trips[
        (trips["tpep_pickup_datetime"] >= start_date)
        & (trips["tpep_pickup_datetime"] < end_date)
    ].copy()

    # Drop rows that cannot be assigned to a time or pickup zone.
    trips = trips.dropna(subset=["tpep_pickup_datetime", "PULocationID"]).copy()

    # Store the calendar day of each pickup.
    trips["pickup_date"] = trips["tpep_pickup_datetime"].dt.floor("D")

    # Use location IDs for merging with the taxi zone lookup table.
    trips["PULocationID"] = trips["PULocationID"].astype(int)

    return trips

def load_zone_lookup():
    """
    Load the taxi zone lookup table.

    This table maps each numeric taxi location ID to geographic labels
    such as Borough, Zone, and service_zone.
    """
    zone_lookup = pd.read_csv(ZONE_LOOKUP_PATH)

    # Standardize the location ID column name for merging with trips.
    zone_lookup = zone_lookup.rename(columns={"LocationID": "PULocationID"})

    # Keep only columns needed for pickup-site construction.
    zone_lookup = zone_lookup[
        ["PULocationID", "Borough", "Zone", "service_zone"]
    ].copy()

    zone_lookup["PULocationID"] = zone_lookup["PULocationID"].astype(int)

    return zone_lookup

def weighted_median(values, weights):
    """
    Compute the weighted median of a one-dimensional array.

    The weighted median is the smallest value at which the cumulative
    weight reaches at least half of the total weight.
    """
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)

    order = np.argsort(values)
    sorted_values = values[order]
    sorted_weights = weights[order]

    cumulative_weight = np.cumsum(sorted_weights)
    cutoff = 0.5 * sorted_weights.sum()

    return sorted_values[np.searchsorted(cumulative_weight, cutoff)]

def add_site_labels(trips):
    """
    Construct OSSA site labels from taxi pickup-zone metadata.

    Most sites are defined as borough-level service regions. The dominant
    Manhattan Yellow Zone region is split into north and south subregions
    using a demand-weighted median of taxi-zone centroid y-coordinates.
    """
    trips = trips.copy()

    # Remove rows whose pickup location did not match valid zone metadata.
    trips = trips.dropna(subset=["Borough", "service_zone"]).copy()

    # Remove rows explicitly labeled as unknown in the lookup table.
    trips = trips[
        (trips["Borough"] != "Unknown")
        & (trips["service_zone"] != "Unknown")
    ].copy()

    # Base site definition.
    trips["site_name"] = (
        trips["Borough"].astype(str)
        + " — "
        + trips["service_zone"].astype(str)
    )

    manhattan_yellow_mask = (
        (trips["Borough"] == "Manhattan")
        & (trips["service_zone"] == "Yellow Zone")
    )

    manhattan_yellow = trips.loc[
        manhattan_yellow_mask,
        ["PULocationID", "zone_centroid_y"],
    ].dropna(subset=["zone_centroid_y"])

    # Split Manhattan Yellow Zone only if centroid information is available.
    if not manhattan_yellow.empty:
        zone_counts = (
            manhattan_yellow.groupby("PULocationID")
            .agg(
                zone_centroid_y=("zone_centroid_y", "first"),
                demand=("PULocationID", "size"),
            )
            .reset_index()
        )

        split_y = weighted_median(
            zone_counts["zone_centroid_y"],
            zone_counts["demand"],
        )

        south_mask = manhattan_yellow_mask & (trips["zone_centroid_y"] <= split_y)
        north_mask = manhattan_yellow_mask & (trips["zone_centroid_y"] > split_y)

        trips.loc[south_mask, "site_name"] = "Manhattan — Yellow Zone South"
        trips.loc[north_mask, "site_name"] = "Manhattan — Yellow Zone North"

    return trips

def build_daily_demand(trips):
    """
    Aggregate trip-level pickup records into daily site-level demand.

    The output rows are calendar days and the output columns are OSSA sites.
    Entry (t, i) is the number of pickups from site i on day t.
    """
    # Count pickups by day and site.
    demand_long = (
        trips.groupby(["pickup_date", "site_name"])
        .size()
        .reset_index(name="demand")
    )

    # Convert from long format to a date-by-site matrix.
    daily_demand = demand_long.pivot(
        index="pickup_date",
        columns="site_name",
        values="demand",
    )

    # Missing entries mean no pickups occurred for that site on that day.
    daily_demand = daily_demand.fillna(0).astype(int)

    # Ensure all calendar days in the target window appear as rows.
    full_dates = pd.date_range(
        start=pd.Timestamp(START_DATE),
        end=pd.Timestamp(END_DATE) - pd.Timedelta(days=1),
        freq="D",
    )
    daily_demand = daily_demand.reindex(full_dates, fill_value=0)

    # Give the date index a clear name before saving to CSV later.
    daily_demand.index.name = "date"

    return daily_demand

def save_demand_outputs(daily_demand):
    """
    Save the site-level demand sequence.

    The CSV file records the same demand matrix with date and site labels.
    The NPY file stores the numerical array used by the OSSA simulator.
    """
    daily_demand.to_csv(OUTPUT_DIR / "daily_demand.csv")

    all_demands = daily_demand.to_numpy(dtype=int)
    np.save(OUTPUT_DIR / "all_demands.npy", all_demands)

    return all_demands

def load_taxi_zone_geometries():
    """
    Load taxi-zone geometries from the shapefile archive.

    The shapefile provides geographic polygons for the standard taxi
    location IDs. These polygons are used to compute site-level centroids
    and shipment weights.
    """
    extract_dir = OUTPUT_DIR / "taxi_zones_shapefile"

    # Extract the shapefile archive once if needed.
    if not extract_dir.exists():
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(TAXI_ZONES_ZIP_PATH, "r") as zip_ref:
            zip_ref.extractall(extract_dir)

    # The shapefile may be stored inside a nested folder.
    shapefile_paths = list(extract_dir.rglob("*.shp"))
    if len(shapefile_paths) != 1:
        raise FileNotFoundError(
            f"Expected exactly one shapefile under {extract_dir}, "
            f"found {len(shapefile_paths)}."
        )

    zones = gpd.read_file(shapefile_paths[0])

    # Use the same pickup-location ID name used by the taxi trip records.
    zones = zones.rename(columns={"LocationID": "PULocationID"})

    # Keep only the ID and polygon geometry needed for weight construction.
    zones = zones[["PULocationID", "geometry"]].copy()
    zones["PULocationID"] = zones["PULocationID"].astype(int)

    return zones

def attach_zone_centroids(trips, zones):
    """
    Attach projected taxi-zone centroid coordinates to each pickup record.

    These centroids are used only to define the Manhattan Yellow Zone split.
    The original pickup data contains taxi-zone IDs, not exact pickup
    coordinates, so each pickup is represented by the centroid of its
    pickup taxi zone.
    """
    trips = trips.copy()

    # Work in a local projected coordinate system before computing centroids.
    zones_projected = zones.to_crs(epsg=2263).copy()
    zones_projected["zone_centroid"] = zones_projected.geometry.centroid
    zones_projected["zone_centroid_x"] = zones_projected["zone_centroid"].x
    zones_projected["zone_centroid_y"] = zones_projected["zone_centroid"].y

    zone_centroids = zones_projected[
        ["PULocationID", "zone_centroid_x", "zone_centroid_y"]
    ].copy()

    trips = trips.merge(
        zone_centroids,
        on="PULocationID",
        how="left",
        validate="many_to_one",
    )

    return trips

def build_site_geometries(trips, zones):
    """
    Compute one geographic representative point for each OSSA site.

    Each OSSA site may contain multiple taxi zones. We first count how much
    demand each taxi zone contributes to each site, then compute a
    demand-weighted centroid for the site.
    """
    # Count pickups by site and taxi zone.
    zone_demand = (
        trips.groupby(["site_name", "PULocationID"])
        .size()
        .reset_index(name="zone_demand")
    )

    # Attach taxi-zone geometries.
    zone_demand = zone_demand.merge(
        zones,
        on="PULocationID",
        how="left",
        validate="many_to_one",
    )

    # Remove location IDs without geographic polygons, such as 264 and 265.
    zone_demand = zone_demand.dropna(subset=["geometry"]).copy()

    # Convert to a GeoDataFrame before computing centroids.
    zone_demand = gpd.GeoDataFrame(
        zone_demand,
        geometry="geometry",
        crs=zones.crs,
    )

    # Use a local projected coordinate system before computing centroids and distances.
    # EPSG:2263 is standard for NYC-area spatial data.
    zone_demand = zone_demand.to_crs(epsg=2263)

    # Compute the centroid of each taxi-zone polygon.
    zone_demand["centroid"] = zone_demand.geometry.centroid
    zone_demand["centroid_x"] = zone_demand["centroid"].x
    zone_demand["centroid_y"] = zone_demand["centroid"].y

    # Compute demand-weighted site centroids.
    site_rows = []
    for site_name, group in zone_demand.groupby("site_name"):
        weights = group["zone_demand"].to_numpy(dtype=float)

        centroid_x = np.average(group["centroid_x"], weights=weights)
        centroid_y = np.average(group["centroid_y"], weights=weights)

        site_rows.append(
            {
                "site_name": site_name,
                "centroid_x": centroid_x,
                "centroid_y": centroid_y,
                "total_zone_demand_for_geometry": weights.sum(),
            }
        )

    site_geometry = pd.DataFrame(site_rows).sort_values("site_name").reset_index(drop=True)

    return site_geometry

def compute_site_weights(site_geometry):
    """
    Compute site-level shipment weights from site centroids.

    The reference warehouse is modeled as the demand-weighted centroid of
    all OSSA sites. The shipment weight w_i is the projected Euclidean
    distance from this reference point to site i.
    """
    site_geometry = site_geometry.copy()

    weights = site_geometry["total_zone_demand_for_geometry"].to_numpy(dtype=float)

    warehouse_x = np.average(site_geometry["centroid_x"], weights=weights)
    warehouse_y = np.average(site_geometry["centroid_y"], weights=weights)

    site_geometry["warehouse_x"] = warehouse_x
    site_geometry["warehouse_y"] = warehouse_y

    dx = site_geometry["centroid_x"] - warehouse_x
    dy = site_geometry["centroid_y"] - warehouse_y

    raw_distance = np.sqrt(dx ** 2 + dy ** 2)

    # Use the projected Euclidean distance as the shipment weight.
    # Since EPSG:2263 is a NYC-area projected coordinate system, these values
    # are in the native projected units of that CRS.
    site_geometry["shipment_weight_w_i"] = raw_distance

    # Avoid exactly zero shipment weights, which would make gamma_i undefined
    # in the experiment file.
    min_positive_weight = site_geometry.loc[
        site_geometry["shipment_weight_w_i"] > 0,
        "shipment_weight_w_i",
    ].min()

    site_geometry["shipment_weight_w_i"] = site_geometry["shipment_weight_w_i"].clip(
        lower=0.1 * min_positive_weight
    )

    return site_geometry

def build_site_table(daily_demand, site_geometry):
    """
    Build the site-level summary table.

    The site order is taken from the columns of daily_demand. This order
    must match the columns of all_demands.npy and the entries of w.npy.
    """
    site_names = list(daily_demand.columns)

    site_table = pd.DataFrame(
        {
            "site_id": np.arange(len(site_names)),
            "site_name": site_names,
            "total_demand_D_i": daily_demand.sum(axis=0).to_numpy(dtype=int),
            "max_daily_demand": daily_demand.max(axis=0).to_numpy(dtype=int),
        }
    )

    site_table = site_table.merge(
        site_geometry[
            [
                "site_name",
                "centroid_x",
                "centroid_y",
                "warehouse_x",
                "warehouse_y",
                "shipment_weight_w_i",
            ]
        ],
        on="site_name",
        how="left",
        validate="one_to_one",
    )

    if site_table["shipment_weight_w_i"].isna().any():
        missing_sites = site_table.loc[
            site_table["shipment_weight_w_i"].isna(),
            "site_name",
        ].tolist()
        raise ValueError(f"Missing shipment weights for sites: {missing_sites}")

    return site_table

def save_site_outputs(site_table):
    """
    Save site-level outputs.

    The CSV file records site names, demand summaries, centroids, and weights.
    The NPY file stores the weight vector used by the OSSA simulator.
    """
    site_table.to_csv(OUTPUT_DIR / "site_table.csv", index=False)

    w = site_table["shipment_weight_w_i"].to_numpy(dtype=float)
    np.save(OUTPUT_DIR / "w.npy", w)

    return w

def create_taxi_instance():
    """
    Build the taxi-based OSSA data instance.

    The final outputs of this file will be:
        1. all_demands.npy: daily demand matrix with shape (T, n);
        2. w.npy: site-level shipment weights with shape (n,);
        3. site_table.csv: site-level summary;
        4. daily_demand.csv: demand table.

    The supply level, penalty parameter, shipment capacity, gamma values,
    and additive theorem term are intentionally not set here. Those belong
    to the experiment file.
    """
    validate_inputs()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    trips = load_taxi_trips()
    zone_lookup = load_zone_lookup()
    zones = load_taxi_zone_geometries()

    trips = trips.merge(
        zone_lookup,
        on="PULocationID",
        how="left",
        validate="many_to_one",
    )

    trips = attach_zone_centroids(trips, zones)
    trips = add_site_labels(trips)

    daily_demand = build_daily_demand(trips)
    all_demands = save_demand_outputs(daily_demand)

    site_geometry = build_site_geometries(trips, zones)
    site_geometry = compute_site_weights(site_geometry)

    site_table = build_site_table(daily_demand, site_geometry)
    w = save_site_outputs(site_table)

    return w, all_demands