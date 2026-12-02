import xarray as xr
import numpy as np
from pathlib import Path


def spherical_polygon_area(lon_deg, lat_deg, radius=6_371_000.0):
    """
    Approximate area of spherical polygon cells from ordered lon/lat vertices.

    Parameters
    ----------
    lon_deg, lat_deg : ndarray
        Arrays with shape (cell, nvertex), in degrees.
    radius : float
        Earth radius in metres.

    Returns
    -------
    area : ndarray
        Cell areas in m2, shape (cell,).
    """
    lon = np.deg2rad(lon_deg)
    lat = np.deg2rad(lat_deg)

    # Ensure longitude differences cross the dateline correctly
    dlon = np.diff(
        np.unwrap(
            np.concatenate([lon, lon[:, :1]], axis=1),
            axis=1
        ),
        axis=1,
    )

    lat1 = lat
    lat2 = np.roll(lat, -1, axis=1)

    # Spherical polygon area approximation
    area = 0.5 * radius**2 * np.abs(
        np.sum(dlon * (np.sin(lat1) + np.sin(lat2)), axis=1)
    )

    return area


def compute_global_tas_timeseries(run_name, year_min, year_max):
    data_dir = Path(f"/nobackup/users/linden/ece4/runs/{run_name}/oifs")

    outdir = Path.home() / "tas_output"
    outdir.mkdir(parents=True, exist_ok=True)

    outfile = outdir / (
        f"tas_quicklook_global_mean_"
        f"{run_name}_{year_min}_{year_max}.nc"
    )

    time_coder = xr.coders.CFDatetimeCoder(use_cftime=True)

    annual_means = []
    units = ""

    print(f"\nProcessing global TAS {run_name}: {year_min}-{year_max}")

    # ------------------------------------------------------------------
    # Get grid-cell areas from the first available atmospheric file.
    # The grid should be identical for all years.
    # ------------------------------------------------------------------
    grid_file = data_dir / f"{run_name}_atm_cmip6_1m_{year_min}-{year_min}.nc"

    if not grid_file.exists():
        raise FileNotFoundError(f"Missing file: {grid_file}")

    with xr.open_dataset(grid_file, decode_times=False) as ds_grid:
        lon_bnds = ds_grid["bounds_lon"].values
        lat_bnds = ds_grid["bounds_lat"].values

        cell_area = spherical_polygon_area(lon_bnds, lat_bnds)

        area = xr.DataArray(
            cell_area,
            dims=("cell",),
            coords={"cell": ds_grid["cell"]},
            name="cell_area",
            attrs={
                "long_name": "Atmospheric grid-cell area",
                "units": "m2",
            },
        )

    print(
        f"  Grid cells: {area.sizes['cell']}, "
        f"total area = {float(area.sum()) / 1e14:.4f} x 10^14 m2"
    )

    # Earth's surface area is about 5.10e14 m2, so this is a useful check.

    # ------------------------------------------------------------------
    # Process each year
    # ------------------------------------------------------------------
    for year in range(year_min, year_max + 1):
        infile = data_dir / f"{run_name}_atm_cmip6_1m_{year}-{year}.nc"

        if not infile.exists():
            raise FileNotFoundError(f"Missing file: {infile}")

        print(f"  Year {year}")

        with xr.open_dataset(
            infile,
            decode_times=time_coder,
            chunks={"time_counter": 1},
        ) as ds:

            tas = ds["tas"]
            units = tas.attrs.get("units", units)

            # Weight monthly means according to the number of days
            # represented by each month.
            time_weights = tas["time_counter"].dt.days_in_month
            time_weights = time_weights / time_weights.sum()

            # Annual mean TAS at every atmospheric grid cell
            tas_annual = tas.weighted(time_weights).mean("time_counter")

            # Mask areas wherever TAS is missing
            area_masked = area.where(tas_annual.notnull())

            # Global area-weighted annual mean
            tas_mean = (
                (tas_annual * area_masked).sum("cell", skipna=True)
                / area_masked.sum("cell", skipna=True)
            )

            # Finish computation before closing file
            tas_mean = tas_mean.compute()

            annual_means.append(
                tas_mean.expand_dims(year=[year])
            )

    tas_ts = xr.concat(annual_means, dim="year")
    tas_ts.name = "tas"

    tas_ts.attrs.update({
        "long_name": "Annual global mean near-surface air temperature",
        "units": units,
        "description": (
            f"Annual global mean near-surface air temperature for run "
            f"{run_name}. Temperature is taken from tas. Monthly means "
            "are weighted by month length. The annual field is then "
            "area-weighted over the atmospheric grid using grid-cell "
            "areas calculated from bounds_lon and bounds_lat."
        ),
    })

    out_ds = tas_ts.to_dataset()
    out_ds["year"].attrs["long_name"] = "year"

    out_ds.to_netcdf(outfile)

    print(f"Saved to: {outfile}")

    return outfile


def compute_southern_ocean_tas_timeseries(
    run_name,
    year_min,
    year_max,
    lat_min=-70,
    lat_max=-58,
):
    data_dir = Path(f"/nobackup/users/linden/ece4/runs/{run_name}/oifs")
    outdir = Path.home() / "tas_output"
    outdir.mkdir(parents=True, exist_ok=True)

    outfile = outdir / (
        f"tas_58S_70S_{run_name}_{year_min}_{year_max}.nc"
    )

    time_coder = xr.coders.CFDatetimeCoder(use_cftime=True)
    annual_means = []
    units = ""

    grid_file = data_dir / f"{run_name}_atm_cmip6_1m_{year_min}-{year_min}.nc"

    with xr.open_dataset(grid_file, decode_times=False) as ds:
        area = xr.DataArray(
            spherical_polygon_area(
                ds["bounds_lon"].values,
                ds["bounds_lat"].values,
            ),
            dims="cell",
            coords={"cell": ds["cell"]},
        )

        lat = ds["bounds_lat"].mean(dim=ds["bounds_lat"].dims[-1])

        # Only 70°S to 58°S
        area = area.where((lat >= lat_min) & (lat <= lat_max))

    for year in range(year_min, year_max + 1):
        print(f"Processing {year}")

        infile = data_dir / f"{run_name}_atm_cmip6_1m_{year}-{year}.nc"

        with xr.open_dataset(
            infile,
            decode_times=time_coder,
            chunks={"time_counter": 1},
        ) as ds:

            tas = ds["tas"]
            units = tas.attrs.get("units", units)

            weights = tas.time_counter.dt.days_in_month
            tas_annual = tas.weighted(weights).mean("time_counter")

            area_masked = area.where(tas_annual.notnull())

            tas_mean = (
                (tas_annual * area_masked).sum("cell", skipna=True)
                / area_masked.sum("cell", skipna=True)
            ).compute()

            annual_means.append(tas_mean.expand_dims(year=[year]))

    tas_ts = xr.concat(annual_means, dim="year")
    tas_ts.name = "tas"

    tas_ts.attrs.update({
        "long_name": "Annual mean near-surface air temperature, 70°S–58°S",
        "units": units,
    })

    tas_ts.to_dataset().to_netcdf(outfile)

    print(f"Saved to: {outfile}")
    return outfile