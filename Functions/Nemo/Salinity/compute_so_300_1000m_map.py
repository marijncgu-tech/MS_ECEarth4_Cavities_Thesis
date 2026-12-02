from pathlib import Path
import xarray as xr


def compute_so_300_1000m_map(
    run_name,
    year_min,
    year_max,
    data_root="/nobackup/users/linden/ece4/runs",
    out_file=None,
):
    """Compute a 2D, thickness-weighted mean salinity map over 300–1000 m."""

    data_dir = Path(data_root) / run_name / "nemo"

    if out_file is None:
        out_dir = Path.home() / "salinity_output"
        out_dir.mkdir(parents=True, exist_ok=True)

        out_file = out_dir / (
            f"so_300_1000m_2d_map_"
            f"{run_name}_{year_min}_{year_max}.nc"
        )
    else:
        out_file = Path(out_file)
        out_file.parent.mkdir(parents=True, exist_ok=True)

    yearly_maps = []
    yearly_weights = []
    processed_years = []

    salinity_units = "1e-3"
    salinity_standard_name = "sea_water_absolute_salinity"

    for year in range(year_min, year_max + 1):
        file = data_dir / f"{run_name}_oce_1m_T_{year}-{year}.nc"

        if not file.exists():
            print(f"Skipping {year}: file missing")
            continue

        print(f"Processing {year}: {file.name}")

        with xr.open_dataset(file, use_cftime=True) as ds:
            if "so" not in ds:
                print(f"Skipping {year}: variable 'so' not found")
                continue

            if "e3t" not in ds:
                print(f"Skipping {year}: variable 'e3t' not found")
                continue

            salinity = ds["so"]
            depth = ds["deptht"]

            salinity_units = salinity.attrs.get("units", "1e-3")
            salinity_standard_name = salinity.attrs.get(
                "standard_name",
                "sea_water_absolute_salinity",
            )

            # Weight monthly means by the number of days in each month.
            month_weights = salinity["time_counter"].dt.days_in_month
            year_weight = month_weights.sum()

            salinity_annual = salinity.weighted(month_weights).mean(
                "time_counter"
            )

            # Use the cell thickness from the first monthly timestep.
            e3t = ds["e3t"].isel(time_counter=0)

            depth_mask = (depth >= 300.0) & (depth < 1000.0)

            salinity_slice = salinity_annual.where(depth_mask)

            valid_weights = (
                e3t.where(depth_mask)
                .where(salinity_slice.notnull())
            )

            weight_sum = valid_weights.sum(
                "deptht",
                skipna=True,
            )

            salinity_map = (
                (salinity_slice * valid_weights).sum(
                    "deptht",
                    skipna=True,
                )
                / weight_sum
            ).where(weight_sum > 0)

            # Load before closing the yearly NetCDF file.
            yearly_maps.append(salinity_map.load())
            yearly_weights.append(year_weight.load())
            processed_years.append(year)

    if not yearly_maps:
        raise ValueError("No yearly files were successfully processed.")

    year_coordinate = xr.DataArray(
        processed_years,
        dims="year",
        name="year",
    )

    combined = xr.concat(
        yearly_maps,
        dim=year_coordinate,
    )

    year_weights = xr.concat(
        yearly_weights,
        dim=year_coordinate,
    )

    so_mean = combined.weighted(year_weights).mean("year")
    so_mean.name = "so_300_1000m"

    so_mean.attrs.update({
        "standard_name": salinity_standard_name,
        "long_name": (
            "Mean salinity averaged over 300–1000 m, "
            f"{year_min}–{year_max}"
        ),
        "units": salinity_units,
        "depth_min": 300.0,
        "depth_max": 1000.0,
        "vertical_weighting": "e3t cell thickness",
        "temporal_weighting": "monthly means weighted by days in month",
    })

    out_ds = so_mean.to_dataset()

    out_ds.attrs.update({
        "run_name": run_name,
        "year_min": year_min,
        "year_max": year_max,
        "processed_years": ", ".join(map(str, processed_years)),
        "description": (
            f"2D map of ocean salinity for run {run_name}, vertically "
            "averaged from 300 to 1000 m and temporally averaged over "
            f"{year_min}–{year_max}. Monthly means are weighted by month "
            "length. Vertical averaging uses e3t from the first timestep "
            "of each yearly file."
        ),
    })

    encoding = {
        "so_300_1000m": {
            "zlib": True,
            "complevel": 4,
            "dtype": "float32",
        }
    }

    out_ds.to_netcdf(
        out_file,
        encoding=encoding,
    )

    print(f"Processed years: {processed_years}")
    print(f"Saved to: {out_file}")

    return out_ds