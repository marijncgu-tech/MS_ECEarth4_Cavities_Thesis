from pathlib import Path
import xarray as xr


def compute_thetao_300_1000m_map_9_nov(
    run_name,
    year_min,
    year_max,
    data_root="/nobackup/users/linden/ece4/runs",
    out_file=None,
):
    """
    Compute thickness-weighted potential temperature maps over 300–1000 m.

    Saves:
      1. Long-term mean 2D temperature map.
      2. Individual annual 2D temperature maps for calculating
         interannual standard deviation later.
    """

    data_dir = Path(data_root) / run_name / "nemo"

    if out_file is None:
        out_dir = Path.home() / "thetao_output"
        out_dir.mkdir(parents=True, exist_ok=True)

        out_file = out_dir / (
            f"thetao_300_1000m_2d_map_"
            f"{run_name}_{year_min}_{year_max}.nc"
        )
    else:
        out_file = Path(out_file)
        out_file.parent.mkdir(parents=True, exist_ok=True)

    yearly_maps = []
    yearly_weights = []
    processed_years = []

    temperature_units = "degrees_C"
    temperature_standard_name = "sea_water_potential_temperature"

    for year in range(year_min, year_max + 1):

        file = data_dir / f"{run_name}_oce_1m_T_{year}-{year}.nc"

        if not file.exists():
            print(f"Skipping {year}: file missing")
            continue

        print(f"Processing {year}: {file.name}")

        with xr.open_dataset(file, use_cftime=True) as ds:

            if "thetao" not in ds:
                print(f"Skipping {year}: variable 'thetao' not found")
                continue

            if "e3t" not in ds:
                print(f"Skipping {year}: variable 'e3t' not found")
                continue

            temp = ds["thetao"]
            depth = temp["deptht"]

            temperature_units = temp.attrs.get(
                "units", "degrees_C"
            )
            temperature_standard_name = temp.attrs.get(
                "standard_name",
                "sea_water_potential_temperature",
            )

            # Weight monthly means by number of days
            month_weights = temp["time_counter"].dt.days_in_month
            year_weight = month_weights.sum()

            temp_annual = temp.weighted(month_weights).mean(
                "time_counter"
            )

            # Cell thickness from first monthly timestep
            e3t = ds["e3t"].isel(time_counter=0)

            # Select 300–1000 m
            depth_mask = (depth >= 300.0) & (depth < 1000.0)

            temp_slice = temp_annual.where(depth_mask)

            valid_weights = (
                e3t.where(depth_mask)
                .where(temp_slice.notnull())
            )

            weight_sum = valid_weights.sum(
                "deptht",
                skipna=True,
            )

            # Thickness-weighted annual 2D map
            thetao_map = (
                (temp_slice * valid_weights).sum(
                    "deptht",
                    skipna=True,
                )
                / weight_sum
            ).where(weight_sum > 0)

            # Keep annual maps for standard deviation calculation
            yearly_maps.append(thetao_map.load())
            yearly_weights.append(year_weight.load())
            processed_years.append(year)

    if not yearly_maps:
        raise ValueError("No yearly files were successfully processed.")

    # Create year dimension
    year_coordinate = xr.DataArray(
        processed_years,
        dims="year",
        name="year",
    )

    # Combine annual maps: (year, y, x)
    combined = xr.concat(
        yearly_maps,
        dim=year_coordinate,
    )

    year_weights = xr.concat(
        yearly_weights,
        dim=year_coordinate,
    )

    # Long-term mean potential temperature
    thetao_mean = combined.weighted(year_weights).mean("year")
    thetao_mean.name = "thetao_300_1000m"

    thetao_mean.attrs.update({
        "standard_name": temperature_standard_name,
        "long_name": (
            "Mean potential temperature averaged over 300–1000 m, "
            f"{year_min}–{year_max}"
        ),
        "units": temperature_units,
        "depth_min": 300.0,
        "depth_max": 1000.0,
        "vertical_weighting": "e3t cell thickness",
        "temporal_weighting": "monthly means weighted by days in month",
    })

    # NEW: Save individual annual temperature maps
    combined.name = "thetao_300_1000m_annual"

    combined.attrs.update({
        "standard_name": temperature_standard_name,
        "long_name": (
            "Annual mean potential temperature averaged over 300–1000 m"
        ),
        "units": temperature_units,
        "depth_min": 300.0,
        "depth_max": 1000.0,
        "vertical_weighting": "e3t cell thickness",
        "temporal_weighting": "monthly means weighted by days in month",
    })

    # NEW: Save both long-term mean and annual maps
    out_ds = xr.Dataset({
        "thetao_300_1000m": thetao_mean,
        "thetao_300_1000m_annual": combined,
    })

    out_ds.attrs.update({
        "run_name": run_name,
        "year_min": year_min,
        "year_max": year_max,
        "processed_years": ", ".join(map(str, processed_years)),
        "description": (
            f"2D potential temperature maps for run {run_name}, "
            "vertically averaged from 300 to 1000 m. Includes the "
            "long-term mean and individual annual maps. Monthly means "
            "are weighted by month length. Vertical averaging uses "
            "e3t from the first timestep of each yearly file."
        ),
    })

    # Compress both variables
    encoding = {
        "thetao_300_1000m": {
            "zlib": True,
            "complevel": 4,
            "dtype": "float32",
        },
        "thetao_300_1000m_annual": {
            "zlib": True,
            "complevel": 4,
            "dtype": "float32",
        },
    }

    out_ds.to_netcdf(
        out_file,
        encoding=encoding,
    )

    print(f"Processed years: {processed_years}")
    print(f"Saved to: {out_file}")

    return out_ds