
from pathlib import Path
import xarray as xr


def compute_thetao_300_1000m_map(
    run_name,
    year_min,
    year_max,
    data_root="/nobackup/users/linden/ece4/runs",
    out_file=None,
):
    """Compute a 2D, thickness-weighted mean thetao map over 300–1000 m."""

    data_dir = Path(data_root) / run_name / "nemo"

    if out_file is None:
        out_dir = Path.home() / "thetao_output"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / (
            f"thetao_300_1000m_2d_map_"
            f"{run_name}_{year_min}_{year_max}.nc"
        )

    yearly_maps, yearly_weights, processed_years = [], [], []

    for year in range(year_min, year_max + 1):
        file = data_dir / f"{run_name}_oce_1m_T_{year}-{year}.nc"

        if not file.exists():
            print(f"Skipping {year}: file missing")
            continue

        print(f"Processing {year}")

        with xr.open_dataset(file, use_cftime=True) as ds:
            temp = ds["thetao"]
            depth = temp["deptht"]
            month_weights = temp.time_counter.dt.days_in_month
            year_weight = month_weights.sum()

            temp_annual = temp.weighted(month_weights).mean("time_counter")
            e3t = ds["e3t"].isel(time_counter=0)
            mask = (depth >= 300) & (depth < 1000)

            temp_slice = temp_annual.where(mask)
            weights = e3t.where(mask).where(temp_slice.notnull())

            thetao_map = (
                (temp_slice * weights).sum("deptht", skipna=True)
                / weights.sum("deptht", skipna=True)
            )

            yearly_maps.append(thetao_map)
            yearly_weights.append(year_weight)
            processed_years.append(year)

    if not yearly_maps:
        raise ValueError("No yearly files were processed.")

    combined = xr.concat(
        yearly_maps,
        dim=xr.DataArray(processed_years, dims="year", name="year"),
    )

    year_weights = xr.concat(
        yearly_weights,
        dim=xr.DataArray(processed_years, dims="year", name="year"),
    )

    thetao_mean = combined.weighted(year_weights).mean("year")
    thetao_mean.name = "thetao_300_1000m"

    thetao_mean.attrs.update({
        "long_name": (
            f"Mean potential temperature averaged over 300–1000 m, "
            f"{year_min}–{year_max}"
        ),
        "units": temp.attrs.get("units", "degrees_C"),
        "depth_min": 300.0,
        "depth_max": 1000.0,
        "vertical_weighting": "e3t cell thickness",
    })

    out_ds = thetao_mean.to_dataset()

    out_ds.attrs.update({
        "run_name": run_name,
        "year_min": year_min,
        "year_max": year_max,
        "processed_years": ", ".join(map(str, processed_years)),
        "description": (
            f"2D map of ocean potential temperature for run {run_name}, "
            f"vertically averaged from 300 to 1000 m and temporally averaged "
            f"over {year_min}–{year_max}. Monthly means are weighted by month "
            "length. Vertical averaging uses e3t from the first timestep of "
            "each yearly file."
        ),
    })

    out_ds.to_netcdf(out_file)

    print(f"Saved to: {out_file}")
    return out_ds
