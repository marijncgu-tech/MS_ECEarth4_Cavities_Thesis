import xarray as xr
from pathlib import Path


def compute_southern_ocean_sst_timeseries(run_name, year_min, year_max):
    data_dir = Path(f"/nobackup/users/linden/ece4/runs/{run_name}/nemo")
    domain_file = Path("/nobackup/users/linden/ece4/inidata/domain_cfg.nc")

    outdir = Path.home() / "tos_output"
    outdir.mkdir(parents=True, exist_ok=True)

    outfile = outdir / (
        f"tos_sst_southern_ocean_60S_"
        f"{run_name}_{year_min}_{year_max}.nc"
    )

    time_coder = xr.coders.CFDatetimeCoder(use_cftime=True)

    ds_dom = xr.open_dataset(domain_file)
    area = ds_dom["e1t"].isel(time_counter=0) * ds_dom["e2t"].isel(time_counter=0)

    annual_means = []
    units = ""

    print(f"\nProcessing Southern Ocean SST {run_name}: {year_min}-{year_max}")

    for year in range(year_min, year_max + 1):
        infile = data_dir / f"{run_name}_oce_1m_T_{year}-{year}.nc"

        if not infile.exists():
            raise FileNotFoundError(f"Missing file: {infile}")

        print(f"  Year {year}")

        with xr.open_dataset(
            infile,
            decode_times=time_coder,
            chunks={"time_counter": 1},
        ) as ds:
            sst = ds["tos"]
            units = sst.attrs.get("units", units)

            area_so = area.where(ds["nav_lat"] <= -60)

            weights = sst["time_counter"].dt.days_in_month
            weights = weights / weights.sum()

            sst_annual = sst.weighted(weights).mean("time_counter")

            area_masked = area_so.where(sst_annual.notnull())

            sst_mean = (
                (sst_annual * area_masked).sum(("y", "x"), skipna=True)
                / area_masked.sum(("y", "x"), skipna=True)
            )

            # Finish this year's Dask calculation before closing the file
            sst_mean = sst_mean.compute()

            annual_means.append(sst_mean.expand_dims(year=[year]))

    sst_ts = xr.concat(annual_means, dim="year")
    sst_ts.name = "tos_sst_southern_ocean_60S"

    sst_ts.attrs.update({
        "long_name": "Annual Southern Ocean mean sea surface temperature south of 60S",
        "units": units,
        "description": (
            f"Annual Southern Ocean mean sea surface temperature south of 60S "
            f"for run {run_name}. SST is taken from tos. "
            "Monthly means are weighted by month length. "
            "The annual 2D SST field is area-weighted using e1t*e2t. "
            "Only grid cells with nav_lat <= -60 are included."
        ),
    })

    out_ds = sst_ts.to_dataset()
    out_ds["year"].attrs["long_name"] = "year"

    out_ds.to_netcdf(outfile)

    ds_dom.close()

    print(f"Saved to: {outfile}")
    return outfile