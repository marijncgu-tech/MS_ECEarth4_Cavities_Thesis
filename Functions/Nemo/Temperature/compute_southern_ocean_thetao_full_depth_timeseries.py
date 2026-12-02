import xarray as xr
from pathlib import Path

def compute_southern_ocean_thetao_full_depth_timeseries(run_name, year_min, year_max):
    data_dir = Path(f"/nobackup/users/linden/ece4/runs/{run_name}/nemo")
    domain_file = Path("/nobackup/users/linden/ece4/inidata/domain_cfg.nc")

    outdir = Path.home() / "thetao_output"
    outdir.mkdir(parents=True, exist_ok=True)

    outfile = outdir / (
        f"thetao_full_depth_southern_ocean_60S_"
        f"{run_name}_{year_min}_{year_max}_e3t_static.nc"
    )

    time_coder = xr.coders.CFDatetimeCoder(use_cftime=True)

    ds_dom = xr.open_dataset(domain_file)
    area = ds_dom["e1t"].isel(time_counter=0) * ds_dom["e2t"].isel(time_counter=0)

    annual_means = []
    units = ""

    print(f"\nProcessing Southern Ocean {run_name}: {year_min}-{year_max}")

    for year in range(year_min, year_max + 1):
        infile = data_dir / f"{run_name}_oce_1m_T_{year}-{year}.nc"

        if not infile.exists():
            raise FileNotFoundError(f"Missing file: {infile}")

        print(f"  Year {year}")

        with xr.open_dataset(infile, decode_times=time_coder, chunks={"time_counter": 1}) as ds:
            thetao = ds["thetao"]
            units = thetao.attrs.get("units", units)

            e3t = ds["e3t"].isel(time_counter=0)
            lat = ds["nav_lat"]
            southern_ocean_mask = lat <= -60

            volume = area.broadcast_like(e3t) * e3t
            volume = volume.where(southern_ocean_mask)

            weights = thetao["time_counter"].dt.days_in_month
            weights = weights / weights.sum()

            thetao_annual = thetao.weighted(weights).mean("time_counter")
            volume_masked = volume.where(thetao_annual.notnull())

            thetao_mean = (
                (thetao_annual * volume_masked).sum(("deptht", "y", "x"), skipna=True)
                / volume_masked.sum(("deptht", "y", "x"), skipna=True)
            )

            thetao_mean = thetao_mean.compute()
            annual_means.append(thetao_mean.expand_dims(year=[year]))

    thetao_ts = xr.concat(annual_means, dim="year")
    thetao_ts.name = "thetao_full_depth_southern_ocean_60S"

    thetao_ts.attrs.update({
        "long_name": "Annual full-depth Southern Ocean mean potential temperature south of 60S",
        "units": units,
        "description": (
            f"Annual full-depth Southern Ocean mean potential temperature south of 60S "
            f"for run {run_name}. Monthly means are weighted by month length. "
            "The 3D annual temperature field is volume-weighted using e1t*e2t*e3t. "
            "Only grid cells with nav_lat <= -60 are included. "
            "e3t from each year's first timestep is used."
        ),
    })

    out_ds = thetao_ts.to_dataset()
    out_ds["year"].attrs["long_name"] = "year"
    out_ds.to_netcdf(outfile)

    ds_dom.close()

    print(f"Saved to: {outfile}")
    return outfile