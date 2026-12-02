import xarray as xr
from pathlib import Path

def compute_thetao_cavity_annual_means(run_name, year_min, year_max):
    data_dir = Path(f"/nobackup/users/linden/ece4/runs/{run_name}/nemo")
    domain_file = Path("/nobackup/users/linden/ece4/inidata/domain_cfg.nc")
    mask_file = Path("/usr/people/bikker/Masks/LARMIP_isfmlt_cav_regions_eORCA1_ISO.nc")

    outdir = Path.home() / "thetao_output"
    outdir.mkdir(parents=True, exist_ok=True)

    outfile = outdir / (
        f"thetao_cavity_annual_mean_"
        f"{run_name}_{year_min}_{year_max}_LARMIP_regions.nc"
    )

    time_coder = xr.coders.CFDatetimeCoder(use_cftime=True)

    ds_dom = xr.open_dataset(domain_file)
    ds_mask = xr.open_dataset(mask_file)

    area = ds_dom["e1t"].isel(time_counter=0) * ds_dom["e2t"].isel(time_counter=0)
    regions = ds_mask["regions"].where(ds_mask["regions"] > 0)

    region_ids = regions.values
    region_ids = sorted(set(region_ids[~xr.ufuncs.isnan(region_ids)].astype(int)))

    annual_means = []
    units = ""

    print(f"\nProcessing {run_name}: {year_min}-{year_max}")
    print(f"Regions: {region_ids}")

    for year in range(year_min, year_max + 1):
        infile = data_dir / f"{run_name}_oce_1m_T_{year}-{year}.nc"

        if not infile.exists():
            raise FileNotFoundError(f"Missing file: {infile}")

        print(f"  Year {year}")

        with xr.open_dataset(infile, decode_times=time_coder, chunks={"time_counter": 1}) as ds:
            thetao = ds["thetao"]
            units = thetao.attrs.get("units", units)

            e3t = ds["e3t"].isel(time_counter=0)
            volume = area.broadcast_like(e3t) * e3t

            month_weights = thetao["time_counter"].dt.days_in_month
            month_weights = month_weights / month_weights.sum()

            thetao_annual = thetao.weighted(month_weights).mean("time_counter")

            cavity_means = []

            for rid in region_ids:
                reg2d = regions == rid
                reg3d = reg2d.broadcast_like(thetao_annual)

                vol_reg = volume.where(reg3d & thetao_annual.notnull())

                mean_reg = (
                    (thetao_annual * vol_reg).sum(("deptht", "y", "x"), skipna=True)
                    / vol_reg.sum(("deptht", "y", "x"), skipna=True)
                )

                cavity_means.append(mean_reg.expand_dims(region=[rid]))

            thetao_regions = xr.concat(cavity_means, dim="region")
            thetao_regions = thetao_regions.compute()
            annual_means.append(thetao_regions.expand_dims(year=[year]))

    thetao_ts = xr.concat(annual_means, dim="year")
    thetao_ts.name = "thetao_cavity_mean"

    thetao_ts.attrs.update({
        "long_name": "Annual mean ocean potential temperature per LARMIP cavity region",
        "units": units,
        "description": (
            f"Annual mean ocean potential temperature per LARMIP cavity region for run {run_name}. "
            "Monthly means are weighted by month length. The annual 3D temperature field is "
            "volume-weighted using e1t*e2t*e3t inside each 2D cavity region mask. "
            "e3t from each year's first timestep is used."
        ),
    })

    out_ds = thetao_ts.to_dataset()
    out_ds["year"].attrs["long_name"] = "year"
    out_ds["region"].attrs.update({
        "long_name": "LARMIP cavity region ID",
        "description": "Region IDs from LARMIP_isfmlt_cav_regions_eORCA1_ISO.nc",
    })

    out_ds.to_netcdf(outfile)

    ds_dom.close()
    ds_mask.close()

    print(f"Saved to: {outfile}")
    return outfile