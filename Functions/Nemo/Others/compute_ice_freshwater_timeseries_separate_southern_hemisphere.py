from pathlib import Path
import xarray as xr


def compute_ice_freshwater_timeseries_separate_southern_hemisphere(
    run_name, year_min, year_max, lat_max=0
):
    """Annual area-integrated ice freshwater fluxes south of lat_max, in Gt/yr."""

    data = Path(f"/nobackup/users/linden/ece4/runs/{run_name}/nemo")
    domain = Path("/nobackup/users/linden/ece4/inidata/domain_cfg.nc")
    outdir = Path.home() / "ice_freshwater_output"
    outdir.mkdir(exist_ok=True)

    outfile = outdir / (
        f"ice_freshwater_components_{run_name}_{year_min}_{year_max}_"
        f"south_of_{abs(lat_max):g}.nc"
    )

    names = ["calving_cea", "Iceberg", "fwfisf"]
    totals = {name: [] for name in names}
    units = {}

    with xr.open_dataset(domain) as ds:
        area = (ds.e1t.squeeze() * ds.e2t.squeeze()).load()
        lat = ds.nav_lat.squeeze().load()
        area = area.where(lat <= lat_max)

    coder = xr.coders.CFDatetimeCoder(use_cftime=True)
    factor = 365.25 * 24 * 3600 * 1e-12

    for year in range(year_min, year_max + 1):
        infile = data / f"{run_name}_oce_1m_T_{year}-{year}.nc"
        if not infile.exists():
            raise FileNotFoundError(infile)

        print(f"Processing {year}")

        with xr.open_dataset(
            infile,
            decode_times=coder,
            chunks={"time_counter": 1},
        ) as ds:
            missing = set(names) - set(ds.data_vars)
            if missing:
                raise KeyError(f"Missing in {infile}: {sorted(missing)}")

            for name in names:
                flux = ds[name]
                units[name] = flux.attrs.get("units", "")

                days = flux.time_counter.dt.days_in_month
                annual = flux.weighted(days).mean("time_counter")

                total = (annual * area).sum(("y", "x"), skipna=True)

                totals[name].append(
                    (total * factor).compute().expand_dims(year=[year])
                )

    out = xr.Dataset({
        name: xr.concat(values, "year")
        for name, values in totals.items()
    })

    for name in names:
        out[name].attrs = {
            "long_name": f"Annual area-integrated {name} freshwater flux",
            "units": "Gt/yr",
            "source_units": units[name],
        }

    out["total"] = sum(out[name] for name in names)
    out["total"].attrs = {
        "long_name": "Total annual area-integrated ice freshwater flux",
        "units": "Gt/yr",
    }

    out.attrs.update({
        "run_name": run_name,
        "year_min": year_min,
        "year_max": year_max,
        "latitude_limit": lat_max,
        "description": (
            f"Fluxes integrated south of {lat_max} degrees latitude. "
            "Monthly fluxes are weighted by month length, integrated using "
            "e1t*e2t, and converted from kg/s to Gt/yr."
        ),
    })

    out.to_netcdf(outfile)
    print(f"Saved to: {outfile}")
    return outfile