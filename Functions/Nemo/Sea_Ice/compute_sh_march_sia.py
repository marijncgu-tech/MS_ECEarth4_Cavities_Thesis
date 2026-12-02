from pathlib import Path
import xarray as xr


def compute_sh_march_sia(
    run_name,
    year_min,
    year_max,
    data_root="/nobackup/users/linden/ece4/runs",
    domain_file="/nobackup/users/linden/ece4/inidata/domain_cfg.nc",
    out_file=None,
):
    """
    Compute March Southern Hemisphere sea ice area
    from NEMO output, processing one year at a time.

    Returns
    -------
    xarray.DataArray
        March SH sea ice area indexed by year
    """

    data_dir = Path(data_root) / run_name / "nemo"
    domain_file = Path(domain_file)

    # default output location
    if out_file is None:
        out_dir = Path("/usr/people/bikker/si_conc_output")
        out_dir.mkdir(parents=True, exist_ok=True)

        out_file = (
            out_dir /
            f"sia_sh_march_{run_name}_{year_min}_{year_max}_20th_May.nc"
        )

    results = []

    with xr.open_dataset(domain_file) as ds_dom:

        area = (
            ds_dom["e1t"] * ds_dom["e2t"]
        ).squeeze()

        for year in range(year_min, year_max + 1):

            ice_file = (
                data_dir /
                f"{run_name}_ice_1m_{year}-{year}.nc"
            )

            if not ice_file.exists():
                print(f"Skipping {year}: file missing")
                continue

            print(f"Processing {year}")

            with xr.open_dataset(ice_file) as ds:

                area_y = area.assign_coords(
                    y=ds.y,
                    x=ds.x
                )

                sia = (
                    (ds["siconc"] * area_y)
                    .where(ds["nav_lat"] < 0)
                    .sum(("y", "x"))
                    .where(
                        lambda x:
                        x.time_counter.dt.month == 3,
                        drop=True
                    )
                    .mean()
                    / 1e12
                )

                results.append(
                    sia.assign_coords(year=year)
                )

    if not results:
        raise ValueError(
            "No yearly results were computed."
        )

    out = xr.concat(
        results,
        dim="year"
    ).rename("sia_sh_march")

    out.attrs.update(
        units="million km2",
        long_name="March Southern Hemisphere sea ice area",
        run_name=run_name,
        year_min=year_min,
        year_max=year_max,
        domain_file=str(domain_file),
    )

    out.to_dataset().to_netcdf(out_file)

    print(f"Saved NetCDF file to: {out_file}")

    return out