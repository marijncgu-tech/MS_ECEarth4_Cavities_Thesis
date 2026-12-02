
import xarray as xr
from pathlib import Path
import numpy as np


def compute_so_shelf_annual_means(run_name, year_min, year_max):

    data_dir = Path(f"/nobackup/users/linden/ece4/runs/{run_name}/nemo")
    domain_file = Path("/nobackup/users/linden/ece4/inidata/domain_cfg.nc")

    regions_file = Path(
        "/usr/people/bikker/Masks/"
        "mask_1000m_isobath_loc_non_loc_eORCA1_ISO.nc"
    )

    shelf_file = Path(
        "/usr/people/bikker/Masks/"
        "antarctic_shelf_no_cavities_NEMO_curvilinear.nc"
    )

    outdir = Path.home() / "salinity_output"
    outdir.mkdir(parents=True, exist_ok=True)

    outfile = outdir / (
        f"so_shelf_annual_mean_"
        f"{run_name}_{year_min}_{year_max}_regions.nc"
    )

    time_coder = xr.coders.CFDatetimeCoder(use_cftime=True)

    # --------------------------------------------------
    # Static grid + masks
    # --------------------------------------------------

    ds_dom = xr.open_dataset(domain_file)
    ds_reg = xr.open_dataset(regions_file)
    ds_shelf = xr.open_dataset(shelf_file)

    area = (
        ds_dom["e1t"].isel(time_counter=0)
        * ds_dom["e2t"].isel(time_counter=0)
    )

    regions = ds_reg["regions"].isel(time_counter=0)

    shelf_no_cavities = ds_shelf["antarctic_shelf_no_cavities"]

    # Keep region IDs only on the continental shelf
    # and outside ice-shelf cavities
    regions_shelf = regions.where(shelf_no_cavities)

    # Exclude region 0 (background / non-region)
    regions_shelf = regions_shelf.where(regions_shelf > 0)

    vals = regions_shelf.values
    region_ids = sorted(
        np.unique(vals[np.isfinite(vals)]).astype(int)
    )

    print(f"\nProcessing {run_name}: {year_min}-{year_max}")
    print(f"Shelf regions: {region_ids}")

    annual_means = []
    units = ""

    # --------------------------------------------------
    # Loop over years
    # --------------------------------------------------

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

            # Salinity instead of potential temperature
            so = ds["so"]
            units = so.attrs.get("units", units)

            # Vertical thickness
            e3t = ds["e3t"].isel(time_counter=0)

            # 3-D cell volume
            volume = area * e3t

            # ------------------------------------------
            # Annual mean salinity
            # weighted by number of days per month
            # ------------------------------------------

            month_weights = so["time_counter"].dt.days_in_month
            month_weights = month_weights / month_weights.sum()

            so_annual = (
                so
                .weighted(month_weights)
                .mean("time_counter")
            )

            # ------------------------------------------
            # Regional shelf means
            # ------------------------------------------

            shelf_means = []

            for rid in region_ids:

                reg2d = regions_shelf == rid
                reg3d = reg2d.broadcast_like(so_annual)

                valid = reg3d & so_annual.notnull()

                vol_reg = volume.where(valid)

                mean_reg = (
                    (so_annual * vol_reg)
                    .sum(("deptht", "y", "x"), skipna=True)
                    / vol_reg.sum(
                        ("deptht", "y", "x"),
                        skipna=True,
                    )
                )

                shelf_means.append(
                    mean_reg.expand_dims(region=[rid])
                )

            so_regions = xr.concat(
                shelf_means,
                dim="region",
            ).compute()

            annual_means.append(
                so_regions.expand_dims(year=[year])
            )

    # --------------------------------------------------
    # Combine all years
    # --------------------------------------------------

    so_ts = xr.concat(
        annual_means,
        dim="year",
    )

    so_ts.name = "so_shelf_mean"

    so_ts.attrs.update({
        "long_name":
            "Annual mean ocean salinity "
            "per Antarctic continental shelf region",

        "units": units,

        "description": (
            f"Annual mean ocean salinity for run "
            f"{run_name}, calculated separately for each regional "
            "sector of the Antarctic continental shelf. "
            "Ice-shelf cavities are excluded. Monthly means are "
            "weighted by month length. The resulting annual 3-D "
            "salinity field is volume-weighted using "
            "e1t*e2t*e3t."
        ),
    })

    # --------------------------------------------------
    # Save
    # --------------------------------------------------

    out_ds = so_ts.to_dataset()

    out_ds["year"].attrs["long_name"] = "year"

    out_ds["region"].attrs.update({
        "long_name": "Antarctic continental shelf region ID",
        "description": (
            "Region IDs from "
            "mask_1000m_isobath_loc_non_loc_eORCA1_ISO.nc, "
            "restricted to antarctic_shelf_no_cavities."
        ),
    })

    out_ds.to_netcdf(outfile)

    ds_dom.close()
    ds_reg.close()
    ds_shelf.close()

    print(f"\nSaved to: {outfile}")

    return outfile