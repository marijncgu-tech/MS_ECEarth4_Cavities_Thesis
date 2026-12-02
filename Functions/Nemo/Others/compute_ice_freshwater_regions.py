
from pathlib import Path
import numpy as np
import xarray as xr


def compute_ice_freshwater_regions(
    run_name,
    year_min,
    year_max,
    data_root="/nobackup/users/linden/ece4/runs",
    domain_file="/nobackup/users/linden/ece4/inidata/domain_cfg.nc",
    shelf_mask="/usr/people/bikker/Masks/"
               "antarctic_shelf_regions_no_cavities_eORCA1_ISO.nc",
    cavity_mask="/usr/people/bikker/Masks/"
                "LARMIP_isfmlt_cav_regions_eORCA1_ISO.nc",
):
    """Annual ice freshwater fluxes per Antarctic region (Gt/yr)."""

    data_dir = Path(data_root) / run_name / "nemo"
    outdir = Path("/usr/people/bikker/ice_freshwater_output")
    outdir.mkdir(parents=True, exist_ok=True)

    outfile = outdir / (
        f"ice_freshwater_regions_{run_name}_"
        f"{year_min}_{year_max}.nc"
    )

    names = ["calving_cea", "Iceberg", "fwfisf"]
    factor = 365.25 * 24 * 3600 * 1e-12
    results = []

    with xr.open_dataset(domain_file) as dom, \
         xr.open_dataset(shelf_mask) as sm, \
         xr.open_dataset(cavity_mask) as cm:

        area = (dom.e1t * dom.e2t).squeeze(drop=True)

        shelf = sm["shelf_regions_no_cavities"].squeeze(drop=True)
        cavity = cm["regions"].squeeze(drop=True)

        region_ids = [1, 2, 3, 4, 5]

        # Check that both masks use the expected regions
        for mask, name in [(shelf, "shelf"), (cavity, "cavity")]:
            available = set(
                np.unique(mask.values[np.isfinite(mask.values)])
                .astype(int)
            )
            missing = set(region_ids) - available
            if missing:
                raise ValueError(
                    f"Missing regions in {name} mask: {sorted(missing)}"
                )

        for year in range(year_min, year_max + 1):

            file = data_dir / f"{run_name}_oce_1m_T_{year}-{year}.nc"

            if not file.exists():
                raise FileNotFoundError(file)

            print(f"Processing {run_name}: {year}")

            with xr.open_dataset(file) as ds:

                area_y = area.assign_coords(y=ds.y, x=ds.x)
                shelf_y = shelf.assign_coords(y=ds.y, x=ds.x)
                cavity_y = cavity.assign_coords(y=ds.y, x=ds.x)

                days = ds.time_counter.dt.days_in_month

                region_results = []

                for rid in region_ids:

                    fluxes = {}

                    for name in names:

                        # Choose mask for each freshwater source
                        mask = (
                            cavity_y == rid
                            if name == "fwfisf"
                            else shelf_y == rid
                        )

                        # Monthly regional freshwater flux (kg/s)
                        monthly = (
                            (ds[name] * area_y)
                            .where(mask)
                            .sum(("y", "x"))
                        )

                        # Annual mean converted to Gt/yr
                        fluxes[name] = (
                            monthly.weighted(days)
                            .mean("time_counter")
                            * factor
                        )

                    fluxes["total"] = sum(fluxes.values())

                    region_results.append(
                        xr.Dataset(fluxes).expand_dims(region=[rid])
                    )

                yearly = xr.concat(
                    region_results, dim="region"
                ).expand_dims(year=[year])

                results.append(yearly.load())

    out = xr.concat(results, dim="year").sortby("year")

    for name in out.data_vars:
        out[name].attrs["units"] = "Gt/yr"

    out.attrs.update(
        run_name=run_name,
        year_min=year_min,
        year_max=year_max,
        description=(
            "Annual freshwater fluxes per Antarctic region. "
            "Ice-shelf melt integrated over cavity masks; "
            "icebergs and calving over open-ocean shelf masks. "
            "Monthly fluxes weighted by month length."
        ),
    )

    out["region"].attrs.update({
        "region_1": "EAIS",
        "region_2": "Ross Sea",
        "region_3": "Amundsen Sea",
        "region_4": "Weddell Sea",
        "region_5": "Antarctic Peninsula",
    })

    out.to_netcdf(outfile)

    print(f"Saved to: {outfile}")
    return out
