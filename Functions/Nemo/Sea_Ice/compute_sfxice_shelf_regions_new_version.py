
from pathlib import Path
import numpy as np
import xarray as xr


def compute_sfxice_shelf_regions_new_version(
    run_name,
    year_min,
    year_max,
    data_root="/nobackup/users/linden/ece4/runs",
    domain_file="/nobackup/users/linden/ece4/inidata/domain_cfg.nc",
    mask_file="/usr/people/bikker/Masks/"
              "antarctic_shelf_regions_no_cavities_eORCA1_ISO.nc",
):
    """Annual ice-ocean salt flux per Antarctic shelf region (kg/s)."""

    data_dir = Path(data_root) / run_name / "nemo"
    out_dir = Path("/usr/people/bikker/si_conc_output")
    out_dir.mkdir(parents=True, exist_ok=True)

    outfile = out_dir / (
        f"sfxice_shelf_regions_annual_"
        f"{run_name}_{year_min}_{year_max}.nc"
    )

    results = []

    with xr.open_dataset(domain_file) as dom, \
         xr.open_dataset(mask_file) as masks:

        area = (dom["e1t"] * dom["e2t"]).squeeze(drop=True)
        regions = masks["shelf_regions_no_cavities"].squeeze(drop=True)

        region_ids = sorted(
            np.unique(regions.values[np.isfinite(regions.values)])
            .astype(int)
        )
        region_ids = [r for r in region_ids if r > 0]

        print(f"Processing {run_name}, regions: {region_ids}")

        for year in range(year_min, year_max + 1):

            file = data_dir / f"{run_name}_ice_1m_{year}-{year}.nc"

            if not file.exists():
                print(f"Skipping {year}: file missing")
                continue

            print(f"Processing {year}")

            with xr.open_dataset(file) as ds:

                area_y = area.assign_coords(y=ds.y, x=ds.x)
                regions_y = regions.assign_coords(y=ds.y, x=ds.x)

                sfx = ds["sfxice"]
                vfx = ds["vfxice"]

                weights = ds.time_counter.dt.days_in_month
                weights = weights / weights.sum()

                components = {
    # Complete signed salt flux
    "sfxice_net": sfx,

    # Negative component of salt flux
    "sfxice_negative": sfx.where(sfx < 0, 0),

    # Positive component of salt flux
    "sfxice_positive": sfx.where(sfx > 0, 0),

    # Salt flux during net sea-ice growth
    "sfxice_growth_vfx": sfx.where(vfx < 0, 0),

    # Salt flux during net sea-ice melting
    "sfxice_melt_vfx": sfx.where(vfx > 0, 0),
}

                region_results = []

                for rid in region_ids:

                    mask = regions_y == rid
                    fluxes = {}

                    for name, flux in components.items():

                        monthly = (
                            (flux * area_y)
                            .where(mask)
                            .sum(("y", "x"))
                        )

                        fluxes[name] = monthly.weighted(
                            weights
                        ).mean("time_counter")

                    region_results.append(
                        xr.Dataset(fluxes).expand_dims(region=[rid])
                    )

                yearly = xr.concat(
                    region_results, dim="region"
                ).expand_dims(year=[year])

                results.append(yearly.load())

    if not results:
        raise ValueError("No yearly results computed.")

    out = xr.concat(results, dim="year").sortby("year")

    for var in out.data_vars:
        out[var].attrs["units"] = "kg/s"

    out.attrs.update(
        run_name=run_name,
        year_min=year_min,
        year_max=year_max,
        mask_file=str(mask_file),
        description=(
            "Annual area-integrated ice-ocean salt flux "
            "per Antarctic shelf region, excluding cavities. "
            "Monthly means weighted by month length."
        ),
    )

    out["region"].attrs.update({
        "long_name": "Antarctic shelf region ID",
        "region_1": "EAIS",
        "region_2": "Ross Sea",
        "region_3": "Amundsen Sea",
        "region_4": "Weddell Sea",
        "region_5": "Antarctic Peninsula",
    })

    # Check decomposition: negative + positive = net
    xr.testing.assert_allclose(
        out["sfxice_net"],
        out["sfxice_negative"] + out["sfxice_positive"],
        rtol=1e-5,
        atol=1e-4,)

    out.to_netcdf(outfile)

    print(f"Saved to: {outfile}")
    return out
