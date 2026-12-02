
from pathlib import Path
import gc

import xarray as xr


def compute_thetao_full_period_mean_3d_yearly(
    run_name,
    year_min,
    year_max,
    data_root="/nobackup/users/linden/ece4/runs",
    output_dir=None,
):
    """
    Compute a month-length-weighted 3D mean potential temperature.

    The function works safely for single-year calls such as
    year_min=1850, year_max=1850, while retaining support for
    multi-year periods.
    """

    data_dir = Path(data_root) / run_name / "nemo"

    if output_dir is None:
        outdir = Path.home() / "thetao_output"
    else:
        outdir = Path(output_dir)

    outdir.mkdir(parents=True, exist_ok=True)

    outfile = outdir / (
        f"thetao_full_period_mean_3d_"
        f"{run_name}_{year_min}_{year_max}.nc"
    )

    if outfile.exists():
        print(f"Skipping {year_min}-{year_max}: output already exists")
        return outfile

    time_coder = xr.coders.CFDatetimeCoder(use_cftime=True)

    yearly_means = []
    yearly_weights = []
    processed_years = []
    units = "degrees_C"

    print(f"\nProcessing {run_name}: {year_min}-{year_max}")

    for year in range(year_min, year_max + 1):
        infile = data_dir / f"{run_name}_oce_1m_T_{year}-{year}.nc"

        if not infile.exists():
            print(f"  Skipping {year}: missing {infile}")
            continue

        print(f"  Year {year}")

        try:
            with xr.open_dataset(
                infile,
                decode_times=time_coder,
                chunks={"time_counter": 1},
            ) as ds:
                if "thetao" not in ds:
                    print(f"  Skipping {year}: 'thetao' is missing")
                    continue

                thetao = ds["thetao"]
                units = thetao.attrs.get("units", units)

                month_weights = (
                    thetao["time_counter"]
                    .dt.days_in_month
                    .astype("float64")
                )

                year_days = float(month_weights.sum().compute())

                # Compute before closing the input dataset.
                thetao_year = (
                    thetao
                    .weighted(month_weights)
                    .mean("time_counter")
                    .compute()
                )

            yearly_means.append(thetao_year)
            yearly_weights.append(year_days)
            processed_years.append(year)

        except Exception as error:
            print(
                f"  Failed for {year}: "
                f"{type(error).__name__}: {error}"
            )
            gc.collect()
            continue

    if not yearly_means:
        raise ValueError(
            f"No yearly files were successfully processed for "
            f"{run_name}, {year_min}-{year_max}."
        )

    if len(yearly_means) == 1:
        thetao_mean = yearly_means[0]

    else:
        thetao_all = xr.concat(
            yearly_means,
            dim=xr.DataArray(
                processed_years,
                dims="year",
                name="year",
            ),
        )

        weights = xr.DataArray(
            yearly_weights,
            dims="year",
            coords={"year": processed_years},
        )

        thetao_mean = (
            thetao_all
            .weighted(weights)
            .mean("year")
            .compute()
        )

        del thetao_all, weights

    thetao_mean.name = "thetao_full_period_mean"

    thetao_mean.attrs.update({
        "long_name": "Mean ocean potential temperature",
        "units": units,
        "description": (
            f"Mean ocean potential temperature for run {run_name}, "
            f"covering {year_min}-{year_max}. Monthly means are "
            "weighted by month length. Output retains the depth, "
            "y, and x dimensions for cross-section plotting."
        ),
    })

    out_ds = thetao_mean.to_dataset()

    out_ds.attrs.update({
        "run_name": run_name,
        "year_min": year_min,
        "year_max": year_max,
        "processed_years": ", ".join(
            map(str, processed_years)
        ),
    })

    encoding = {
        "thetao_full_period_mean": {
            "zlib": True,
            "complevel": 4,
            "dtype": "float32",
        }
    }

    out_ds.to_netcdf(
        outfile,
        encoding=encoding,
    )

    out_ds.close()

    del out_ds, thetao_mean
    del yearly_means, yearly_weights
    gc.collect()

    print(f"Saved to: {outfile}")
    return outfile

