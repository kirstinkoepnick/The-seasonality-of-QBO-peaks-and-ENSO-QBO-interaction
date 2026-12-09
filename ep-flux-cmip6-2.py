#!/usr/bin/env python3
import os
import glob
import argparse
import warnings
import hashlib
import json
import numpy as np
import xarray as xr
from xarray.conventions import SerializationWarning

# -----------------------
# constants
a = 6_371_000.0
Omega = 7.292115e-5
Rd = 287.05
Cp = 1004.0
P0 = 100000.0
H = 7000.0  # scale height for log-pressure height z* = -H ln(p/P0)

CHUNKS = {"time": 90}

# -----------------------
# silence serialization warnings about multiple fill values
warnings.filterwarnings("ignore", category=SerializationWarning, message="variable 'va' has multiple fill values")
warnings.filterwarnings("ignore", category=SerializationWarning, message="variable 'ta' has multiple fill values")
warnings.filterwarnings("ignore", category=SerializationWarning, message="variable 'wap' has multiple fill values")
warnings.filterwarnings("ignore", category=SerializationWarning, message="variable 'ua' has multiple fill values")


def open_var(pattern, vname):
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No files matched pattern: {pattern}")

    ds = xr.open_mfdataset(
        files,
        combine="by_coords",
        decode_times=True,
        use_cftime=True,
        chunks=CHUNKS,
        parallel=False,
        engine="netcdf4",
    )

    # normalize lon to 0..360
    if "lon" in ds.coords:
        if (ds.lon.min() < 0).item():
            ds = ds.assign_coords(lon=(ds.lon % 360)).sortby("lon")

    return ds[vname]

def subset_lat_lon(da, lat_min=None, lat_max=None, lon_min=None, lon_max=None):
    if lat_min is not None and lat_max is not None:
        da = da.sortby("lat").sel(lat=slice(lat_min, lat_max))
    if lon_min is not None and lon_max is not None:
        da = da.sel(lon=slice(lon_min, lon_max))
    return da


def compute_Fz_latmean_TEM_from_cmip6(ua, va, wap, ta):
    """
    Calculate daily TEM EP flux and resolved-wave forcing in
    spherical, log-pressure coordinates.

    Inputs have dimensions (time, plev, lat, lon).
    Assumes plev is in Pa and wap is in Pa/s.

    Returns an xr.Dataset with dimensions (time, plev):
      Fz_latmean                 vertical EP flux, kg/s^2
      EPF_divergence_latmean     full EP flux divergence, kg/m/s^2

    All outputs are cosine-weighted means over 5°S–5°N.
    """

    # Match horizontal grids before calculating zonal means.
    def on_temperature_grid(field):
        # Interpolation is expensive; most CMIP variables already share a grid.
        if np.array_equal(field.lat.values, ta.lat.values) and np.array_equal(field.lon.values, ta.lon.values):
            return field
        return field.interp(lat=ta.lat, lon=ta.lon)

    ua = on_temperature_grid(ua)
    va = on_temperature_grid(va)
    om = on_temperature_grid(wap)

    ua, va, om, ta = xr.align(ua, va, om, ta, join="inner")

    # Pressure must be ordered for vertical derivatives.
    ua = ua.sortby("plev")
    va = va.sortby("plev")
    om = om.sortby("plev")
    ta = ta.sortby("plev")

    p = ta.plev
    lat = ta.lat

    if p.size < 3:
        raise ValueError("At least three pressure levels are needed.")
    if lat.size < 3:
        raise ValueError("At least three latitudes are needed.")

    phi = xr.DataArray(np.deg2rad(lat.values), dims=("lat",), coords={"lat": lat})
    cosphi = np.cos(phi)
    f = 2.0 * Omega * np.sin(phi)

    # z* increases upward; p increases downward.
    zstar = -H * np.log(p / P0)
    dz_dp = zstar.differentiate("plev")
    dphi_dlat = phi.differentiate("lat")

    theta = ta * (P0 / p) ** (Rd / Cp)

    ubar = ua.mean("lon")
    thbar = theta.mean("lon")
    Tbar = ta.mean("lon")

    up = ua - ubar
    vp = va - va.mean("lon")
    thp = theta - thbar

    vpthp_bar = (vp * thp).mean("lon")
    upvp_bar = (up * vp).mean("lon")

    # Keep the density convention used in your original Fz code.
    rho0 = p / (Rd * Tbar)

    thbar_z = thbar.differentiate("plev") / dz_dp
    thbar_z = thbar_z.where(np.abs(thbar_z) > 1e-10)
    ubar_z = ubar.differentiate("plev") / dz_dp

    # Convert omega (Pa/s) to velocity in log-pressure height (m/s).
    zdot = -H * om / p
    zdotp = zdot - zdot.mean("lon")
    zdotup_bar = (zdotp * up).mean("lon")

    # f - [1/(a cos(phi))] d[ubar cos(phi)]/dphi
    d_ubarcos_dphi = ((ubar * cosphi).differentiate("lat") / dphi_dlat)
    bracket = f - d_ubarcos_dphi / (a * cosphi)

    heat_flux_ratio = vpthp_bar / thbar_z

    # Both EP flux components retain latitude at this stage.
    Fphi = rho0 * a * cosphi * (ubar_z * heat_flux_ratio - upvp_bar)
    Fz = rho0 * a * cosphi * (bracket * heat_flux_ratio - zdotup_bar)

    # Full divergence: div(F) = [1/(a cos(phi))] d[Fphi cos(phi)]/dphi + dFz/dz*
    div_merid = ((Fphi * cosphi).differentiate("lat") / dphi_dlat / (a * cosphi))
    div_vert = Fz.differentiate("plev") / dz_dp

    # Full EP flux divergence: meridional + vertical terms
    EPFD = div_merid + div_vert

    weights = cosphi.sel(lat=slice(-5, 5))

    def tropical_mean(field):
        core = field.sel(lat=slice(-5, 5))
        if core.sizes["lat"] == 0:
            raise ValueError("No latitude points within 5°S–5°N.")
        return core.weighted(weights).mean("lat")

    result = xr.Dataset({"Fz_latmean": tropical_mean(Fz), "EPF_divergence_latmean": tropical_mean(EPFD),})

    result["Fz_latmean"].attrs.update({"long_name": "Vertical TEM EP flux, 5S-5N mean", "units": "kg s-2"})
    result["EPF_divergence_latmean"].attrs.update({"long_name": "Full TEM EP flux divergence, 5S-5N mean", "units": "kg m-1 s-2",})

    return result


# -----------------------
# file patterns by model
flux_patterns_daily = {
    "CESM2-WACCM": {
        "ua":  "/glade/collections/cmip/CMIP6/CMIP/NCAR/CESM2-WACCM/piControl/r1i1p1f1/day/ua/gn/v20190320/*.nc",
        "wap": "/glade/collections/cmip/CMIP6/CMIP/NCAR/CESM2-WACCM/piControl/r1i1p1f1/day/wap/gn/v20190320/*.nc",
        "va":  "/glade/collections/cmip/CMIP6/CMIP/NCAR/CESM2-WACCM/piControl/r1i1p1f1/day/va/gn/v20190320/*.nc",
        "ta":  "/glade/collections/cmip/CMIP6/CMIP/NCAR/CESM2-WACCM/piControl/r1i1p1f1/day/ta/gn/v20190320/*.nc",
    },
    "CNRM-CM6-1": {
        "ua":  "/glade/campaign/univ/uhar0025/kkoepnick/cmip6/CNRM-CM6-1/ua/day/*.nc",
        "wap": "/glade/campaign/univ/uhar0025/kkoepnick/cmip6/CNRM-CM6-1/wap/day/*.nc",
        "va":  "/glade/campaign/univ/uhar0025/kkoepnick/cmip6/CNRM-CM6-1/va/day/*.nc",
        "ta":  "/glade/campaign/univ/uhar0025/kkoepnick/cmip6/CNRM-CM6-1/ta/day/*.nc",
    },
    "CNRM-ESM2-1": {
        "ua":  "/glade/campaign/univ/uhar0025/kkoepnick/cmip6/CNRM-ESM2-1/ua/day/*.nc",
        "wap": "/glade/campaign/univ/uhar0025/kkoepnick/cmip6/CNRM-ESM2-1/wap/day/*.nc",
        "va":  "/glade/campaign/univ/uhar0025/kkoepnick/cmip6/CNRM-ESM2-1/va/day/*.nc",
        "ta":  "/glade/campaign/univ/uhar0025/kkoepnick/cmip6/CNRM-ESM2-1/ta/day/*.nc",
    },
    "EC-Earth3": {
        "ua":  "/glade/campaign/univ/uhar0025/kkoepnick/cmip6/EC-Earth3/ua/day/*.nc",
        "wap": "/glade/campaign/univ/uhar0025/kkoepnick/cmip6/EC-Earth3/wap/day/*.nc",
        "va":  "/glade/campaign/univ/uhar0025/kkoepnick/cmip6/EC-Earth3/va/day/*.nc",
        "ta":  "/glade/campaign/univ/uhar0025/kkoepnick/cmip6/EC-Earth3/ta/day/*.nc",
    },
    "GFDL-ESM4": {
        "ua":  "/glade/campaign/univ/uhar0025/kkoepnick/cmip6/GFDL-ESM4/ua/Eday/*.nc",
        "wap": "/glade/campaign/univ/uhar0025/kkoepnick/cmip6/GFDL-ESM4/wap/day/*.nc",  
        "va":  "/glade/campaign/univ/uhar0025/kkoepnick/cmip6/GFDL-ESM4/va/Eday/*.nc",
        "ta":  "/glade/campaign/univ/uhar0025/kkoepnick/cmip6/GFDL-ESM4/ta/Eday/*.nc",
    },
    "IPSL-CM6A-LR": {
        "ua":  "/glade/campaign/univ/uhar0025/kkoepnick/cmip6/IPSL-CM6A-LR/ua/day/*.nc",
        "wap": "/glade/campaign/univ/uhar0025/kkoepnick/cmip6/IPSL-CM6A-LR/wap/day/*.nc",
        "va":  "/glade/campaign/univ/uhar0025/kkoepnick/cmip6/IPSL-CM6A-LR/va/day/*.nc",
        "ta":  "/glade/campaign/univ/uhar0025/kkoepnick/cmip6/IPSL-CM6A-LR/ta/day/*.nc",
    },
    "MIROC6": {
        "ua":  "/glade/campaign/univ/uhar0025/kkoepnick/cmip6/MIROC6/ua/day/*.nc",
        "wap": "/glade/campaign/univ/uhar0025/kkoepnick/cmip6/MIROC6/wap/day/*.nc",
        "va":  "/glade/campaign/univ/uhar0025/kkoepnick/cmip6/MIROC6/va/day/*.nc",
        "ta":  "/glade/campaign/univ/uhar0025/kkoepnick/cmip6/MIROC6/ta/day/*.nc",
    },
    "MPI-ESM1-2-HR": {
        "ua":  "/glade/campaign/univ/uhar0025/kkoepnick/cmip6/MPI-ESM1-2-HR/ua/day/*.nc",
        "wap": "/glade/campaign/univ/uhar0025/kkoepnick/cmip6/MPI-ESM1-2-HR/wap/day/*.nc",
        "va":  "/glade/campaign/univ/uhar0025/kkoepnick/cmip6/MPI-ESM1-2-HR/va/day/*.nc",
        "ta":  "/glade/campaign/univ/uhar0025/kkoepnick/cmip6/MPI-ESM1-2-HR/ta/day/*.nc",
    },
    "MRI-ESM2-0": {
        "ua":  "/glade/campaign/univ/uhar0025/kkoepnick/cmip6/MRI-ESM2-0/ua/day/*.nc",
        "wap": "/glade/campaign/univ/uhar0025/kkoepnick/cmip6/MRI-ESM2-0/wap/day/*.nc",
        "va":  "/glade/campaign/univ/uhar0025/kkoepnick/cmip6/MRI-ESM2-0/va/day/*.nc",
        "ta":  "/glade/campaign/univ/uhar0025/kkoepnick/cmip6/MRI-ESM2-0/ta/day/*.nc",
    },
}

def check_daily_time(da, label):
    dates = np.asarray(da.time.values)
    if len(dates) < 2:
        raise ValueError(f"{label}: fewer than two daily records")

    missing = 0
    gaps = []

    for i in range(len(dates) - 1):
        delta = dates[i + 1] - dates[i]
        days = (float(delta / np.timedelta64(1, "D")) if isinstance(delta, np.timedelta64) else delta.total_seconds() / 86400)

        if days <= 0:
            raise ValueError(
                f"{label}: duplicate or out-of-order dates: "
                f"{dates[i]} → {dates[i + 1]}"
            )
        if not np.isclose(days, 1.0):
            missing += round(days) - 1
            gaps.append(f"{dates[i]} → {dates[i + 1]}")

    print(f"{label}: {len(dates)} records, {dates[0]} to {dates[-1]}; {missing} missing days in {len(gaps)} gaps")
    if gaps:
        print(f"  First gaps: {gaps[:5]}")

    return dates


def day_keys(da, label):
    dates = np.asarray(da.time.values)
    keys = [(int(d.year), int(d.month), int(d.day)) for d in dates]
    if len(set(keys)) != len(keys):
        raise ValueError(f"{label}: more than one record on the same calendar day")
    return keys


def run_one_model(model_name, lat_min, lat_max, lon_min, lon_max, out_dir, block_days=90):
    if model_name not in flux_patterns_daily:
        raise KeyError(f"Unknown model: {model_name}")

    paths = flux_patterns_daily[model_name]
    print(f"[{model_name}] opening variables...")

    variables = {name: open_var(paths[name], name) for name in ("ua", "va", "wap", "ta")}

    for name, da in variables.items():
        check_daily_time(da, f"{model_name} {name}")

    # Match calendar dates, including files whose daily timestamps use different hours.
    keys = {name: day_keys(da, f"{model_name} {name}") for name, da in variables.items()}
    positions = {name: {day: i for i, day in enumerate(days)} for name, days in keys.items()}
    common = [day for day in keys["ua"] if all(day in positions[name] for name in ("va", "wap", "ta"))]
    if not common:
        raise ValueError(f"{model_name}: no dates shared by all four variables")

    print(f"[{model_name}] {len(common)} shared days, {common[0]} to {common[-1]}")
    for name, da in variables.items():
        print(f"  {name}: {da.sizes['time'] - len(common)} records outside the shared dates")

    shared_time = variables["ua"].isel(time=[positions["ua"][day] for day in common]).time
    variables = {
        name: subset_lat_lon(
            da.isel(time=[positions[name][day] for day in common]).assign_coords(time=shared_time),
            lat_min, lat_max, lon_min, lon_max,
        )
        for name, da in variables.items()
    }
    if model_name == "GFDL-ESM4":
        variables = {
            name: da.chunk({"plev": -1, "lat": -1})
            for name, da in variables.items()
        }

    # A distinct checkpoint directory prevents mixing blocks from different inputs,
    # settings, or script versions on a later run.
    source = {
        name: [(path, os.stat(path).st_size, os.stat(path).st_mtime_ns)
               for path in sorted(glob.glob(paths[name]))]
        for name in variables
    }
    with open(__file__, "rb") as script_file:
        script_hash = hashlib.sha256(script_file.read()).hexdigest()
    signature = hashlib.sha256(json.dumps({
        "source": source, "region": [lat_min, lat_max, lon_min, lon_max],
        "block_days": block_days, "script": script_hash,
    }, sort_keys=True).encode()).hexdigest()[:16]
    os.makedirs(out_dir, exist_ok=True)
    parts_dir = os.path.join(out_dir, f".{model_name}_EPflux_parts_{signature}")
    os.makedirs(parts_dir, exist_ok=True)

    # Each completed block is written atomically and can be reused after walltime.
    output_names = ("Fz_latmean", "EPF_divergence_latmean")
    part_paths = []

    for start in range(0, len(common), block_days):
        stop = min(start + block_days, len(common))
        part_path = os.path.join(parts_dir, f"part_{start:08d}_{stop:08d}.nc")
        part_paths.append(part_path)
        if os.path.exists(part_path):
            with xr.open_dataset(part_path, use_cftime=True) as saved:
                expected = np.asarray(shared_time.isel(time=slice(start, stop)).values)
                if not all(name in saved for name in output_names) or not np.array_equal(saved.time.values, expected):
                    raise ValueError(f"Checkpoint does not match expected dates/variables: {part_path}")
            print(f"[{model_name}] reused {stop}/{len(common)} days", flush=True)
            continue

        block = compute_Fz_latmean_TEM_from_cmip6(*(variables[name].isel(time=slice(start, stop)) for name in ("ua", "va", "wap", "ta"))).compute()

        for name in output_names:
            valid_day = np.asarray(block[name].notnull().any("plev").values)
            if not valid_day.all():
                bad_dates = block.time.values[~valid_day]
                raise ValueError(f"{model_name}: {name} entirely missing on dates {bad_dates[:5]}")

        temp_path = part_path + ".tmp"
        block.to_netcdf(temp_path)
        os.replace(temp_path, part_path)
        print(f"[{model_name}] saved {stop}/{len(common)} days", flush=True)

    # Only the small time/pressure output is gathered for the final file.
    pieces = []
    for part_path in part_paths:
        with xr.open_dataset(part_path, use_cftime=True) as saved:
            pieces.append(saved.load())
    result = xr.concat(pieces, dim="time")
    out_path = os.path.join(out_dir, f"{model_name}_EPflux_daily.nc")
    print(f"[{model_name}] saving to: {out_path}")
    temp_path = out_path + ".tmp"
    result.to_netcdf(temp_path)
    os.replace(temp_path, out_path)
    print(f"[{model_name}] done.")


def main():
    parser = argparse.ArgumentParser(description="Compute daily TEM EP-flux vertical component Fz_latmean and divergence and save to NetCDF.")
    parser.add_argument("model", help=f"Model name. Options: {', '.join(flux_patterns_daily.keys())}")
    parser.add_argument("--lat-min", type=float, default=-10.0)
    parser.add_argument("--lat-max", type=float, default=10.0)
    parser.add_argument("--lon-min", type=float, default=0.0)
    parser.add_argument("--lon-max", type=float, default=360.0)
    parser.add_argument("--out-dir", type=str, default=".", help="Output directory")
    parser.add_argument("--block-days", type=int, default=90, help="Days per resumable block (default: 90)")
    args = parser.parse_args()
    if args.block_days < 1:
        parser.error("--block-days must be positive")

    run_one_model(
        model_name=args.model,
        lat_min=args.lat_min,
        lat_max=args.lat_max,
        lon_min=args.lon_min,
        lon_max=args.lon_max,
        out_dir=args.out_dir,
        block_days=args.block_days,
    )


if __name__ == "__main__":
    main()
