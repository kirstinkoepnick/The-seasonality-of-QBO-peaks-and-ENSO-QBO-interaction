import numpy as np
import xarray as xr 
import matplotlib.pyplot as plt
import glob
from pathlib import Path
from scipy.signal import welch
from scipy.signal import butter, filtfilt, find_peaks
import pandas as pd
from pathlib import Path
import pandas as pd
import os
import sys
# --- helpers ---------------------------------------------------
def norm_time(ds):
    if 'valid_time' in ds.coords and 'time' not in ds.coords:
        ds = ds.rename({'valid_time': 'time'})
    return ds

def wrap_lon(ds):
    """
    Wrap longitude to 0–360 regardless of whether the coord is named
    'lon' or 'longitude'.
    """
    if "longitude" in ds.coords:
        lon_name = "longitude"
    elif "lon" in ds.coords:
        lon_name = "lon"
    else:
        raise KeyError(f"No longitude coordinate found. Coords: {list(ds.coords)}")

    if float(ds[lon_name].max()) <= 180:
        ds = ds.assign_coords({lon_name: ds[lon_name] % 360}).sortby(lon_name)

    return ds

jra_dir = Path("/glade/campaign/collections/rda/data/d628000/anl_p125")

year = int(sys.argv[1])

start = f"{year}-01-01"
end   = f"{year}-12-31"

cache_dir = Path("/glade/derecho/scratch/kkoepnick/eccodes_cache")
cache_dir.mkdir(parents=True, exist_ok=True)
os.environ["ECCODES_CACHE_DIR"] = str(cache_dir)
os.environ["ECCODES_CACHE"] = "1"

def get_jra_files(code, short_name):
    return [
        str(p)
        for y in range(pd.to_datetime(start).year, pd.to_datetime(end).year + 1)
        for p in sorted((jra_dir / f"{y}").glob(f"anl_p125.{code}_{short_name}.*"))
    ]

def load_jra55_daily(code, short_name, varname):
    files = get_jra_files(code, short_name)

    print(f"loading {short_name}: {len(files)} files")
    if not files:
        raise FileNotFoundError(f"No files found for {code}_{short_name}")

    ds = xr.open_mfdataset(
        files,
        engine="cfgrib",
        combine="by_coords",
        backend_kwargs={
            "filter_by_keys": {"typeOfLevel": "isobaricInhPa"},
            "indexpath": "",
        },
        chunks={"time": 120},
        parallel=False,
    )

    ds = wrap_lon(norm_time(ds))

    lev_name = "isobaricInhPa"
    if lev_name not in ds.coords:
        raise KeyError(f"Expected pressure coord '{lev_name}' not found. Coords: {list(ds.coords)}")

    da = ds[varname].sel(latitude=slice(10, -10), time=slice(start, end),)

    da = da.resample(time="1D").mean()

    # rename to match your existing EP flux function
    da = da.rename({
        "isobaricInhPa": "level",
    })

    return da.chunk({"time": 365})
print("loading variables...")
u_jra55 = load_jra55_daily("033", "ugrd", "u")
v_jra55 = load_jra55_daily("034", "vgrd", "v")
w_jra55 = load_jra55_daily("039", "vvel", "w")
t_jra55 = load_jra55_daily("011", "tmp",  "t")

def compute_epf_tem(u, v, omega, T, lon_dim="longitude", lat_dim="latitude", p_dim="level"):
    """Daily TEM Fz and full divergence, matching ep-flux-cmip6-2.py."""
    a = 6_371_000.0
    Omega = 7.292115e-5
    Rd = 287.05
    Cp = 1004.0
    P0 = 100000.0
    H = 7000.0

    # Reanalysis pressure coordinates are normally hPa; use Pa as in CMIP.
    p = u[p_dim]
    p_pa = p * 100.0 if float(p.max()) < 2000 else p
    u = u.assign_coords({p_dim: p_pa})
    v = v.assign_coords({p_dim: p_pa})
    omega = omega.assign_coords({p_dim: p_pa})
    T = T.assign_coords({p_dim: p_pa})
    u, v, omega, T = xr.align(u, v, omega, T, join="inner")

    u = u.sortby(p_dim)
    v = v.sortby(p_dim)
    omega = omega.sortby(p_dim)
    T = T.sortby(p_dim)
    u = u.sortby(lat_dim)
    v = v.sortby(lat_dim)
    omega = omega.sortby(lat_dim)
    T = T.sortby(lat_dim)

    p = T[p_dim]
    lat = T[lat_dim]
    if p.size < 3 or lat.size < 3:
        raise ValueError("EP flux divergence requires at least three pressure levels and latitudes")

    phi = xr.DataArray(np.deg2rad(lat.values), dims=(lat_dim,), coords={lat_dim: lat})
    cosphi = np.cos(phi)
    f = 2.0 * Omega * np.sin(phi)
    zstar = -H * np.log(p / P0)
    dz_dp = zstar.differentiate(p_dim)
    dphi_dlat = phi.differentiate(lat_dim)

    theta = T * (P0 / p) ** (Rd / Cp)
    ubar = u.mean(lon_dim)
    thbar = theta.mean(lon_dim)
    Tbar = T.mean(lon_dim)

    up = u - ubar
    vp = v - v.mean(lon_dim)
    thp = theta - thbar
    vpthp_bar = (vp * thp).mean(lon_dim)
    upvp_bar = (up * vp).mean(lon_dim)

    rho0 = p / (Rd * Tbar)
    thbar_z = thbar.differentiate(p_dim) / dz_dp
    thbar_z = thbar_z.where(np.abs(thbar_z) > 1e-10)
    ubar_z = ubar.differentiate(p_dim) / dz_dp

    # omega = dp/dt; zdot = d[-H ln(p/P0)]/dt.
    zdot = -H * omega / p
    zdotp = zdot - zdot.mean(lon_dim)
    zdotup_bar = (zdotp * up).mean(lon_dim)

    d_ubarcos_dphi = (ubar * cosphi).differentiate(lat_dim) / dphi_dlat
    bracket = f - d_ubarcos_dphi / (a * cosphi)
    heat_flux_ratio = vpthp_bar / thbar_z

    Fphi = rho0 * a * cosphi * (ubar_z * heat_flux_ratio - upvp_bar)
    Fz = rho0 * a * cosphi * (bracket * heat_flux_ratio - zdotup_bar)

    div_merid = (Fphi * cosphi).differentiate(lat_dim) / dphi_dlat / (a * cosphi)
    div_vert = Fz.differentiate(p_dim) / dz_dp
    epfd = div_merid + div_vert

    # Differentiate over the wider latitude domain first, then average 5S-5N.
    weights = cosphi.sel({lat_dim: slice(-5, 5)})
    if weights.sizes[lat_dim] == 0:
        raise ValueError("No reanalysis latitude points in 5S-5N")

    def tropical_mean(field):
        return field.sel({lat_dim: slice(-5, 5)}).weighted(weights).mean(lat_dim)

    result = xr.Dataset({
        "Fz_latmean": tropical_mean(Fz),
        "EPF_divergence_latmean": tropical_mean(epfd),
    }).rename({p_dim: "plev"})
    result["plev"].attrs["units"] = "Pa"
    result["Fz_latmean"].attrs.update({
        "long_name": "Vertical TEM EP flux, 5S-5N mean", "units": "kg s-2"
    })
    result["EPF_divergence_latmean"].attrs.update({
        "long_name": "Full TEM EP flux divergence, 5S-5N mean",
        "units": "kg m-1 s-2",
    })
    return result

# Compute daily wave covariances and derivatives before monthly averaging.
# ------------------------------------------------------------
# Calculate both native-grid and eight-level EP flux diagnostics
# ------------------------------------------------------------
CMIP8_HPA = [10., 50., 100., 250., 500., 700., 850., 1000.]

native_fields = (u_jra55, v_jra55, w_jra55, t_jra55)

# JRA-55's "level" coordinate is in hPa here. Require exact levels.
coarse_fields = tuple(da.sel(level=CMIP8_HPA) for da in native_fields)

print("Native JRA-55 levels (hPa):", t_jra55.level.values, flush=True)
print("Eight-level calculation (hPa):",
      coarse_fields[3].level.values, flush=True)

runs = [("8-level", coarse_fields, Path("/glade/derecho/scratch/kkoepnick/jra55_daily_8lev")),
        ("native", native_fields, Path("/glade/derecho/scratch/kkoepnick/jra55_daily"))]

for grid_name, fields, output_dir in runs:
    output_dir.mkdir(parents=True, exist_ok=True)

    daily_path = output_dir / f"JRA55_EPflux_daily_{year}.nc"
    monthly_path = output_dir / f"JRA55_EPflux_monthly_{year}.nc"

    if daily_path.exists() and monthly_path.exists():
        print(f"{grid_name}: both outputs already exist for {year}; skipping", flush=True)
        continue

    print(f"Calculating JRA-55 EP flux and full divergence on the {grid_name} grid...", flush=True)
    daily = compute_epf_tem(*fields, lon_dim="longitude", lat_dim="latitude", p_dim="level")
    daily.attrs["frequency"] = "daily means from JRA55 input"
    daily.attrs["pressure_grid"] = grid_name

    print(f"Computing {grid_name} daily diagnostics...", flush=True)
    daily = daily.load()

    daily.to_netcdf(daily_path)
    print(f"saved: {daily_path}", flush=True)

    monthly = daily.resample(time="MS").mean(keep_attrs=True)
    monthly.attrs["frequency"] = ("monthly means of daily JRA55 diagnostics")
    monthly.to_netcdf(monthly_path)
    print(f"saved: {monthly_path}", flush=True)

    del daily, monthly

print("done :)", flush=True)
