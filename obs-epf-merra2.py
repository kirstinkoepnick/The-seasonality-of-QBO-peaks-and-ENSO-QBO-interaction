import numpy as np
import xarray as xr
from pathlib import Path
import pandas as pd
import sys

# ---------------- settings ----------------
merra2_dir = Path("/glade/campaign/univ/uhar0025/kkoepnick/merra2_daily")

year = int(sys.argv[1])
start = f"{year}-01-01"
end   = f"{year}-12-31"

# ---------------- helpers ----------------
def norm_time(ds):
    if "valid_time" in ds.coords and "time" not in ds.coords:
        ds = ds.rename({"valid_time": "time"})
    return ds

def wrap_lon(ds):
    if "longitude" in ds.coords:
        lon_name = "longitude"
    elif "lon" in ds.coords:
        lon_name = "lon"
    else:
        raise KeyError(f"No longitude coordinate found. Coords: {list(ds.coords)}")

    if float(ds[lon_name].max()) <= 180:
        ds = ds.assign_coords({lon_name: ds[lon_name] % 360}).sortby(lon_name)

    return ds

def get_merra2_files(year):
    files = sorted((merra2_dir / f"{year}").glob("MERRA2_*.inst3_3d_asm_Np.*.SUB.nc"))
    return [str(f) for f in files]

def preprocess_merra2(ds):
    ds = norm_time(ds)

    # Standardize names before subsetting.
    rename = {}
    if "lev" in ds.dims:
        rename["lev"] = "level"
    if "lat" in ds.dims:
        rename["lat"] = "latitude"
    if "lon" in ds.dims:
        rename["lon"] = "longitude"
    ds = ds.rename(rename)

    ds = wrap_lon(ds)
    ds = ds.sel(latitude=slice(-10, 10))

    return ds[["U", "V", "OMEGA", "T"]]

def load_merra2_all():
    files = get_merra2_files(year)

    print(f"loading MERRA-2 {year}: {len(files)} files")
    if not files:
        raise FileNotFoundError(f"No MERRA-2 files found in {merra2_dir / str(year)}")

    ds = xr.open_mfdataset(
        files,
        engine="h5netcdf",
        combine="by_coords",
        preprocess=preprocess_merra2,
        chunks={
            "time": 8,
            "level": -1,
            "latitude": -1,
            "longitude": 120,
        },
        parallel=False,
        data_vars="minimal",
        coords="minimal",
        compat="override",
    )

    ds = ds.sel(time=slice(start, end))
    ds = ds.sortby("level")
    # MERRA-2 lev is in hPa, same as ERA5/JRA-55 after renaming.
    print("levels:", ds.level.values)
    print("dims:", ds.dims)

    # Optional: daily mean first, to match your ERA5/JRA workflow.
    # If you prefer monthly from 3-hourly, delete these two lines.
    ds = ds.resample(time="1D").mean()

    return ds.chunk({"time": 365, "level": -1, "latitude": -1, "longitude": 120})

# ---------------- EP flux ----------------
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

# ---------------- run ----------------
print("loading variables...")
ds_merra2 = load_merra2_all()

u_merra2 = ds_merra2["U"]
v_merra2 = ds_merra2["V"]
w_merra2 = ds_merra2["OMEGA"]
t_merra2 = ds_merra2["T"]

# Compute daily wave covariances and derivatives before monthly averaging.
# ------------------------------------------------------------
# Calculate both native-grid and eight-level EP flux diagnostics
# ------------------------------------------------------------
CMIP8_HPA = [10., 50., 100., 250., 500., 700., 850., 1000.]

native_fields = (u_merra2, v_merra2, w_merra2, t_merra2)

# The MERRA-2 "level" coordinate is in hPa here.
# Select levels before calculating theta, Fphi, Fz, or divergence.
coarse_fields = tuple(da.sel(level=CMIP8_HPA) for da in native_fields)

print("Native MERRA-2 levels (hPa):", t_merra2.level.values, flush=True)
print("Eight-level calculation (hPa):",
      coarse_fields[3].level.values, flush=True)

runs = [("8-level", coarse_fields, Path("/glade/derecho/scratch/kkoepnick/merra2_daily_8lev")),
        ("native", native_fields, Path("/glade/derecho/scratch/kkoepnick/merra2_daily"))]

for grid_name, fields, output_dir in runs:
    output_dir.mkdir(parents=True, exist_ok=True)

    daily_path = output_dir / f"MERRA2_EPflux_daily_{year}.nc"
    monthly_path = output_dir / f"MERRA2_EPflux_monthly_{year}.nc"

    if daily_path.exists() and monthly_path.exists():
        print(f"{grid_name}: both outputs already exist for {year}; skipping", flush=True)
        continue

    print(f"Calculating MERRA-2 EP flux and full divergence on the {grid_name} grid...", flush=True)
    daily = compute_epf_tem(*fields, lon_dim="longitude", lat_dim="latitude", p_dim="level")
    daily.attrs["frequency"] = "daily means from MERRA2 input"
    daily.attrs["pressure_grid"] = grid_name

    print(f"Computing {grid_name} daily diagnostics...", flush=True)
    daily = daily.load()

    daily.to_netcdf(daily_path)
    print(f"saved: {daily_path}", flush=True)

    monthly = daily.resample(time="MS").mean(keep_attrs=True)
    monthly.attrs["frequency"] = ("monthly means of daily MERRA2 diagnostics")
    monthly.to_netcdf(monthly_path)
    print(f"saved: {monthly_path}", flush=True)

    del daily, monthly

print("done :)", flush=True)