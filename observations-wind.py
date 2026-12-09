#!/usr/bin/env python
# coding: utf-8

# In[1]:


from pathlib import Path
import argparse
import os
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, find_peaks


# In[2]:


parser = argparse.ArgumentParser(description="Process observed QBO winds at a chosen pressure level")
parser.add_argument("--plev-hpa", type=float, default=50,
                    help="Pressure level in hPa (default: 50)")
args = parser.parse_args()

START, END = "1980-01-01", "2022-12-31"
PLEV_HPA = args.plev_hpa
LAT_BAND = 10
PEAK_DISTANCE = 15      # months
SIGMA_THRESH = 1.0
CHUNKS = {"time": 120}


# In[3]:


def norm_time(ds):
    if "valid_time" in ds.coords and "time" not in ds.coords:
        return ds.rename({"valid_time": "time"})
    return ds


def global_tropical_mean(da, lat_name, lon_name):
    """Global longitude mean and cosine-weighted latitude mean."""
    tropical = da.sortby(lat_name).sel({lat_name: slice(-LAT_BAND, LAT_BAND)})
    if tropical.sizes[lat_name] == 0:
        raise ValueError(f"Empty latitude band for {lat_name}")
    zonal = tropical.mean(lon_name, skipna=True)
    weights = np.cos(np.deg2rad(zonal[lat_name]))
    index = zonal.weighted(weights).mean(lat_name)
    print(f"  latitude range: {float(tropical[lat_name].min()):g} to {float(tropical[lat_name].max()):g} degrees")
    return index


def deseasonalize_detrend(da):
    clim = da.groupby("time.month").mean("time")
    anom = da.groupby("time.month") - clim
    fit = anom.polyfit(dim="time", deg=1)
    trend = xr.polyval(anom.time, fit.polyfit_coefficients)
    return (anom - trend).astype("float32")


def check_monthly(da, name):
    """Check that the index has one valid point for every month of 1980–2022."""
    if da.dims != ("time",):
        raise ValueError(f"{name}: expected only time, got {da.dims}")
    months = pd.PeriodIndex(pd.to_datetime(da.time.values), freq="M")
    expected = pd.period_range("1980-01", "2022-12", freq="M")
    if not months.equals(expected):
        missing = expected.difference(months)
        extra = months.difference(expected)
        raise ValueError(f"{name}: month coverage mismatch; missing={list(missing)}, extra={list(extra)}")
    if not bool(da.notnull().all().compute()):
        raise ValueError(f"{name}: missing wind values remain in the index")
    print(f"{name}: {da.sizes['time']} monthly values, {months[0]} through {months[-1]}")


def bandpass_filter_1d_numpy(da, fs=1.0, low_per=36, high_per=12, order=3):
    """Match the CMIP script: Butterworth b/a and filtfilt with padlen=0."""
    low_cut = (1.0 / low_per) / (0.5 * fs)
    high_cut = (1.0 / high_per) / (0.5 * fs)
    b, a = butter(order, [low_cut, high_cut], btype="band")
    arr = da.load().values.astype("float32")
    filtered = filtfilt(b, a, arr, axis=0, padlen=0)
    return xr.DataArray(filtered, coords=da.coords, dims=da.dims, name=da.name)


def three_month_composite(ts1d):
    return ts1d.rolling(time=3, center=True, min_periods=3).mean().dropna("time")


def seasonal_counts_from_series(ts1d, peak_distance=15, sigma_thresh=1.0):
    """Same peak convention, 3-month mean, and threshold as CMIP code."""
    comp = three_month_composite(ts1d.astype("float32"))
    y = comp.values
    height = sigma_thresh * np.nanstd(y)
    east, _ = find_peaks(-y, distance=peak_distance, height=height)
    west, _ = find_peaks(y, distance=peak_distance, height=height)
    east_months = comp.time.dt.month.values[east]
    west_months = comp.time.dt.month.values[west]
    east_counts = np.bincount(east_months - 1, minlength=12)
    west_counts = np.bincount(west_months - 1, minlength=12)
    return {"three_month": comp,
            "qboe_times": comp.time.isel(time=east),
            "qbow_times": comp.time.isel(time=west),
            "qboe_counts": east_counts,
            "qbow_counts": west_counts,
            "threshold_ms": height}


# # ERA5

# In[4]:


era5_dir = Path("/glade/campaign/collections/rda/data/d633001/e5.moda.an.pl")
era5_files = sorted(str(p) for y in range(1980, 2023)
                    for p in (era5_dir / str(y)).glob("*128_131_u*.nc"))
if not era5_files:
    raise FileNotFoundError(f"No ERA5 U files in {era5_dir}")

era5_ds = norm_time(xr.open_mfdataset(era5_files, combine="by_coords", chunks=CHUNKS))
era5_u = era5_ds["U"].sel(time=slice(START, END))
era5_at_level = era5_u.sel(level=PLEV_HPA, method="nearest")
print("ERA5 selected level (hPa):", era5_at_level.level.item())
era5_raw = global_tropical_mean(era5_at_level, "latitude", "longitude")
era5_raw = era5_raw.resample(time="MS").mean()
check_monthly(era5_raw, "ERA5")
era5_detrended = deseasonalize_detrend(era5_raw).load()
era5_ds.close()


# # JRA-55

# In[5]:


jra55_dir = Path("/glade/campaign/collections/rda/data/d628000/anl_p125")
jra55_files = sorted(str(p) for y in range(1980, 2023)
                     for p in (jra55_dir / str(y)).glob("anl_p125.033_ugrd.*"))
if not jra55_files:
    raise FileNotFoundError(f"No JRA-55 U files in {jra55_dir}")

cache_dir = Path("/glade/derecho/scratch/kkoepnick/eccodes_cache")
cache_dir.mkdir(parents=True, exist_ok=True)
os.environ["ECCODES_CACHE_DIR"] = str(cache_dir)
os.environ["ECCODES_CACHE"] = "1"

jra55_ds = xr.open_mfdataset(jra55_files, engine="cfgrib", combine="by_coords", 
                             backend_kwargs={"filter_by_keys": {"typeOfLevel": "isobaricInhPa"}, "indexpath": ""})
jra55_ds = norm_time(jra55_ds)
lev_name = "isobaricInhPa"
if lev_name not in jra55_ds.coords:
    raise KeyError(f"JRA-55 pressure coordinate absent: {list(jra55_ds.coords)}")
jra55_u = jra55_ds["u"].sel(time=slice(START, END))
jra55_at_level = jra55_u.sel({lev_name: PLEV_HPA}, method="nearest")
print("JRA-55 selected level (hPa):", jra55_at_level[lev_name].item())
jra55_raw = global_tropical_mean(jra55_at_level, "latitude", "longitude")
jra55_raw = jra55_raw.resample(time="MS").mean()
check_monthly(jra55_raw, "JRA-55")
jra55_detrended = deseasonalize_detrend(jra55_raw).load()
jra55_ds.close()


# # MERRA-2

# In[6]:


merra2_dir = Path("/glade/campaign/univ/uhar0025/kkoepnick/merra2")
merra2_files = sorted(str(p) for y in range(1980, 2023)
                      for p in (merra2_dir / str(y)).glob("MERRA2_*.instM_3d_asm_Np.*.nc4"))
if not merra2_files:
    raise FileNotFoundError(f"No MERRA-2 U files in {merra2_dir}")

merra2_ds = norm_time(xr.open_mfdataset(merra2_files, combine="by_coords", chunks=CHUNKS))
lat_name = next((v for v in ("lat", "latitude") if v in merra2_ds.coords), None)
lon_name = next((v for v in ("lon", "longitude") if v in merra2_ds.coords), None)
lev_name = next((v for v in ("lev", "plev") if v in merra2_ds.coords), None)
if None in (lat_name, lon_name, lev_name):
    raise KeyError(f"MERRA-2 lat/lon/level coordinate absent: {list(merra2_ds.coords)}")

merra2_u = merra2_ds["U"].sel(time=slice(START, END))
pcoord = merra2_u[lev_name]
p_hpa = (pcoord / 100.0 if float(pcoord.max()) > 2000 else pcoord).astype(float)
if not float(p_hpa.min()) <= PLEV_HPA <= float(p_hpa.max()):
    raise ValueError(f"MERRA-2 has no data surrounding {PLEV_HPA} hPa")
merra2_u = merra2_u.assign_coords({lev_name: p_hpa})
# Interpolate at the requested level in log-pressure, as in the original notebook.
merra2_logp = merra2_u.assign_coords({lev_name: np.log(merra2_u[lev_name])})
merra2_at_level = merra2_logp.interp({lev_name: np.log(PLEV_HPA)})
print("MERRA-2 interpolated level (hPa):", PLEV_HPA)
merra2_raw = global_tropical_mean(merra2_at_level, lat_name, lon_name)
merra2_raw = merra2_raw.resample(time="MS").mean()
check_monthly(merra2_raw, "MERRA-2")
merra2_detrended = deseasonalize_detrend(merra2_raw).load()
merra2_ds.close()


# # Bandpass, then 3-month QBO peaks

# In[7]:


detrended = {"ERA5": era5_detrended,
             "JRA-55": jra55_detrended,
             "MERRA-2": merra2_detrended}
qbo_bandpassed = {}
qbo_events = {}
for name, da in detrended.items():
    bp = bandpass_filter_1d_numpy(da, order=3)
    qbo_bandpassed[name] = bp
    qbo_events[name] = seasonal_counts_from_series(
        bp, peak_distance=PEAK_DISTANCE, sigma_thresh=SIGMA_THRESH
    )
    result = qbo_events[name]
    print(f"{name}: QBOE={result['qboe_counts'].sum()}, "
          f"QBOW={result['qbow_counts'].sum()}, "
          f"threshold={result['threshold_ms']:.2f} m/s")


# In[8]:


fig, axes = plt.subplots(3, 1, figsize=(13, 8), sharex=True, constrained_layout=True)
for ax, (name, bp) in zip(axes, qbo_bandpassed.items()):
    events = qbo_events[name]
    comp = events["three_month"]
    ax.plot(comp.time, comp, color="0.2", lw=1.1, label="3-month QBO")
    ax.axhline(0, color="0.65", lw=0.7)
    ax.axhline(events["threshold_ms"], color="tab:red", ls="--", lw=0.8)
    ax.axhline(-events["threshold_ms"], color="tab:blue", ls="--", lw=0.8)
    ax.scatter(events["qbow_times"], comp.sel(time=events["qbow_times"]),
               color="tab:red", s=20, label="QBOW peak")
    ax.scatter(events["qboe_times"], comp.sel(time=events["qboe_times"]),
               color="tab:blue", s=20, label="QBOE peak")
    ax.set(ylabel="m s$^{-1}$", title=name)
axes[0].legend(ncol=3, loc="upper right")
axes[-1].set_xlabel("Year")
plt.show()


# In[9]:


months = np.arange(1, 13)
fig, axes = plt.subplots(1, 2, figsize=(11, 3.5), sharey=True, constrained_layout=True)
for name, event in qbo_events.items():
    axes[0].plot(months, event["qboe_counts"], marker="o", label=name)
    axes[1].plot(months, event["qbow_counts"], marker="o", label=name)
for ax, title in zip(axes, ("QBOE negative peaks", "QBOW positive peaks")):
    ax.set(xlim=(1, 12), xticks=months, xlabel="Calendar month", title=title)
axes[0].set_ylabel("Number of peaks")
axes[1].legend()
plt.show()


# # SAVE

# In[11]:


outdir = Path("/glade/u/home/kkoepnick/qbo-enso/seasonality-cmip/revision-3/data")
outdir.mkdir(parents=True, exist_ok=True)
no_3mo_compositing_dir = outdir / "no_3mo_comp"
no_3mo_compositing_dir.mkdir(parents=True, exist_ok=True)

for name, bp in qbo_bandpassed.items():
    label = name.lower().replace("-", "")
    events = qbo_events[name]

    # Remove non-index coordinates (such as 'level', 'plev', or 'month').
    # Keep time; pressure level is recorded as a dataset attribute.
    bp_to_save = bp.reset_coords(drop=True)
    comp_to_save = events["three_month"].reset_coords(drop=True)

    # The standalone monthly series has been bandpassed but not rolled.
    xr.Dataset({"qbo_bandpassed": bp_to_save}, attrs={
        "source": name,
        "pressure_hpa": PLEV_HPA,
        "latitude_band_degrees": LAT_BAND,
        "period": "1980-2022",
        "three_month_composite": "not applied",
    }).to_netcdf(
        no_3mo_compositing_dir / f"qbo_wind_{label}_{PLEV_HPA:g}hpa.nc"
    )

    xr.Dataset({
        "qbo_bandpassed": bp_to_save,
        "qbo_three_month": comp_to_save,
    }, attrs={
        "source": name,
        "pressure_hpa": PLEV_HPA,
        "latitude_band_degrees": LAT_BAND,
        "period": "1980-2022",
    }).to_netcdf(outdir / f"qbo_wind_{label}_{PLEV_HPA:g}hpa.nc")

    pd.DataFrame({
        "month": np.arange(1, 13),
        "qboe_peaks": events["qboe_counts"],
        "qbow_peaks": events["qbow_counts"],
    }).to_csv(outdir / f"qbo_peak_counts_{label}_{PLEV_HPA:g}hpa.csv", index=False)

print("Saved results to", outdir)


# In[ ]:
