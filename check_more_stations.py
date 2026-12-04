"""
Check whether any other GEUS weather stations would be suitable to add to the analysis.

Downloads every station in the GEUS daily (l3sites) folder that is not already used, into a
SEPARATE folder (data_candidates/) so nothing is added to the analysis automatically.
For each station it reports the things that decide whether it fits:

  on_ice_sheet   does the station sit inside the Copernicus ice-sheet grid (a satellite cell
                 with >= 90% of months within 5 km)? Stations on small glaciers, ice caps or
                 bedrock fall outside it.
  usable_summers how many summers pass the SAME filters as the melt model (>= 80% of June-Aug
                 days with temperature, albedo and surface height)
  median_melt_m  typical June-August surface lowering (is it a melt-zone station?)
  elev_m, lat    location

Run:   python check_more_stations.py                  (about 100 MB of downloads, a few minutes)
       python check_more_stations.py --no-download    (re-check files already downloaded)
Output: printed table + tables/candidate_stations.csv
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import requests

import fda_greenland as G
from fda_greenland import summer_melt_table, build_curves, JJA

HERE = Path(__file__).resolve().parent
URL = "https://thredds.geus.dk/thredds/fileServer/aws/l3sites/csv/day/{st}_day.csv"
# Every station listed in the GEUS daily folder (checked 2026-11-07)
ALL = ["CEN", "CP1", "DY2", "EGP", "FRE", "HUM", "JAR", "KAN_B", "KAN_L", "KAN_M", "KAN_T",
       "KAN_U", "KPC_L", "KPC_U", "LYN_L", "LYN_T", "MIT_B", "MIT", "NAE", "NAU", "NEM", "NSE",
       "NUK_B", "NUK_K", "NUK_L", "NUK_N", "NUK_P", "NUK_U", "ORO", "QAS_A", "QAS_L", "QAS_M",
       "QAS_U", "RED_L", "SCO_L", "SCO_U", "SDL", "SDM", "SER_B", "STA", "SUM", "SWC", "TAS_A",
       "TAS_L", "TAS_U", "THU_L2", "THU_L", "THU_U", "TUN", "UPE_L", "UPE_U", "UWN", "WEG_B",
       "WEG_L", "ZAC_A", "ZAC_L", "ZAC_U"]
CURRENT = ["KAN_L", "KAN_M", "KAN_U", "QAS_L", "NUK_L", "KPC_L", "KPC_U", "SCO_L", "SCO_U",
           "TAS_L", "QAS_M", "QAS_U", "NUK_U", "UPE_L", "UPE_U", "THU_L", "THU_U",
           "SWC", "JAR", "TAS_A", "TAS_U"]


def download(stations, dest):
    dest.mkdir(exist_ok=True)
    for st in stations:
        f = dest / f"{st}_day.csv"
        if f.exists() and f.stat().st_size > 0:
            continue
        try:
            r = requests.get(URL.format(st=st), timeout=120)
            r.raise_for_status()
            f.write_bytes(r.content)
            print(f"   {st}: downloaded ({len(r.content) / 1e6:.1f} MB)")
        except Exception as e:
            print(f"   {st}: FAILED ({e})")


_GRID = {}


def satellite_check(days, data_dir):
    """Distance from each station to the nearest satellite cell with >= 90% of months."""
    from pyproj import Transformer
    if not _GRID:                                   # read the satellite file only once
        import xarray as xr
        ds = xr.open_dataset(data_dir / "c3s_greenland_sec.nc")
        _GRID["good"] = np.isfinite(ds["dh"].transpose("y", "x", "time").values).mean(axis=2) >= 0.9
        _GRID["X2"], _GRID["Y2"] = np.meshgrid(ds.x.values, ds.y.values)
    good, X2, Y2 = _GRID["good"], _GRID["X2"], _GRID["Y2"]
    tr = Transformer.from_crs("EPSG:4326", "EPSG:3413", always_xy=True)
    out = {}
    for st, g in days.groupby("station"):
        lon, lat = g["lon"].iloc[0], g["lat"].iloc[0]
        if not (np.isfinite(lon) and np.isfinite(lat)):
            out[st] = np.nan
            continue
        x, y = tr.transform(lon, lat)
        d = np.hypot(X2 - x, Y2 - y)
        d[~good] = np.inf
        out[st] = float(d.min() / 1000)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(HERE / "data"),
                    help="folder with the current data (for the satellite file)")
    ap.add_argument("--candidates", default=str(HERE / "data_candidates"))
    ap.add_argument("--no-download", action="store_true")
    ap.add_argument("--stations", nargs="*", default=None, help="check only these stations")
    a = ap.parse_args()
    cand_dir = Path(a.candidates)
    todo = a.stations or [s for s in ALL if s not in CURRENT]
    if not a.no_download:
        print(f"Downloading {len(todo)} candidate stations to {cand_dir} ...")
        download(todo, cand_dir)

    rows = []
    for st in todo:
        f = cand_dir / f"{st}_day.csv"
        if not f.exists() or f.stat().st_size == 0:
            rows.append(dict(station=st, note="no file"))
            continue
        G.STATIONS[:] = [st]
        try:
            days = G.load_station_years(cand_dir)
        except Exception as e:
            rows.append(dict(station=st, note=f"could not read ({type(e).__name__})"))
            continue
        cols = set(days.columns)
        need = {"t_u", "albedo", "z_surf_combined"}
        if not need <= cols:
            rows.append(dict(station=st, note="missing " + ", ".join(sorted(need - cols)),
                             first_year=int(days.year.min()), last_year=int(days.year.max())))
            continue
        melt = summer_melt_table(days)
        _, kA = build_curves(days, "albedo", JJA)
        if melt.empty or kA.empty:                  # no summer passes the filters
            usable = pd.DataFrame(columns=["melt_m"])
        else:
            usable = melt.merge(kA, on=["station", "year"]).dropna(subset=["melt_m", "albedo_mean"])
        km = satellite_check(days, Path(a.data)).get(st, np.nan)
        rows.append(dict(station=st, elev_m=round(float(days["alt"].iloc[0]), 0),
                         lat=round(float(days["lat"].iloc[0]), 2),
                         first_year=int(days.year.min()), last_year=int(days.year.max()),
                         usable_summers=len(usable),
                         median_melt_m=round(float(usable.melt_m.median()), 2) if len(usable) else np.nan,
                         sat_cell_km=round(km, 1),
                         on_ice_sheet=bool(km <= 5) if np.isfinite(km) else False))
    res = pd.DataFrame(rows)
    ok = res.get("usable_summers", pd.Series(0, index=res.index)).fillna(0)
    res["suitable"] = (res.get("on_ice_sheet", False) == True) & (ok >= 5) & \
                      (res.get("median_melt_m", 0).fillna(0) >= 0.2)
    res = res.sort_values(["suitable", "usable_summers"], ascending=False)
    (HERE / "tables").mkdir(exist_ok=True)
    res.to_csv(HERE / "tables" / "candidate_stations.csv", index=False)
    pd.set_option("display.width", 200, "display.max_rows", 100)
    print("\nCandidate stations (suitable = on the ice sheet, >= 5 usable summers, "
          "median summer melt >= 0.2 m):\n")
    print(res.to_string(index=False))
    print(f"\nSaved tables/candidate_stations.csv. Suitable: "
          f"{', '.join(res.loc[res.suitable, 'station']) or 'none'}")


if __name__ == "__main__":
    main()
