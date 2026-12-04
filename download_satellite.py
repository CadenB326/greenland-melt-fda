"""
Download the Copernicus satellite elevation-change product into ./data/c3s_greenland_sec.nc.

Dataset: "Ice sheet elevation change from 1992 to present derived from satellite
observations" (Copernicus Climate Change Service, C3S), Greenland, thematic climate data
record, version 7.0: monthly surface elevation change on a 5 km grid (about 280 MB).

Before running:
  1. Create a free account on the Copernicus Climate Data Store (cds.climate.copernicus.eu).
  2. Accept the dataset licence once on the dataset's Download tab.
  3. pip install cdsapi, and put your personal API key in ~/.cdsapirc as the CDS website
     explains. Never commit that file or your key to GitHub.

Run once:  python download_satellite.py      (the request may queue for a few minutes)
"""

import shutil
import sys
import zipfile
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
OUT = DATA / "c3s_greenland_sec.nc"
DATASET = "satellite-ice-sheet-elevation-change"
REQUEST = {
    "domain": ["greenland"],
    "climate_data_record_type": ["tcdr"],   # thematic (quality-controlled) record
    "version": ["7_0"],
    "variable": "all",
}


def main():
    DATA.mkdir(exist_ok=True)
    if OUT.exists():
        print(f"{OUT.name} already exists")
        return
    try:
        import cdsapi
    except ImportError:
        sys.exit("cdsapi is not installed: pip install cdsapi")
    raw = DATA / "c3s_download"
    print("Requesting data from the Copernicus CDS API ...")
    cdsapi.Client().retrieve(DATASET, REQUEST, str(raw))
    # the CDS returns either a zip or a single NetCDF file
    if zipfile.is_zipfile(raw):
        ex = DATA / "c3s_extracted"
        with zipfile.ZipFile(raw) as z:
            z.extractall(ex)
        ncs = sorted(ex.rglob("*.nc"))
        if not ncs:
            sys.exit("the download contained no NetCDF file")
        if len(ncs) == 1:
            shutil.copy(ncs[0], OUT)
        else:
            import xarray as xr
            xr.open_mfdataset(ncs, combine="by_coords").to_netcdf(OUT)
    else:
        raw.rename(OUT)
    print(f"saved {OUT} ({OUT.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
