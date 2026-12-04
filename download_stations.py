"""
Download the daily weather-station files used in this project into ./data/.

21 PROMICE and GC-NET stations in the melt zone of the Greenland ice sheet, from GEUS
(Geological Survey of Denmark and Greenland). "_L"/"_M"/"_U" = lower / middle / upper
station on the same transect; "_A" = an extra station at TAS. check_more_stations.py shows
how these were chosen from all 57 GEUS stations: on the main ice sheet, at least 5 usable
summers, and a median summer melt of at least 0.2 m.

Run once:  python download_stations.py      (about 50 MB, about a minute)
"""

from pathlib import Path
import requests

STATIONS = ["KAN_L", "KAN_M", "KAN_U", "QAS_L", "QAS_M", "QAS_U", "NUK_L", "NUK_U",
            "KPC_L", "KPC_U", "SCO_L", "SCO_U", "TAS_L", "TAS_A", "TAS_U",
            "UPE_L", "UPE_U", "THU_L", "THU_U", "SWC", "JAR"]
URL = "https://thredds.geus.dk/thredds/fileServer/aws/l3sites/csv/day/{st}_day.csv"
DATA = Path(__file__).resolve().parent / "data"
DATA.mkdir(exist_ok=True)

for st in STATIONS:
    dest = DATA / f"{st}_day.csv"
    if dest.exists() and dest.stat().st_size > 0:
        print(f"{st}: already downloaded")
        continue
    try:
        r = requests.get(URL.format(st=st), timeout=120)
        r.raise_for_status()
        dest.write_bytes(r.content)
        print(f"{st}: saved ({len(r.content) / 1e6:.1f} MB)")
    except Exception as e:  # keep going if one station fails
        print(f"{st}: FAILED ({e})")
print("Done.")
