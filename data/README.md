# data/

The data are not stored in this repository. Download them with:

    python download_stations.py     # 21 daily weather-station files from GEUS (about 50 MB)
    python download_satellite.py    # Copernicus elevation-change product (about 280 MB)

`download_satellite.py` needs a free Copernicus Climate Data Store account, the dataset
licence accepted once on its website, and your API key in `~/.cdsapirc`.
