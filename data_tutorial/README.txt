Backup copies of the datasets used in the FDA notes, exported from R to CSV.

fda_tutorial_replication.py first tries to download each dataset from CRAN with
scikit-fda (fetch_cran / fetch_tecator), which needs internet but not R. If a
download fails, it reads the CSV copy from this folder instead. Run the script
with --csv to use only these files. The end of tables/tutorial_results.txt lists
which source each dataset came from on the last run.

  fda package:     CanadianWeather (temp, precip), MontrealTemp, growth, pinch
  tecator:         online from fda.usc (as in the notes); the CSV copy is caret's
                   tecator (absorp = 215 x 100 spectra, 850-1050 nm; water, fat, protein)
  rainbow package: ElNino_OISST_region_1and2 (monthly SST, 1982-2018)
  fds package:     FedYieldcurve, the 12 monthly curves of 1982 (6 maturities, 3-120 months)

Online and CSV versions were checked to give identical values (all except tecator,
whose online version could not be tested from the build environment).
