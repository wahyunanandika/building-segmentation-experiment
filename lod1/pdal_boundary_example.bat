@echo off
:: Run in OSGeo4W Shell. Writes the real coverage (hexbin boundary) of each LAS as JSON,
:: input for potong_footprint_multi_las.py (--boundary accepts several files).
:: Reads every point: ~10 min for a 27 GB file.

set D=<folder with LAS files>
set OUT=%~dp0

pdal info --boundary "%D%\block_1.las" > "%OUT%b_1.json"
pdal info --boundary "%D%\block_2.las" > "%OUT%b_2.json"

echo Done. Check the b_*.json files in %OUT%
