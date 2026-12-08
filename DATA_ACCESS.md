# Data Access and Third-Party Sources

This repository distributes **source code only** and contains no input datasets or simulation outputs.

## Restricted Municipal and Institutional Datasets

- **Gurugram municipal layers:** Within Gurugram's municipal limit, the 1 m municipal terrain survey, municipal storm-drain layers, and the coordinates of the 152 flood hotspots used for model evaluation are held by the **Municipal Corporation of Gurugram**, which determines access and redistribution terms.
- **Surat city model and Singanpur gauge series:** The Surat hydraulic mesh, creek network, land-cover zones, widened-creek sections, and accompanying June 2025 Singanpur stage series were supplied through an existing city model developed with A. Kumar. Qualified institutional enquiries may be directed to the corresponding authors (`bhatia.u@iitgn.ac.in` or `ashishkumar@iitgn.ac.in`), who will facilitate initial enquiries within 10 business days, subject to institutional review and third-party redistribution terms.

Without restricted municipal layers, independent readers can reconstruct the four open-data city models (**Houston**, **Rotterdam**, **Bangkok**, and **Jakarta**) directly from the public third-party sources listed below.

## Publicly Accessible Third-Party Datasets

| Layer | Dataset / Provider | Cities | Reference / Access |
|---|---|---|---|
| Terrain | USGS 3DEP lidar | Houston | https://www.usgs.gov/3d-elevation-program |
| Terrain | AHN4 | Rotterdam | https://www.ahn.nl |
| Terrain | DeltaDTM | Bangkok, Jakarta | https://doi.org/10.1038/s41597-024-03091-9 |
| Terrain | FABDEM V1-2 (non-commercial academic use) | Gurugram (outside municipal limit) | https://doi.org/10.5523/bris.s5hqmjcdj8yo2ibzi9b4ew3sn |
| Land cover | ESA WorldCover 2021 v200 | All six cities | https://doi.org/10.5281/zenodo.7254221 |
| Impervious cover | GISA 10 m | Surat, Gurugram | Published global 10 m impervious map |
| Roads & waterways | OpenStreetMap | Houston, Bangkok, Jakarta, Gurugram | https://www.openstreetmap.org |
| Building footprints | Microsoft Building Footprints | Surat (and building sensitivity runs) | https://github.com/microsoft/GlobalMLBuildingFootprints |
| Soils & groundwater | SoilGrids 2.0, OpenLandMap, GLDAS 2.1, Fan et al. | All six cities | https://doi.org/10.5194/soil-7-217-2021 ; https://doi.org/10.1175/BAMS-85-3-381 ; https://doi.org/10.1126/science.1229881 |
| Population | GHSL R2023A (`GHS-POP` 2020), WorldPop R2025A, HRSL v1.5 | Houston, Surat, Gurugram, Bangkok, Jakarta | https://doi.org/10.2905/2FF68A52-5B5B-4A22-8F40-C41DA8332CFE |
| Population | CBS Netherlands 100 m grid (2025) | Rotterdam | https://www.cbs.nl |
| Rainfall | GPM IMERG V07 (Late / Final, gauge-scaled) | Bangkok, Gurugram, Jakarta | https://doi.org/10.5067/GPM/IMERG/3B-HH-L/07 |
| Rainfall | NOAA Stage IV radar | Houston | https://data.eol.ucar.edu |
| Rainfall | KNMI gauge-adjusted radar | Rotterdam | https://dataplatform.knmi.nl |
| Water levels & evaluation | ThaiWater, USGS, HCFCD, USACE, Traffy Fondue, IRIDeS | Bangkok, Houston, Jakarta | See Supplementary Table 1 of the manuscript |
