# Data Processing of ISMIP6 ensemble

---
## Participant
Marine de Coatpont
Cyrille Mosbeux 
Gaël Durand

---
## Environment
You need a python environment with the folloing libraries

```bash
- numpy 
- xarray 
- sqlite3
- pandas 
- os
- time, perf_counter
- sys
- scipy.interpolate, RegularGridInterpolator
- skimage, measure
- datetime
```
---
## Overview of the reposetory
This reposetory processes the ISMIP6 ensemble data for Antactica siùulations. 
Its aim is to isolate the grounding line and save physical varaibles at the grounding line. 
To this end, we reconstruct the grounding fluxes (as grounding line flux are not compulsory output in ISMIP6) using Cyrille Mosbeux (@cmosbeux) modifided script to adaptat it to ISMIP6 ensemble. Using this reconstruction enable us to have the grounding line position, and therfore select other variables at the grounding line.
Some varaibles are resconstructed, such as the buttressing (following Pollard and DeConto 2020 method) and the viscosity (following Milstein et al 2022 method).

---
## Scripts
### Flux_at_gl.py
This script uses Cyrille Mosbeux reconstruction of the flux at the grounding line, modified to fit ISMIP6 ensemble structre.

It computes the flux at the grounding line using outward velocity and the ice thickness.

### Processing_ISMIP6.py
This script creates different databases to optimatze the post processing and the analysis of the ensemble.
It will create databases for the Antarctica, drainage basin and, for the significant points of each basin.

In order to run this script you need the following data:
- grid4x4.nc: the grid on which all the simulaiton will be interpolated
- BedMachine data: you will need BedMachine (v3 is recommanded, but works fine with v2) and the ice flux at the grounding line obtain using Bedachine geometry and Rignot velocity.
- Basin definition: Used in the script is Zally basin definition, any other definition works but has to be in regular 4x4 grid

### Other scripts and notebooks
Crash test not important

---
## How does it works?
Make sure to change the pathway to the data in the config file following this architectur:

```bash
/base
	|____PATH IF/
	|	|_____ ligroundf_<model>_<expriment>.nc
	|
	|____ PATH SIMU/
	|	|_____ Model/
	|	|	   |_____ Experiment/
    |   |      |        |_____ all variable
	|	|
    |_____ PATH DATA/
    |	   |_____ grid4x4.nc
    |      |
    |	   |_____ ISMIP6 (PATH OUT)/
    |	   |            |______ Model/
    |      |            |         |______ Expreriment/
    |      |            |         |           |______ Time series/
    |      |            |         |           |            |______ _time_series.db 
    |      |            |         |           |            |______ _time_series_by_basin.db 
    |      |            |         |           |            |______ _time_series_significant_point.db 
    |      |            |         |           |______ Spatial/
    |      |            |         |           |            |______ _ant.db 
    |      |            |         |           |            |______ _by_basin.db 
    |      |            |         |           |            |______ _significant_point.db 


```