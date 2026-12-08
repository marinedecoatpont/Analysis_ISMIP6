# Data Processing of ISMIP6 ensemble

---
## Participant
Marine de Coatpont
Cyrille Mosbeux 
Gaël Durand

---
## Environment
you need an python environment with the folloing libraries

---
## Overview of the reposetory
This reposetory was created to process the ISMIP6 ensemble data for Antactica. 
Its aim is to isolate the grounding line and save pysical varaible at the grounding line. 
To this end, we reconstruct the grounding (as it is not a conulsatiry output in ISMIP6) using Cyrille Mosbeux (@cmosbeux) function adaptated to the ISMIP6 ensemble.
Using this reconstruction enable us to have the grounding line position dans therfore select other variable at the grounding line.
Some varaible are resconstructed, such as the buttressing (following Pollard et DeConto method) and the viscosity (following Milstein metod).

---
## Scripts
### Flux_at_gl.py
This script uses Cyrille Mosbeux reconstruction of the flux at the grounding line, modified to fit ISMIP6 ensemble structre.

It computes the flux at the grounding line using outward velocity and the ice thickness.

### Processing_ISMIP6.py
This script creates differents database to optimatze the post processing and analysation of the ensemble.
It will create database of the Antarctica, basin by basin and for the significant point of each basin.

In order to run this script you need the following data:
- grid4x4.nc: the grid on which all the simulaiton will be interpolated
- BedMachine data: you will need BedMachine (v3 is recommanded, but orks fine with v2) and the ice flux at the grounding line obtain using Bedachine geometry and Rignot velocity.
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