import numpy as np
import xarray as xr
import sys
import importlib
from scipy.interpolate import RegularGridInterpolator
from skimage import measure
import config
import os
import datetime

#load personal function
sys.path.append('/Users/lebescom/Documents/Code/GL_FLUX_update/Function')
import Compute_GL_Flux_Functions as glflux
importlib.reload(glflux)

SAVE_PATH = config.PATH_IF
DATA_PATH = config.PATH_SIMU

#---------------------------------- COMPUTATION OF ICE FLUX AT THE GROUNDING LINE  -----------------------------------------------
#AUTHOR: Marine de Coaptont
#Flux computing functions: Cyrille Mosbeux
#Nov 17, 2026
#IGE / PhD
#
#This script compute the ice flux at the grounding line for all the simulation's experiement and for each time step.
#The output is a netCDF file with x, y and time as coordinates and ligroundf(x, y, time) as the only variable 
#
#------------------------------------------------------------------------------------------------------------------------------------------

print('START OF COMPUTATION OF THE FLUX AT THE GROUNDING LINE PROGRAM', flush=True)
today_date = datetime.date
from datetime import datetime
start = datetime.now()

# === Parameters ===
TEST = True #test if the structure works + idea of the running time of the code
grounding_line_level = 0.0  # Bed at sea level
density_ice = 917  # kg/m³
resample_spacing = 1000  # meters
max_velocity_threshold = 2000  # m/yr



if TEST:
    simulation = {
        'ULB_fETISh-KoriBU2' : 12,
    }

else:
    simulation = {
        "DC_ISSM"                     : 6,
        "IGE_ElmerIce"                : 6,
        "ILTS_SICOPOLIS"              : 14,
        "LSCE_GRISLI"                 : 14,
        "LSCE_GRISLI2"                : 14,
        "NCAR_CISM1"                  : 6,
        "NCAR_CISM2"                  : 10,
        "NORCE_CISM2-MAR364-ERA-t1"   : 6,
        "PIK_PISM"                    : 8,
        "UCIJPL_ISSM"                 : 14,
        "UCM_Yelmo"                   : 14,
        "ULB_fETISh-KoriBU1"          : 14,
        "ULB_fETISh-KoriBU2"          : 14,
        "UNN_Ua"                      : 30,
        "UTAS_ElmerIce"               : 6,
        "VUB_AISMPALEO"               : 10,
        "VUW_PISM1"                   : 10,
        "VUW_PISM2"                   : 10,
    }

vuw = ['VUW_PRISM1', 'VUW_PRISM2']



for simu, nb_exp in simulation.items():
    # -------- SIMULATION AND EXPERIMENT LOOP --------
    print(f'Computation for {simu}:', flush=True)
    exp_list = [f'expAE{str(i).zfill(2)}' for i in range(1, nb_exp + 1)]

    if simu == 'UNN_Ua':
        exp_list = [exp for exp in exp_list if exp not in ['expAE24']]
    if simu in vuw:
        exp_list = [exp for exp in exp_list if exp not in ['expAE08', 'expAE09']]

        
    for i, exp in enumerate(exp_list):
        path_nc = f'{SAVE_PATH}/ligroundf_{simu}_{exp}.nc'
        if os.path.exists(path_nc):
            print(f'ligroundf_{simu}_{exp}.nc file already exist', flush=True)
            continue
            
        else:
            #file for hand computation
            ds_orog = glflux.open_file(simu, exp, 'orog')
            ds_topg = glflux.open_file(simu, exp, 'topg')
            ds_thk = glflux.open_file(simu, exp, 'lithk')
        
            ds_vx = glflux.open_file(simu, exp, 'xvelmean')
            ds_vy = glflux.open_file(simu, exp, 'yvelmean')
            print('\tFiles opended for ice flux computation', flush=True)
            # === Initialize Output Dataset ===
            flux_ds = xr.full_like(ds_orog, fill_value=np.nan).rename({'orog': 'ligroundf'})
            flux_ds['ligroundf'].attrs.update({
                'units': 'Gt yr⁻¹',
                'long_name': 'Ice flux at the grounding line',
                'standard_name': 'grounding_line_flux'
            })
            
            flux_ds.attrs.update({
                'title': 'Grounding line ice flux time series',
                'summary': f'Ice fluxes computed along the Antarctic grounding line for {simu} {exp}',
                'source': 'ISMIP6 model outputs',
                'history': f'Created on {today_date.year}-{today_date.month}-{today_date.day} using custom script',
                'comment': 'Computed using custom script and ISMIP6 outputs',
                'Conventions': 'CF-1.8',
                'note': 'Resampled to 1 km resolution along grounding line'
            })
            x_coords = flux_ds.x.values
            y_coords = flux_ds.y.values
            flux_array = flux_ds["ligroundf"].values 

            for time in range (len(ds_orog.time)):
                print(f'\t{exp}: Year {time + 1}/{len(ds_orog.time)}', flush=True)
            
                # === Homemade computation ===
                surface = ds_orog["orog"].isel(time=time)
                bed = ds_topg["topg"].isel(time=time)
                thickness = ds_thk["lithk"].isel(time=time)
                vx = ds_vx["xvelmean"].isel(time=time)
                vy = ds_vy["yvelmean"].isel(time=time)
                ice_base = (surface - thickness)

                grounded_mask = np.abs(ice_base - bed).values < 1e-2  # Boolean grounded mask
                gl_mask = grounded_mask.astype(float)

                x = bed["x"].values
                y = bed["y"].values

                # Find contours at the 0.5 level = boundary between grounded (1) and ungrounded (0)

                contours = measure.find_contours(grounded_mask, level=0.5)

                if not contours:
                    raise RuntimeError("No contour found at level 0.5 — check your data.")


                contour = max(contours, key=len)
                contour_y, contour_x = contour.T  # in pixel coords


                dx = x[1] - x[0]
                dy = y[1] - y[0]
                x_real = x[0] + contour_x * dx
                y_real = y[0] + contour_y * dy

                x_gl, y_gl = glflux.resample_line(x_real, y_real, resample_spacing)
                vx_gl = glflux.interp_field(x, y, vx, x_gl, y_gl)
                vy_gl = glflux.interp_field(x, y, vy, x_gl, y_gl)
                H_gl = glflux.interp_field(x, y, thickness, x_gl, y_gl)

                gl_check_status = glflux.check_neighbors_vectorized(x, y, grounded_mask, x_gl, y_gl, dx)

                # Compute normals
                dx = np.gradient(x_gl)
                dy = np.gradient(y_gl)
                dl = np.sqrt(dx**2 + dy**2)
                nx = dy / dl
                ny = -dx / dl

                normal_sample_distance = max(abs(x[1] - x[0]), abs(y[1] - y[0]))
                nx, ny = glflux.orient_normals_seaward(x, y, grounded_mask.astype(float), x_gl, y_gl, nx, ny, normal_sample_distance)

                vn = vx_gl * nx + vy_gl * ny
                vn =vn * 365.25 * 24 * 3600  # Convert to m/yr
                vn[np.isnan(vn)] = 0
                vn[vn > max_velocity_threshold] = 0.1

                # Compute Segmental Flux
                flux = H_gl * vn * dl#m3/yr
                flux[gl_check_status == False] = 0 
                flux[np.isnan(flux)] = 0
                flux = flux * density_ice / 1e12 # Gt/yr

                # transfert vers le tableau numpy (plus proche voisin sur la grille)
                xi = np.searchsorted(x_coords, x_gl)
                xi = np.clip(xi, 0, len(x_coords) - 1)
                xi_left = np.clip(xi - 1, 0, len(x_coords) - 1)
                xi = np.where(np.abs(x_coords[xi_left] - x_gl) < np.abs(x_coords[xi] - x_gl), xi_left, xi)

                yi = np.searchsorted(y_coords, y_gl)
                yi = np.clip(yi, 0, len(y_coords) - 1)
                yi_left = np.clip(yi - 1, 0, len(y_coords) - 1)
                yi = np.where(np.abs(y_coords[yi_left] - y_gl) < np.abs(y_coords[yi] - y_gl), yi_left, yi)

                tmp = np.zeros(flux_array[time].shape)
                np.add.at(tmp, (yi, xi), flux) 
                hit = np.zeros(flux_array[time].shape, dtype=bool)
                hit[yi, xi] = True
                flux_array[time][hit] = tmp[hit]

            # === Save NetCDF ===
            flux_ds["ligroundf"].values[:] = flux_array
            flux_ds.to_netcdf(path_nc)
            print(f'NetCDF saved: {SAVE_PATH}/ligroundf_{simu}_{exp}.nc', flush=True)

print('Everything seems okay ~(°w°~)', flush=True)
diff_time = datetime.now() - start
print(f'Running time: {diff_time}')
print('END OF COMPUTATION OF THE FLUX AT THE GROUNDING LINE PROGRAM', flush=True)