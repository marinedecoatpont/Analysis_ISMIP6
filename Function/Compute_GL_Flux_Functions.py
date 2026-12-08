import numpy as np
import xarray as xr
from scipy.interpolate import RegularGridInterpolator
import config

DATA_PATH = '/Users/lebescom'


# === Resample Grounding Line ===
def resample_line(x, y, spacing):
    dists = np.sqrt(np.diff(x)**2 + np.diff(y)**2)
    dist_cum = np.concatenate([[0], np.cumsum(dists)])
    n_points = int(dist_cum[-1] // spacing)
    new_distances = np.linspace(0, dist_cum[-1], n_points)
    x_new = np.interp(new_distances, dist_cum, x)
    y_new = np.interp(new_distances, dist_cum, y)
    return x_new, y_new


# === Interpolate Fields at GL Points ===
def interp_field(x, y, field, x_gl, y_gl, method='linear'):
    """Interpolate a field defined on the (x, y) grid to the grounding line points (x_gl, y_gl)"""
    if type(field) is xr.DataArray:
        interp = RegularGridInterpolator((y, x), field.values, bounds_error=False, fill_value=np.nan, method=method)
    else:
        interp = RegularGridInterpolator((y, x), field, bounds_error=False, fill_value=np.nan, method=method)
    return interp(np.column_stack((y_gl, x_gl)))


def check_neighbors(x,y, grounded_mask, x_gl, y_gl, resolution):
    """
    Check if any of the 8 neighboring points around each GL point are grounded.
    Returns a boolean array indicating if the GL point is close to a real grounded line.
    """
    close_to_real_gl = []
    for xi, yi in zip(x_gl, y_gl):
        # Check 5 directions at +-resolution
        check = (interp_field(x, y, grounded_mask, xi, yi, method='nearest') +
            interp_field(x, y, grounded_mask, xi + resolution, yi, method='nearest') +
            interp_field(x, y, grounded_mask, xi - resolution, yi, method='nearest') +
            interp_field(x, y, grounded_mask, xi, yi + resolution, method='nearest') +
            interp_field(x, y, grounded_mask, xi, yi - resolution, method='nearest'))
        if check < 5:
            close_to_real_gl.append(True)
        else:
            close_to_real_gl.append(False)
        
    return np.array(close_to_real_gl)


def check_neighbors_vectorized(x, y, grounded_mask, x_gl, y_gl, resolution):
    """
    Vectorized alternative to check_neighbors.
    Evaluates the center point plus four axis-aligned neighbors for all
    grounding-line points with a single nearest-neighbor interpolator.
    """
    if type(grounded_mask) is xr.DataArray:
        grounded_values = grounded_mask.values
    else:
        grounded_values = grounded_mask

    interp = RegularGridInterpolator(
        (y, x),
        grounded_values,
        bounds_error=False,
        fill_value=np.nan,
        method='nearest',
    )

    sample_sets = [
        np.column_stack((y_gl, y_gl * 0 + x_gl)),
        np.column_stack((y_gl, y_gl * 0 + (x_gl + resolution))),
        np.column_stack((y_gl, y_gl * 0 + (x_gl - resolution))),
        np.column_stack((y_gl + resolution, y_gl * 0 + x_gl)),
        np.column_stack((y_gl - resolution, y_gl * 0 + x_gl)),
    ]

    sampled_mask = np.stack([interp(points) for points in sample_sets], axis=0)
    neighbor_score = np.nansum(sampled_mask, axis=0)
    return neighbor_score < 5


def orient_normals_seaward(x, y, grounded_mask, x_gl, y_gl, nx, ny, sample_distance):
    """Orient normals from grounded ice toward floating ice."""
    grounded_plus = interp_field(x, y, grounded_mask, x_gl + sample_distance * nx, y_gl + sample_distance * ny, method='nearest')
    grounded_minus = interp_field(x, y, grounded_mask, x_gl - sample_distance * nx, y_gl - sample_distance * ny, method='nearest')

    valid = ~np.isnan(grounded_plus) & ~np.isnan(grounded_minus)
    if not np.any(valid):
        return nx, ny

    # grounded_mask is 1 over grounded ice and 0 over floating ice.
    # If the current +normal points into grounded ice more often than the -normal,
    # flip the normals so they point seaward.
    if np.nanmean(grounded_plus[valid] - grounded_minus[valid]) > 0:
        return -nx, -ny

    return nx, ny

def open_file(simu, experience, variable):
    """This function open the file corresponding to the simulation, experiment and variable you chose with the choice() function.

    Parameters
    ----------
        simulation : string, must be the mane of an ISMIP model
        experience : string, must be the name of an type of simulation; ctrl, expAEXX (where XX is a number; ex expAE04), historical
        variable : string, must be the name of variable 
        where : string, to signify where are you going to run the code, j; in juspyter, t; in the terminal

    Returns
    -------
    Dataset
        The Dataset you chose to open

    Raise
    -----
    Path Error
    """
 
    #path_data = f'{config.DATA_PATH}/{simu}/{experience}/{variable}_AIS_{simu}_{experience}.nc'
    path_data = f'{DATA_PATH}/{simu}/{experience}/{variable}_AIS_{simu}_{experience}.nc'
    data = xr.open_dataset(path_data, decode_times=False)
    
    return data