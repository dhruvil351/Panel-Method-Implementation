import numpy as np
from scipy.interpolate import interp1d

def read_airfoil(filename):
    """Parse Selig formatted airfoil coordinates from a file."""
    with open(filename, 'r') as f:
        lines = f.readlines()
    upper = []
    lower = []
    is_lower = False
    for line in lines[3:]:
        parts = line.split()
        if len(parts) == 2:
            x, y = map(float, parts)
            if not is_lower:
                upper.append((x, y))
            else:
                lower.append((x, y))
        elif len(parts) == 0:
            is_lower = True
    return np.array(upper), np.array(lower)

def resample_airfoil(upper, lower, n_panels=100):
    """
    Resample the airfoil coordinates into a specified number of uniformly spaced panels
    using linear parametric interpolation.
    """
    # Uniform spacing avoids infinitesimally small panels at the trailing edge
    x_target = np.linspace(0, 1, n_panels + 1)
    
    # Ensure LE is exactly (0,0) before interpolation to avoid bad extrapolation
    if upper[0, 0] > 0.0:
        upper = np.vstack(([0.0, 0.0], upper))
    if lower[0, 0] > 0.0:
        lower = np.vstack(([0.0, 0.0], lower))
        
    f_up_y = interp1d(upper[:,0], upper[:,1], kind='linear', fill_value="extrapolate")
    f_low_y = interp1d(lower[:,0], lower[:,1], kind='linear', fill_value="extrapolate")
    
    y_up = f_up_y(x_target)
    y_low = f_low_y(x_target)
    
    # Force LE to close perfectly, but DO NOT force TE to 0
    # since natural airfoils often have a finite thickness at x=1
    y_up[0] = 0.0
    y_low[0] = 0.0
    
    x_low_rev = x_target[::-1]
    y_low_rev = y_low[::-1]
    
    lower_res = np.column_stack((x_low_rev, y_low_rev))
    upper_res = np.column_stack((x_target[1:], y_up[1:]))
    coords = np.vstack((lower_res, upper_res))
    
    return coords, x_target, y_up, y_low
