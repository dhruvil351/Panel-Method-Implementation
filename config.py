import matplotlib.pyplot as plt

# Default Analysis Parameters
DEFAULT_ALPHA = 25.0
DEFAULT_PANELS = 100
DEFAULT_AIRFOIL_FILE = "NACA 0012"

# Convergence Study Parameters
CONVERGENCE_ALPHA = 5.0
CONVERGENCE_MIN_PANELS = 10
CONVERGENCE_MAX_PANELS = 100
CONVERGENCE_STEP = 10

# Plotting Configuration
PLOT_DPI = 300
PLOT_STYLE = 'default'

def setup_plot_style():
    """Apply global matplotlib settings."""
    plt.style.use(PLOT_STYLE)
    plt.rcParams.update({
        'font.size': 12,
        'axes.titlesize': 16,
        'axes.titleweight': 'bold',
        'axes.labelsize': 14,
        'legend.fontsize': 12,
        'grid.linestyle': ':',
        'grid.alpha': 0.7,
        'figure.autolayout': True  # Equivalent to tight_layout
    })
