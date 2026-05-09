import argparse
import numpy as np
import os

import config
from data_loader import read_airfoil, resample_airfoil
from core import run_panel_method, thin_airfoil_theory, estimate_stall_angle
import plots

def run_analysis(alpha_target, n_panels):
    config.setup_plot_style()
    
    # Read and resample airfoil
    upper, lower = read_airfoil(config.DEFAULT_AIRFOIL_FILE)
    
    # ---------------------------------------------------------
    # Setup directories
    # ---------------------------------------------------------
    base_dir = "savedplots"
    combined_dir = os.path.join(base_dir, "combined_plots")
    specific_dir = os.path.join(base_dir, f"alpha_{alpha_target}_N_{n_panels}")
    
    os.makedirs(combined_dir, exist_ok=True)
    os.makedirs(specific_dir, exist_ok=True)
    
    # ---------------------------------------------------------
    # 1. ALWAYS generate the fixed convergence plots (Alpha=5, N=10 to 100)
    # ---------------------------------------------------------
    print("Running Convergence Study (Alpha=5, N=10 to 100)...")
    panel_counts = np.arange(config.CONVERGENCE_MIN_PANELS, 
                             config.CONVERGENCE_MAX_PANELS + 1, 
                             config.CONVERGENCE_STEP)
    
    circulations = []
    cp_results = []
    
    for p in panel_counts:
        coords, _, _, _ = resample_airfoil(upper, lower, n_panels=p)
        _, _, _, Cp, xc, _, _, gamma = run_panel_method(coords, config.CONVERGENCE_ALPHA)
        circulations.append(gamma)
        cp_results.append((p, xc, Cp))
        
    plots.plot_combined_cp(cp_results, config.CONVERGENCE_ALPHA, os.path.join(combined_dir, '5_Cp_Combined_10_to_100.png'))
    plots.plot_circulation_convergence(panel_counts, circulations, config.CONVERGENCE_ALPHA, os.path.join(combined_dir, '6_Circulation_Combined_10_to_100.png'))
    
    # ---------------------------------------------------------
    # 2. Generate user-specified plots
    # ---------------------------------------------------------
    print(f"Running Analysis for specified parameters: Alpha={alpha_target}, N={n_panels}...")
    coords, x_cos, y_up, y_low = resample_airfoil(upper, lower, n_panels=n_panels)
    
    # TAT calculations for Cl comparison
    tat_alpha_L0, tat_Cmc4 = thin_airfoil_theory(x_cos, y_up, y_low)
    tat_a0 = 2 * np.pi
    
    # ---------------------------------------------------------
    # Empirical Stall Estimation
    # ---------------------------------------------------------
    stall_angle = estimate_stall_angle(coords)
    if stall_angle is not None:
        print(f"\n[STALL WARNING] Empirical stall predicted at approx: Alpha = {stall_angle:.1f} deg")
        print("Note: Pure panel methods are inviscid. This is an empirical estimation based on adverse pressure gradients.\n")
    else:
        print("\n[STALL WARNING] No stall detected within test range.\n")
        
    # Panel Method sweep (for Lift Curve Slope and AC)
    alphas = np.linspace(-5, 10, 16)
    cls, cm_les, cm_c4s, cns = [], [], [], []
    
    for a in alphas:
        Cl, Cm_le, Cm_c4, _, _, _, CN, _ = run_panel_method(coords, a)
        cls.append(Cl)
        cm_les.append(Cm_le)
        cm_c4s.append(Cm_c4)
        cns.append(CN)
        
    cls = np.array(cls)
    cm_les = np.array(cm_les)
    
    pm_a0 = np.polyfit(np.radians(alphas), cls, 1)[0]
    pm_alpha_L0 = np.interp(0, cls, alphas)
    pm_x_ac = -np.polyfit(cls, cm_les, 1)[0]
    
    # Plot 1: Cl vs Alpha
    plots.plot_cl_vs_alpha(alphas, cls, n_panels, pm_a0, pm_alpha_L0, tat_a0, tat_alpha_L0, os.path.join(specific_dir, f'1_Cl_vs_Alpha.png'))
    
    # Plot 2: Cp at Alpha=0
    _, _, _, Cp_0, xc_0, _, _, _ = run_panel_method(coords, 0.0)
    plots.plot_cp_distribution(xc_0, Cp_0, 0.0, n_panels, os.path.join(specific_dir, f'2_Cp_Distribution_Alpha_0.png'))
    
    # Plot 3: Cp at Target Alpha
    Cl_t, Cm_le_t, _, Cp_t, xc_t, yc_t, CN_t, _ = run_panel_method(coords, alpha_target)
    plots.plot_cp_distribution(xc_t, Cp_t, alpha_target, n_panels, os.path.join(specific_dir, f'3_Cp_Distribution_Alpha_{alpha_target}.png'))
    
    # Plot 4: Airfoil Geometry with AC and CP
    X_cp_target = -Cm_le_t / CN_t if CN_t != 0 else 0
    plots.plot_airfoil_geometry(coords, pm_x_ac, X_cp_target, alpha_target, n_panels, os.path.join(specific_dir, f'4_Airfoil_Geometry_AC_CP.png'))
    
    # Plot 7: Cp Vectors at Target Alpha
    plots.plot_cp_vectors(coords, xc_t, yc_t, Cp_t, alpha_target, n_panels, os.path.join(specific_dir, f'7_Cp_Vectors_Alpha_{alpha_target}.png'))
    
    print(f"All plots generated successfully in folder: {specific_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Panel Method Simulator")
    parser.add_argument("--alpha", type=float, default=config.DEFAULT_ALPHA, help="Target angle of attack")
    parser.add_argument("--panels", type=int, default=config.DEFAULT_PANELS, help="Panels per surface")
    args = parser.parse_args()
    
    run_analysis(args.alpha, args.panels)
