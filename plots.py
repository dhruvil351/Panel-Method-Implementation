import numpy as np
import matplotlib.pyplot as plt
import config

def plot_cl_vs_alpha(alphas, cls, n_panels, pm_a0, pm_alpha_L0, tat_a0, tat_alpha_L0, filename):
    plt.figure(figsize=(8, 6))
    plt.plot(alphas, cls, 'k-o', linewidth=2, markersize=6, label=f'Panel Method (N={n_panels})')
    tat_cl_line = tat_a0 * np.radians(alphas - tat_alpha_L0)
    plt.plot(alphas, tat_cl_line, 'r--', linewidth=2, label='Thin Airfoil Theory')
    plt.axhline(0, color='gray', linestyle='-', linewidth=0.5)
    plt.axvline(0, color='gray', linestyle='-', linewidth=0.5)
    
    text_str = f"Lift Curve Slope: {pm_a0:.3f} per rad\nZero Lift Angle: {pm_alpha_L0:.2f} deg"
    plt.text(0.05, 0.95, text_str, transform=plt.gca().transAxes, fontsize=12,
             verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
             
    plt.xlabel(r'$\alpha$ (degrees)')
    plt.ylabel(r'$C_L$')
    plt.title(f'Lift Coefficient vs Angle of Attack (N={n_panels})')
    plt.grid(True)
    plt.legend()
    plt.savefig(filename, dpi=config.PLOT_DPI)
    plt.close()

def plot_cp_distribution(xc, Cp, alpha_target, n_panels, filename):
    plt.figure(figsize=(8, 6))
    plt.plot(xc[:n_panels], Cp[:n_panels], 'r-', linewidth=2, label=r'Lower Surface')
    plt.plot(xc[n_panels:], Cp[n_panels:], 'r--', linewidth=2, label=r'Upper Surface')
    plt.gca().invert_yaxis()
    plt.xlabel('x/c')
    plt.ylabel(r'$C_p$')
    plt.title(f'Pressure Distribution at $\\alpha = {alpha_target}^\\circ$ (N={n_panels})')
    plt.grid(True)
    plt.legend()
    plt.savefig(filename, dpi=config.PLOT_DPI)
    plt.close()

def plot_airfoil_geometry(coords, pm_x_ac, X_cp_target, alpha_target, n_panels, filename):
    rot_angle = np.radians(-alpha_target)
    cos_a = np.cos(rot_angle)
    sin_a = np.sin(rot_angle)
    
    x_geom_rot = coords[:,0] * cos_a - coords[:,1] * sin_a
    y_geom_rot = coords[:,0] * sin_a + coords[:,1] * cos_a
    
    plt.figure(figsize=(10, 4))
    plt.plot(x_geom_rot, y_geom_rot, 'k-', linewidth=1.5, label='Airfoil')
    
    ac_x_rot = pm_x_ac * cos_a
    ac_y_rot = pm_x_ac * sin_a
    cp_x_rot = X_cp_target * cos_a
    cp_y_rot = X_cp_target * sin_a
    
    plt.plot(ac_x_rot, ac_y_rot, 'go', markersize=8, label=f'Aerodynamic Center (x/c={pm_x_ac:.3f})')
    plt.plot(cp_x_rot, cp_y_rot, 'mo', markersize=8, label=f'Center of Pressure ($\\alpha={alpha_target}^\\circ$, x/c={X_cp_target:.3f})')
    
    flow_y = np.linspace(-0.3, 0.3, 5)
    for fy in flow_y:
        plt.arrow(-0.2, fy, 0.15, 0, head_width=0.02, head_length=0.03, fc='blue', ec='blue', alpha=0.3)
    plt.text(-0.2, 0.35, 'Freestream Velocity', color='blue', alpha=0.6, fontsize=10)
    
    plt.axis('equal')
    plt.xlabel('x/c')
    plt.ylabel('y/c')
    plt.title(f'Airfoil Geometry with AC and CP ($\\alpha={alpha_target}^\\circ$, N={n_panels})')
    plt.legend(loc='best')
    plt.grid(True)
    plt.savefig(filename, dpi=config.PLOT_DPI)
    plt.close()

def plot_cp_vectors(coords, xc, yc, Cp, alpha_target, n_panels, filename):
    rot_angle = np.radians(-alpha_target)
    cos_a = np.cos(rot_angle)
    sin_a = np.sin(rot_angle)
    
    x_geom_rot = coords[:,0] * cos_a - coords[:,1] * sin_a
    y_geom_rot = coords[:,0] * sin_a + coords[:,1] * cos_a
    
    plt.figure(figsize=(12, 5))
    plt.plot(x_geom_rot, y_geom_rot, 'k-', linewidth=2, label='Airfoil')
    
    dx = coords[1:, 0] - coords[:-1, 0]
    dy = coords[1:, 1] - coords[:-1, 1]
    S = np.sqrt(dx**2 + dy**2)
    nx = -dy / S
    ny = dx / S
    
    U = -Cp * nx
    V = -Cp * ny
    
    xc_rot = xc * cos_a - yc * sin_a
    yc_rot = xc * sin_a + yc * cos_a
    
    U_rot = U * cos_a - V * sin_a
    V_rot = U * sin_a + V * cos_a
    
    flow_y = np.linspace(-0.3, 0.3, 5)
    for fy in flow_y:
        plt.arrow(-0.2, fy, 0.15, 0, head_width=0.02, head_length=0.03, fc='blue', ec='blue', alpha=0.3)
    
    scale_factor = 10
    q = plt.quiver(xc_rot, yc_rot, U_rot, V_rot, Cp, cmap='coolwarm', scale=scale_factor, scale_units='xy', angles='xy', width=0.003)
    plt.colorbar(q, label=r'$C_p$ Magnitude')
    
    # Dynamically scale plot limits to ensure arrows fit on screen
    tip_x = xc_rot + U_rot / scale_factor
    tip_y = yc_rot + V_rot / scale_factor
    
    min_x = min(np.min(x_geom_rot), np.min(tip_x))
    max_x = max(np.max(x_geom_rot), np.max(tip_x))
    min_y = min(np.min(y_geom_rot), np.min(tip_y))
    max_y = max(np.max(y_geom_rot), np.max(tip_y))
    
    # Add a 10% padding based on the total width/height
    pad_x = (max_x - min_x) * 0.1
    pad_y = (max_y - min_y) * 0.1
    
    plt.xlim(min_x - pad_x, max_x + pad_x)
    plt.ylim(min_y - pad_y, max_y + pad_y)
    
    plt.axis('equal')
    plt.xlabel('x/c')
    plt.ylabel('y/c')
    plt.title(f'Pressure Coefficient ($C_p$) Vectors at $\\alpha = {alpha_target}^\\circ$ (N={n_panels})')
    plt.grid(True)
    plt.savefig(filename, dpi=config.PLOT_DPI)
    plt.close()

def plot_combined_cp(cp_results, alpha, filename):
    fig_cp, ax_cp = plt.subplots(figsize=(10, 6))
    colors = plt.cm.viridis(np.linspace(0, 1, len(cp_results)))
    
    for i, (n_p, xc_p, Cp_p) in enumerate(cp_results):
        ax_cp.plot(xc_p[:n_p], Cp_p[:n_p], color=colors[i], linestyle='-', linewidth=1.5, label=f'N = {n_p}')
        ax_cp.plot(xc_p[n_p:], Cp_p[n_p:], color=colors[i], linestyle='--', linewidth=1.5)
        
    ax_cp.invert_yaxis()
    ax_cp.set_xlabel('x/c')
    ax_cp.set_ylabel(r'$C_p$')
    ax_cp.set_title(f'Combined Pressure Distribution vs Panels ($\\alpha = {alpha}^\\circ$)')
    ax_cp.grid(True)
    # Put legend below to avoid crowding if there are many entries
    ax_cp.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=5)
    fig_cp.tight_layout()
    fig_cp.savefig(filename, dpi=config.PLOT_DPI)
    plt.show()

def plot_circulation_convergence(panel_counts, circulations, alpha, filename):
    plt.figure(figsize=(8, 6))
    plt.plot(panel_counts, circulations, 'b-s', linewidth=2, markersize=8)
    plt.xlabel('Number of Panels per Surface (N)')
    plt.ylabel(r'Circulation ($\Gamma$)')
    plt.title(f'Circulation Convergence vs Number of Panels ($\\alpha = {alpha}^\\circ$)')
    plt.grid(True)
    plt.savefig(filename, dpi=config.PLOT_DPI)
    plt.show()
