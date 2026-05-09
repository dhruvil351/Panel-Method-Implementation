import numpy as np
from scipy.integrate import trapezoid

def custom_solver(A, b):
    """Gaussian elimination with partial pivoting (to avoid using np.linalg.solve)."""
    n = len(b)
    A = A.copy()
    b = b.copy()
    for i in range(n):
        max_row = i + np.argmax(np.abs(A[i:, i]))
        if i != max_row:
            A[[i, max_row]] = A[[max_row, i]]
            b[[i, max_row]] = b[[max_row, i]]
        for j in range(i+1, n):
            factor = A[j, i] / A[i, i]
            A[j, i:] -= factor * A[i, i:]
            b[j] -= factor * b[i]
    x = np.zeros(n)
    for i in range(n-1, -1, -1):
        x[i] = (b[i] - np.dot(A[i, i+1:], x[i+1:])) / A[i, i]
    return x

def run_panel_method(coords, alpha_deg, V_inf=1.0):
    """
    Executes the Hess-Smith Panel Method for a given set of coordinates and angle of attack.
    Returns: Cl, Cm_le, Cm_c4, Cp, xc, yc, CN, circulation
    """
    x = coords[:, 0]
    y = coords[:, 1]
    N = len(x) - 1
    xc = (x[:-1] + x[1:]) / 2
    yc = (y[:-1] + y[1:]) / 2
    S = np.sqrt((x[1:] - x[:-1])**2 + (y[1:] - y[:-1])**2)
    theta = np.arctan2(y[1:] - y[:-1], x[1:] - x[:-1])
    
    nx = -np.sin(theta)
    ny = np.cos(theta)
    tx = np.cos(theta)
    ty = np.sin(theta)
    
    alpha = np.radians(alpha_deg)
    V_inf_x = V_inf * np.cos(alpha)
    V_inf_y = V_inf * np.sin(alpha)
    
    A_n = np.zeros((N, N))
    B_n = np.zeros((N, N))
    A_t = np.zeros((N, N))
    B_t = np.zeros((N, N))
    
    for i in range(N):
        for j in range(N):
            if i == j:
                A_n[i, j] = 0.5
                B_n[i, j] = 0.0
                A_t[i, j] = 0.0
                B_t[i, j] = 0.5
            else:
                dx = xc[i] - x[j]
                dy = yc[i] - y[j]
                xt = dx * np.cos(theta[j]) + dy * np.sin(theta[j])
                yt = -dx * np.sin(theta[j]) + dy * np.cos(theta[j])
                r1 = np.sqrt(xt**2 + yt**2)
                r2 = np.sqrt((xt - S[j])**2 + yt**2)
                us = (1.0 / (4 * np.pi)) * np.log(r1**2 / r2**2)
                dtheta = np.arctan2(yt * S[j], xt * (xt - S[j]) + yt**2)
                vs = dtheta / (2 * np.pi)
                uv = vs
                vv = -us
                Us = us * np.cos(theta[j]) - vs * np.sin(theta[j])
                Vs = us * np.sin(theta[j]) + vs * np.cos(theta[j])
                Uv = uv * np.cos(theta[j]) - vv * np.sin(theta[j])
                Vv = uv * np.sin(theta[j]) + vv * np.cos(theta[j])
                A_n[i, j] = Us * nx[i] + Vs * ny[i]
                B_n[i, j] = Uv * nx[i] + Vv * ny[i]
                A_t[i, j] = Us * tx[i] + Vs * ty[i]
                B_t[i, j] = Uv * tx[i] + Vv * ty[i]
                
    A_sys = np.zeros((N+1, N+1))
    b_sys = np.zeros(N+1)
    
    for i in range(N):
        A_sys[i, :N] = A_n[i, :]
        A_sys[i, N] = np.sum(B_n[i, :])
        b_sys[i] = -(V_inf_x * nx[i] + V_inf_y * ny[i])
        
    A_sys[N, :N] = A_t[0, :] + A_t[N-1, :]
    A_sys[N, N] = np.sum(B_t[0, :]) + np.sum(B_t[N-1, :])
    b_sys[N] = -(V_inf_x * (tx[0] + tx[N-1]) + V_inf_y * (ty[0] + ty[N-1]))
    
    sol = custom_solver(A_sys, b_sys)
    q = sol[:N]
    gamma = sol[N]
    
    Vt = np.zeros(N)
    for i in range(N):
        Vt[i] = (V_inf_x * tx[i] + V_inf_y * ty[i]) + np.sum(A_t[i, :] * q) + np.sum(B_t[i, :]) * gamma
        
    Cp = 1.0 - (Vt / V_inf)**2
    
    circulation = np.sum(Vt * S)
    Cl = 2 * circulation / V_inf
    
    # Nose-Up Positive convention for moments
    Cm_le = np.sum(Cp * (xc * ny - yc * nx) * S)
    Cm_c4 = np.sum(Cp * ((xc - 0.25) * ny - yc * nx) * S)
    CN = np.sum(-Cp * ny * S)
    
    return Cl, Cm_le, Cm_c4, Cp, xc, yc, CN, circulation

def thin_airfoil_theory(x_cos, y_up, y_low):
    """Calculate the theoretical lift curve and zero-lift angle using Thin Airfoil Theory."""
    yc = (y_up + y_low) / 2
    theta = np.linspace(0, np.pi, len(x_cos))
    
    dyc_dx = np.gradient(yc, x_cos)
    dyc_dx[0] = dyc_dx[1]
    dyc_dx[-1] = dyc_dx[-2]
    
    A0_int = trapezoid(dyc_dx, theta) / np.pi
    A1 = (2/np.pi) * trapezoid(dyc_dx * np.cos(theta), theta)
    A2 = (2/np.pi) * trapezoid(dyc_dx * np.cos(2*theta), theta)
    
    alpha_L0_rad = (1/np.pi) * trapezoid(dyc_dx * (np.cos(theta) - 1), theta)
    alpha_L0_deg = np.degrees(alpha_L0_rad)
    
    Cmc4_tat = (np.pi / 4) * (A2 - A1)
    
    return alpha_L0_deg, Cmc4_tat

def estimate_stall_angle(coords):
    """
    Empirically estimates the stall angle of attack.
    Since pure panel methods are inviscid, they cannot natively predict stall.
    This uses an empirical pressure gradient separation criterion: 
    When the suction peak (Cp_min) drops below a critical empirical threshold 
    (roughly -3.5 for a standard Reynolds number on a NACA 0012), 
    the adverse pressure gradient becomes too steep for the boundary layer to remain attached.
    """
    alphas_to_test = np.linspace(5, 25, 41) # Sweep from 5 to 25 degrees
    critical_cp_min = -6.0 # Empirical threshold for boundary layer separation (NACA 0012 stalls ~14 deg)
    
    for a in alphas_to_test:
        _, _, _, Cp, _, _, _, _ = run_panel_method(coords, a)
        if np.min(Cp) <= critical_cp_min:
            return a
            
    return None
