import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import differential_evolution

# ============================================================================
# USER PARAMETERS
# ============================================================================
# Constraint parameters (can be customized)
C_MIN = 0.000001               # Minimum capacitance (F)
C_MAX = 0.0003                # Maximum capacitance (F)
MAX_TIME = 3.0              # Maximum charging time (seconds)
MIN_VOLTAGE = 3.3           # Minimum voltage (V)
MAX_VOLTAGE = 3.5           # Maximum voltage (V)
R = 1.0                     # Charging resistance (ohms)
VOLTAGE_TOL = 1e-9          # Numerical tolerance for asymptotic voltage limit
PENALTY = 1e10

# ============================================================================
# OPTIMIZATION PROBLEM DEFINITION
# ============================================================================
# Objective: Maximize E = 0.5*C*V^2
# Decision Variables: C, V, t
# Constraints:
#   - t <= MAX_TIME seconds
#   - MIN_VOLTAGE <= V <= MAX_VOLTAGE
#   - V = MAX_VOLTAGE*(1 - exp(-t/(R*C)))
# ============================================================================

def voltage_constraint(t, C):
    """Calculate voltage V from the exponential charging equation."""
    return MAX_VOLTAGE * (1 - np.exp(-t / (R * C)))

def energy_objective(C, V):
    """Calculate energy E = 0.5*C*V^2."""
    return 0.5 * C * V**2

def check_feasibility(C, t):
    """Check if a point satisfies all constraints."""
    if C < C_MIN or C > C_MAX or t < 0 or t > MAX_TIME:
        return False
    V = voltage_constraint(t, C)
    return MIN_VOLTAGE <= V <= MAX_VOLTAGE + VOLTAGE_TOL

def negative_energy(params):
    """Objective function for minimization (negative energy since we minimize)."""
    C, t = params
    
    # Check bounds explicitly
    if C < C_MIN or C > C_MAX or t < 0 or t > MAX_TIME:
        return PENALTY
    
    # Calculate V from constraint
    V = voltage_constraint(t, C)
    
    # Check V constraints
    if V < MIN_VOLTAGE or V > MAX_VOLTAGE + VOLTAGE_TOL:
        return PENALTY
    
    # Return negative energy (we minimize, so negate for maximization)
    E = energy_objective(C, V)
    return -E

# ============================================================================
# OPTIMIZATION USING DIFFERENTIAL EVOLUTION (Global Optimization)
# ============================================================================
print("Optimizing the capacitor charging problem...")
print("=" * 70)

# Define bounds: C in [C_MIN, C_MAX], t in [0, MAX_TIME].
# The lower end matters here because R*C is sub-millisecond for the current values.
bounds = [(C_MIN, C_MAX), (0.0, MAX_TIME)]

# Use differential evolution for global optimization
result = differential_evolution(negative_energy, bounds, seed=42, maxiter=1000, 
                               atol=1e-10, tol=1e-10)

boundary_params = np.array([C_MAX, MAX_TIME])
boundary_energy = negative_energy(boundary_params)

if boundary_energy <= result.fun:
    # Energy is monotonic in both C and t for this RC charging model.
    # The boundary point avoids arbitrary times when voltage is numerically saturated.
    C_opt, t_opt = boundary_params
else:
    C_opt = result.x[0]
    t_opt = result.x[1]

V_opt = voltage_constraint(t_opt, C_opt)
E_opt = energy_objective(C_opt, V_opt)
is_feasible = check_feasibility(C_opt, t_opt)
selected_objective = negative_energy(np.array([C_opt, t_opt]))
t_min_for_min_voltage = -R * C_opt * np.log(1 - MIN_VOLTAGE / MAX_VOLTAGE)

if selected_objective >= PENALTY or not is_feasible:
    raise RuntimeError(
        "No feasible optimum was found. Check the voltage/time/capacitance limits."
    )

print(f"\nConstraint Parameters:")
print(f"  Capacitance Range: {C_MIN} - {C_MAX} F")
print(f"  Max Time: {MAX_TIME} s")
print(f"  Min Voltage: {MIN_VOLTAGE} V")
print(f"  Max Voltage: {MAX_VOLTAGE} V")
print(f"  Charging Resistance: {R} ohm")
print(f"\nOptimal Capacitance (C): {C_opt:.6f} F")
print(f"Optimal Time (t): {t_opt:.6f} s")
print(f"Optimal Voltage (V): {V_opt:.6f} V")
print(f"Maximum Energy (E): {E_opt:.6f} J")
print(f"Minimum time to reach {MIN_VOLTAGE} V at C_opt: {t_min_for_min_voltage:.9f} s")
print(f"Feasibility: {is_feasible}")
print("=" * 70)

# ============================================================================
# PLOTTING - INDIVIDUAL FIGURES
# ============================================================================

# Create a 2D grid for visualization
C_range = np.linspace(C_MIN, C_MAX, 100)
t_range = np.linspace(0.0, MAX_TIME, 100)
C_grid, t_grid = np.meshgrid(C_range, t_range)

# Calculate V and E for each point
V_grid = voltage_constraint(t_grid, C_grid)
E_grid = energy_objective(C_grid, V_grid)

# Mask infeasible regions (where V constraints are violated)
feasible_mask = (V_grid >= MIN_VOLTAGE) & (V_grid <= MAX_VOLTAGE + VOLTAGE_TOL)
E_grid_masked = np.where(feasible_mask, E_grid, np.nan)

# -------- FIGURE 1: 3D Surface Plot of Energy --------
fig1 = plt.figure(figsize=(10, 8))
ax1 = fig1.add_subplot(111, projection='3d')
surf = ax1.plot_surface(C_grid, t_grid, E_grid_masked, cmap='viridis', alpha=0.8)
ax1.scatter([C_opt], [t_opt], [E_opt], color='red', s=150, marker='o', 
            label=f'Optimal: E={E_opt:.2f}J', zorder=5)
ax1.set_xlabel('Capacitance C (F)', fontsize=12, fontweight='bold')
ax1.set_ylabel('Time t (s)', fontsize=12, fontweight='bold')
ax1.set_zlabel('Energy E (J)', fontsize=12, fontweight='bold')
ax1.set_title('3D Energy Surface', fontsize=14, fontweight='bold')
ax1.legend(fontsize=11)
fig1.colorbar(surf, ax=ax1, shrink=0.6, label='Energy (J)')
plt.tight_layout()
plt.savefig('01_3D_Energy_Surface.png', dpi=300, bbox_inches='tight')
print("Saved: 01_3D_Energy_Surface.png")

# -------- FIGURE 2: Contour Plot of Energy --------
fig2, ax2 = plt.subplots(figsize=(10, 8))
contour = ax2.contourf(C_grid, t_grid, E_grid_masked, levels=20, cmap='viridis')
contour_lines = ax2.contour(C_grid, t_grid, E_grid_masked, levels=10, colors='black', alpha=0.3, linewidths=0.5)
ax2.clabel(contour_lines, inline=True, fontsize=9)
ax2.scatter([C_opt], [t_opt], color='red', s=200, marker='*', 
            label=f'Optimal: C={C_opt:.4f}F, t={t_opt:.4f}s', zorder=5, edgecolors='white', linewidths=2)
ax2.set_xlabel('Capacitance C (F)', fontsize=12, fontweight='bold')
ax2.set_ylabel('Time t (s)', fontsize=12, fontweight='bold')
ax2.set_title('Energy Contour Map', fontsize=14, fontweight='bold')
ax2.legend(fontsize=11, loc='best')
fig2.colorbar(contour, ax=ax2, label='Energy (J)')
ax2.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('02_Energy_Contour_Map.png', dpi=300, bbox_inches='tight')
print("Saved: 02_Energy_Contour_Map.png")

# -------- FIGURE 3: Voltage Constraint Surface --------
fig3 = plt.figure(figsize=(10, 8))
ax3 = fig3.add_subplot(111, projection='3d')
surf_V = ax3.plot_surface(C_grid, t_grid, V_grid, cmap='coolwarm', alpha=0.8)
ax3.scatter([C_opt], [t_opt], [V_opt], color='red', s=150, marker='o', 
            label=f'Optimal: V={V_opt:.4f}V', zorder=5)
ax3.set_xlabel('Capacitance C (F)', fontsize=12, fontweight='bold')
ax3.set_ylabel('Time t (s)', fontsize=12, fontweight='bold')
ax3.set_zlabel('Voltage V (V)', fontsize=12, fontweight='bold')
ax3.set_title(f'Voltage from Constraint V={MAX_VOLTAGE}(1-e^(-t/(R*C)))', fontsize=14, fontweight='bold')
ax3.legend(fontsize=11)
fig3.colorbar(surf_V, ax=ax3, shrink=0.6, label='Voltage (V)')
plt.tight_layout()
plt.savefig('03_Voltage_Constraint_Surface.png', dpi=300, bbox_inches='tight')
print("Saved: 03_Voltage_Constraint_Surface.png")

# -------- FIGURE 4: Energy vs Time (at optimal C) --------
fig4, ax4 = plt.subplots(figsize=(10, 7))
t_values = np.linspace(0.0, MAX_TIME, 500)
E_values = []
V_values = []
feasible_t = []
feasible_E = []

for t in t_values:
    V = voltage_constraint(t, C_opt)
    if MIN_VOLTAGE <= V <= MAX_VOLTAGE + VOLTAGE_TOL:
        E = energy_objective(C_opt, V)
        feasible_t.append(t)
        feasible_E.append(E)
    E_values.append(energy_objective(C_opt, V))
    V_values.append(V)

ax4.plot(t_values, E_values, 'b-', linewidth=3, label='Energy E(t)')
ax4.fill_between(feasible_t, 0, feasible_E, alpha=0.3, color='green', label='Feasible region')
ax4.scatter([t_opt], [E_opt], color='red', s=200, marker='*', zorder=5, 
            label=f'Optimal: t={t_opt:.4f}s, E={E_opt:.4f}J', edgecolors='darkred', linewidths=1.5)
ax4.axvline(x=MAX_TIME, color='purple', linestyle='--', linewidth=2, label=f't_max={MAX_TIME}s')
ax4.set_xlabel('Time t (s)', fontsize=12, fontweight='bold')
ax4.set_ylabel('Energy E (J)', fontsize=12, fontweight='bold')
ax4.set_title(f'Energy vs Time (at C={C_opt:.4f}F)', fontsize=14, fontweight='bold')
ax4.legend(fontsize=11, loc='best')
ax4.grid(True, alpha=0.4)
plt.tight_layout()
plt.savefig('04_Energy_vs_Time.png', dpi=300, bbox_inches='tight')
print("Saved: 04_Energy_vs_Time.png")

# -------- FIGURE 5: Voltage vs Time (at optimal C) --------
fig5, ax5 = plt.subplots(figsize=(10, 7))
ax5.plot(t_values, V_values, 'g-', linewidth=3, label='Voltage V(t)')
ax5.axhline(y=MIN_VOLTAGE, color='red', linestyle='--', linewidth=2.5, label=f'V_min={MIN_VOLTAGE}V')
ax5.axhline(y=MAX_VOLTAGE, color='red', linestyle='--', linewidth=2.5, label=f'V_max={MAX_VOLTAGE}V')
ax5.fill_between(t_values, MIN_VOLTAGE, MAX_VOLTAGE, alpha=0.15, color='green', label='Valid voltage range')
ax5.scatter([t_opt], [V_opt], color='red', s=200, marker='*', zorder=5, 
            label=f'Optimal: t={t_opt:.4f}s, V={V_opt:.4f}V', edgecolors='darkred', linewidths=1.5)
ax5.set_xlabel('Time t (s)', fontsize=12, fontweight='bold')
ax5.set_ylabel('Voltage V (V)', fontsize=12, fontweight='bold')
ax5.set_title(f'Voltage vs Time (at C={C_opt:.4f}F)', fontsize=14, fontweight='bold')
ax5.legend(fontsize=11, loc='best')
ax5.grid(True, alpha=0.4)
ax5.set_ylim([MIN_VOLTAGE - 0.5, MAX_VOLTAGE + 0.2])
plt.tight_layout()
plt.savefig('05_Voltage_vs_Time.png', dpi=300, bbox_inches='tight')
print("Saved: 05_Voltage_vs_Time.png")

# -------- FIGURE 6: Energy vs Capacitance --------
fig6, ax6 = plt.subplots(figsize=(10, 7))
C_values = np.linspace(C_MIN, C_MAX, 500)
E_C_values = []
feasible_C = []
feasible_E_C = []

for C in C_values:
    V = voltage_constraint(t_opt, C)
    if MIN_VOLTAGE <= V <= MAX_VOLTAGE + VOLTAGE_TOL:
        E = energy_objective(C, V)
        feasible_C.append(C)
        feasible_E_C.append(E)
    E_C_values.append(energy_objective(C, V))

ax6.plot(C_values, E_C_values, 'b-', linewidth=3, label='Energy E(C)')
ax6.fill_between(feasible_C, 0, feasible_E_C, alpha=0.3, color='green', label='Feasible region')
ax6.scatter([C_opt], [E_opt], color='red', s=200, marker='*', zorder=5, 
            label=f'Optimal: C={C_opt:.4f}F, E={E_opt:.4f}J', edgecolors='darkred', linewidths=1.5)
ax6.set_xlabel('Capacitance C (F)', fontsize=12, fontweight='bold')
ax6.set_ylabel('Energy E (J)', fontsize=12, fontweight='bold')
ax6.set_title(f'Energy vs Capacitance (at t={t_opt:.4f}s)', fontsize=14, fontweight='bold')
ax6.legend(fontsize=11, loc='best')
ax6.grid(True, alpha=0.4)
plt.tight_layout()
plt.savefig('06_Energy_vs_Capacitance.png', dpi=300, bbox_inches='tight')
print("Saved: 06_Energy_vs_Capacitance.png")

print("\nAll plots have been saved as individual figures!")
plt.show()

# ============================================================================
# SENSITIVITY ANALYSIS
# ============================================================================
print("\n" + "=" * 70)
print("SENSITIVITY ANALYSIS")
print("=" * 70)

# Sensitivity to capacitance
print("\nSensitivity to Capacitance (+/-10%):")
for delta in [-0.1, 0, 0.1]:
    C_test = C_opt * (1 + delta)
    V_test = voltage_constraint(t_opt, C_test)
    E_test = energy_objective(C_test, V_test)
    print(f"  C = {C_test:.6f}F -> E = {E_test:.6f}J (Delta = {(E_test-E_opt)/E_opt*100:.2f}%)")

# Sensitivity to time
print("\nSensitivity to Time (+/-10%):")
for delta in [-0.1, 0, 0.1]:
    t_test = t_opt * (1 + delta)
    if t_test <= MAX_TIME:
        V_test = voltage_constraint(t_test, C_opt)
        E_test = energy_objective(C_opt, V_test)
        print(f"  t = {t_test:.6f}s -> E = {E_test:.6f}J (Delta = {(E_test-E_opt)/E_opt*100:.2f}%)")
    else:
        print(f"  t = {t_test:.6f}s -> outside MAX_TIME constraint")

print("=" * 70)
