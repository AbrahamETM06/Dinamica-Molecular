import numpy as np
import matplotlib.pyplot as plt

#Parámetros del sistema en unidades reducidas
N_Particles = 64  #Número total de átomos
Density = 0.6     #Densidad reducida rho* = N/L^2
Temp_Init = 1.2   #Temperatura inicial deseada (en unidades de epsilon/kB)
DT = 0.005        #Paso de integración temporal (Delta t*)
N_Steps = 2000    #Número total de pasos Monte Carlo
RCUT = 2.5        #Radio de corte del potencial (r_c*)
RCUT_SQ = RCUT**2

#Tamaño de la caja de simulación 2D
L = np.sqrt(N_Particles / Density)
print(f"Tamaño de la caja L = {L:.3f} (en unidades sigma)")

def initialize_system(N, L, T_target):
    #posiciones en red bidimensional
    side = int(np.ceil(np.sqrt(N)))
    spacing = L / side
    x = np.linspace(spacing/2, L - spacing/2, side)
    y = np.linspace(spacing/2, L - spacing/2, side)
    X, Y = np.meshgrid(x, y)

    positions = np.vstack([X.flatten()[:N], Y.flatten()[:N]]).T

    #Velocidades aleatorias con distribución gaussiana (Maxwell-Boltzmann)
    velocities = np.random.randn(N, 2)

    #Eliminar momento lineal neto (drift del centro de masa)
    velocities -= np.mean(velocities, axis=0)

    #Escalar velocidades a la temperatura objetivo: <v^2> = 2 * k_B * T / m (en 2D)
    current_T = 0.5 * np.mean(np.sum(velocities**2, axis=1))
    scale = np.sqrt(T_target / current_T)
    velocities *= scale

    return positions, velocities
positions , velocities = initialize_system(N_Particles, L, Temp_Init)

def compute_forces_and_potential(pos, L, r_cut_sq):
    N = len(pos)
    forces = np.zeros_like(pos)
    U_total = 0.0
    
    for i in range(N - 1):
        # Vectores separación i -> j para todos los j > i
        dr = pos[i] - pos[i+1:]
        
        # Aplicar convención de imagen mínima
        dr -= L * np.round(dr / L)
        
        # Distancia al cuadrado
        r2 = np.sum(dr**2, axis=1)
        
        # Filtrar parejas dentro del radio de corte r_c
        mask = r2 < r_cut_sq
        r2_masked = r2[mask]
        dr_masked = dr[mask]
        
        inv_r2 = 1.0 / r2_masked
        inv_r6 = inv_r2**3
        inv_r12 = inv_r6**2
        
        # Potencial Lennard-Jones LJ (4 * (r^-12 - r^-6))
        U_total += np.sum(4.0 * (inv_r12 - inv_r6))
        
        # Magnitud de la fuerza / r: F_mag = 48 * (r^-14 - 0.5 * r^-8)
        f_over_r = 48.0 * (inv_r12 - 0.5 * inv_r6) * inv_r2
        
        # Componentes de fuerza f_vec = (f/r) * dr
        f_vecs = f_over_r[:, np.newaxis] * dr_masked
        
        # Tercera Ley de Newton: F_ij = -F_ji
        forces[i] += np.sum(f_vecs, axis=0)
        forces[i+1:][mask] -= f_vecs
        
    return forces, U_total

# Inicializar fuerzas y aceleraciones en t = 0
forces, U_curr = compute_forces_and_potential(positions, L, RCUT_SQ)
accelerations = forces  # masa m* = 1

# Historial para observables
history_E_kin = []
history_E_pot = []
history_E_tot = []
history_Temp  = []

print("Ejecutando simulación de Dinámica Molecular...")

for step in range(N_Steps):
    # 1. Actualizar posiciones (Velocity Verlet paso 1)
    positions += velocities * DT + 0.5 * accelerations * (DT**2)
    
    # Mantener partículas dentro de la caja [0, L)
    positions = np.mod(positions, L)
    
    # 2. Guardar aceleración previa
    acc_old = accelerations.copy()
    
    # 3. Calcular nuevas fuerzas en r(t + dt)
    forces, U_curr = compute_forces_and_potential(positions, L, RCUT_SQ)
    accelerations = forces
    
    # 4. Actualizar velocidades (Velocity Verlet paso 2)
    velocities += 0.5 * (acc_old + accelerations) * DT
    
    # 5. Medir observables
    E_kin = 0.5 * np.sum(velocities**2)
    E_pot = U_curr
    E_tot = E_kin + E_pot
    T_inst = E_kin / N_Particles  # En 2D: E_k/N = k_B * T
    
    history_E_kin.append(E_kin / N_Particles)
    history_E_pot.append(E_pot / N_Particles)
    history_E_tot.append(E_tot / N_Particles)
    history_Temp.append(T_inst)

print("Simulación completada con éxito.")

steps = np.arange(N_Steps) * DT

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Gráfica 1: Energías por partícula
axes[0].plot(steps, history_E_kin, label="Energía Cinética $e_k$", color="firebrick", alpha=0.8)
axes[0].plot(steps, history_E_pot, label="Energía Potencial $e_p$", color="navy", alpha=0.8)
axes[0].plot(steps, history_E_tot, label="Energía Total $e_{tot}$", color="black", linewidth=2)
axes[0].set_xlabel("Tiempo Reducido $t^*$")
axes[0].set_ylabel("Energía por Partícula ($\epsilon$)")
axes[0].set_title("Conservación de Energía (Ensamble NVE)")
axes[0].legend()
axes[0].grid(True, linestyle=":", alpha=0.6)

# Gráfica 2: Fluctución de Temperatura
axes[1].plot(steps, history_Temp, color="darkgreen", alpha=0.7)
axes[1].axhline(np.mean(history_Temp[500:]), color="red", linestyle="--", 
                label=f"T promedio = {np.mean(history_Temp[500:]):.3f}")
axes[1].set_xlabel("Tiempo Reducido $t^*$")
axes[1].set_ylabel("Temperatura Instantánea $T^*$")
axes[1].set_title("Evolución de la Temperatura")
axes[1].legend()
axes[1].grid(True, linestyle=":", alpha=0.6)

plt.tight_layout()
plt.show()

def compute_rdf(pos, L, n_bins=100, r_max=None):
    if r_max is None:
        r_max = L / 2.0
        
    N = len(pos)
    dr_bin = r_max / n_bins
    hist = np.zeros(n_bins)
    
    for i in range(N - 1):
        dr = pos[i] - pos[i+1:]
        dr -= L * np.round(dr / L)
        distances = np.sqrt(np.sum(dr**2, axis=1))
        
        # Acumular distancias en el histograma
        in_range = distances[distances < r_max]
        bin_indices = (in_range / dr_bin).astype(int)
        for idx in bin_indices:
            hist[idx] += 2  # Contar par (i,j) y (j,i)
            
    # Normalización del histograma en 2D (Área del anillo differential 2*pi*r*dr)
    r = (np.arange(n_bins) + 0.5) * dr_bin
    area_shells = 2.0 * np.pi * r * dr_bin
    rho_ideal = N / (L**2)
    
    g_r = hist / (N * rho_ideal * area_shells)
    return r, g_r

r_axis, g_r = compute_rdf(positions, L, n_bins=80)

plt.figure(figsize=(7, 4.5))
plt.plot(r_axis, g_r, color="purple", lw=2)
plt.axhline(1.0, color="gray", linestyle="--", alpha=0.7)
plt.xlabel("Distancia $r^*$ ($\sigma$)")
plt.ylabel("Distribución Radial $g(r)$")
plt.title("Función de Distribución Radial $g(r)$ del Fluido LJ")
plt.grid(True, linestyle=":", alpha=0.6)
plt.show()