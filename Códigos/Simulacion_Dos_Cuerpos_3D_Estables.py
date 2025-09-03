import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib import gridspec

def simular_dos_cuerpos_3d_estables(event=None):
    # ================================
    # 1. PARÁMETROS FÍSICOS Y CONDICIONES INICIALES
    # ================================
    G = 6.67430e-11  # Constante de gravitación universal [m^3/kg/s^2]
    m_a = 1.989e30  # Estrella (ej. el Sol)
    m_b = 1.0e30    # Planeta (masa aumentada para mejor visualización)
    M = m_a + m_b
    d = 5.79e10     # Distancia entre los cuerpos [m]

    # Posiciones iniciales respecto al centro de masa
    r_a0 = -m_b / M * np.array([d, 0, 1e10])
    r_b0 =  m_a / M * np.array([d, 0, -1e10])
    r_ab = r_b0 - r_a0

    # Velocidad orbital circular e inclinación
    v_mag = np.sqrt(G * M / np.linalg.norm(r_ab))
    t_b = np.cross([0, 0, 1], r_ab)
    t_b = t_b / np.linalg.norm(t_b)

    # Velocidades iniciales (conservación del momento lineal)
    v_a0 = -m_b / M * v_mag * t_b
    v_b0 =  m_a / M * v_mag * t_b

    y0 = np.concatenate((r_a0, v_a0, r_b0, v_b0))

    # ================================
    # 2. FUNCIONES FÍSICAS
    # ================================
    def energia_cinetica(m, v): return 0.5 * m * np.dot(v, v)
    def energia_potencial(m1, m2, r1, r2): return -G * m1 * m2 / np.linalg.norm(r2 - r1)
    def momento_angular(m, r, v): return m * np.cross(r, v)

    def derivadas(t, y):
        r_a, v_a = y[0:3], y[3:6]
        r_b, v_b = y[6:9], y[9:12]
        r_ab = r_b - r_a
        dist3 = np.linalg.norm(r_ab)**3
        a_a = G * m_b * r_ab / dist3
        a_b = -G * m_a * r_ab / dist3
        return np.concatenate((v_a, a_a, v_b, a_b))

    def rk4_step(f, t, y, dt):
        k1 = f(t, y)
        k2 = f(t + dt/2, y + dt/2 * k1)
        k3 = f(t + dt/2, y + dt/2 * k2)
        k4 = f(t + dt, y + dt * k3)
        return y + dt/6 * (k1 + 2*k2 + 2*k3 + k4)

    # ================================
    # 3. SIMULACIÓN TEMPORAL
    # ================================
    dt = 60 * 60               # Paso de tiempo: 1 hora [s]
    t_final = 200 * 24 * 3600  # Duración: 200 días [s]
    N = int(t_final / dt)

    t = 0
    y = y0.copy()
    r_a_traj, r_b_traj = [], []
    Em_traj, L_total_traj = [], []

    for _ in range(N):
        r_a, v_a = y[0:3], y[3:6]
        r_b, v_b = y[6:9], y[9:12]

        r_a_traj.append(r_a)
        r_b_traj.append(r_b)

        Em = energia_cinetica(m_a, v_a) + energia_cinetica(m_b, v_b) + energia_potencial(m_a, m_b, r_a, r_b)
        L = momento_angular(m_a, r_a, v_a) + momento_angular(m_b, r_b, v_b)

        Em_traj.append(Em)
        L_total_traj.append(np.linalg.norm(L))

        y = rk4_step(derivadas, t, y, dt)
        t += dt

    r_a_traj = np.array(r_a_traj)
    r_b_traj = np.array(r_b_traj)
    time_days = np.arange(N) * dt / (24*3600)

    # ================================
    # 4. ANIMACIÓN Y VISUALIZACIÓN
    # ================================
    fig = plt.figure(figsize=(14, 6))
    gs = gridspec.GridSpec(2, 2, width_ratios=[2, 1], height_ratios=[1, 1])

    ax1 = fig.add_subplot(gs[:, 0], projection='3d')
    ax1.set_title("Comportamiento de dos cuerpos en 3D estable", fontsize=12)
    ax1.set_xlim(-1e11, 1e11)
    ax1.set_ylim(-1e11, 1e11)
    ax1.set_zlim(-2e10, 2e10)
    ax1.set_xlabel("x [m]")
    ax1.set_ylabel("y [m]")
    ax1.set_zlabel("z [m]")

    ax1.plot(r_a_traj[:,0], r_a_traj[:,1], r_a_traj[:,2], 'orange', alpha=0.4, label='Estrella')
    ax1.plot(r_b_traj[:,0], r_b_traj[:,1], r_b_traj[:,2], 'blue', alpha=0.4, label='Planeta')
    p_a, = ax1.plot([], [], [], 'yo', markersize=10, label='Estrella (amarillo)')
    p_b, = ax1.plot([], [], [], 'bo', markersize=6, label='Planeta (azul)')
    ax1.legend(loc='upper left')

    # Información de condiciones iniciales
    condiciones_texto = (
        f"Condiciones iniciales:\n"
        f"Paso de tiempo: {dt/3600:.0f} h\n"
        f"Duración: {t_final/86400:.0f} días\n"
        f"m_estrella: {m_a:.2e} kg\n"
        f"m_planeta: {m_b:.2e} kg\n"
        f"Distancia inicial: {np.linalg.norm(r_ab):.2e} m\n"
        f"v_inicial_relativa: {v_mag:.2e} m/s"
    )
    ax1.text2D(0.02, 0.02, condiciones_texto, transform=ax1.transAxes, fontsize=8,
               bbox=dict(boxstyle="round", facecolor='white', edgecolor='gray', alpha=0.8))

    ax2 = fig.add_subplot(gs[0, 1])
    line1, = ax2.plot([], [], 'r-', label="Energía Mecánica Total (J)")
    ax2.set_xlim(0, time_days[-1])
    ax2.set_ylim(min(Em_traj)*0.95, max(Em_traj)*1.05)
    ax2.set_title("Energía Mecánica Total")
    ax2.legend()

    ax3 = fig.add_subplot(gs[1, 1])
    line2, = ax3.plot([], [], 'b-', label="Momento Angular Total (kg·m²/s)")
    ax3.set_xlim(0, time_days[-1])
    ax3.set_ylim(min(L_total_traj)*0.95, max(L_total_traj)*1.05)
    ax3.set_xlabel("Tiempo (días)")
    ax3.set_ylabel("Momento Angular")
    ax3.set_title("Momento Angular Total")
    ax3.legend()

    def init():
        p_a.set_data([], []); p_a.set_3d_properties([])
        p_b.set_data([], []); p_b.set_3d_properties([])
        line1.set_data([], []); line2.set_data([], [])
        return p_a, p_b, line1, line2

    def update(i):
        p_a.set_data([r_a_traj[i,0]], [r_a_traj[i,1]])
        p_a.set_3d_properties([r_a_traj[i,2]])
        p_b.set_data([r_b_traj[i,0]], [r_b_traj[i,1]])
        p_b.set_3d_properties([r_b_traj[i,2]])
        line1.set_data(time_days[:i], Em_traj[:i])
        line2.set_data(time_days[:i], L_total_traj[:i])
        return p_a, p_b, line1, line2

    ani = animation.FuncAnimation(fig, update, frames=range(0, N, 40),
                                  init_func=init, blit=True, interval=10)

    plt.tight_layout()
    plt.show()