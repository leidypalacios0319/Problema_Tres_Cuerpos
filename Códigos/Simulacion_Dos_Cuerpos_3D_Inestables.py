import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib import gridspec

def simular_dos_cuerpos_3d_inestables(event=None):
    # ================================
    # 1. PARÁMETROS FÍSICOS Y CONDICIONES INICIALES
    # ================================
    G = 1.0     # Constante gravitacional (valor normalizado para simulación)
    m_a = 1.0   # Masa de la estrella (naranja)
    m_b = 1.0   # Masa del planeta (azul)
    m_c = 0.0   # Cuerpo no utilizado en esta simulación

    # Posiciones iniciales [x, y, z] (configuración inestable)
    r_a0 = np.array([-0.5,  0.0,  0.1])
    r_b0 = np.array([ 0.5,  0.0, -0.1])
    r_c0 = np.zeros(3)

    # Velocidades iniciales [vx, vy, vz] (desequilibradas para inestabilidad)
    v_a0 = np.array([0.0,  0.3, -0.5])
    v_b0 = np.array([0.0, -0.3,  0.05])
    v_c0 = np.zeros(3)

    # Estado inicial concatenado
    y0 = np.concatenate((r_a0, v_a0, r_b0, v_b0, r_c0, v_c0))

    # ================================
    # 2. FUNCIONES FÍSICAS
    # ================================
    def energia_cinetica(m, v):
        return 0.5 * m * np.dot(v, v)

    def energia_potencial(m1, m2, r1, r2):
        dist = np.linalg.norm(r2 - r1)
        return -G * m1 * m2 / dist if dist != 0 else 0.0

    def momento_angular(m, r, v):
        return m * np.cross(r, v)

    def derivadas(t, y):
        r_a, v_a = y[0:3], y[3:6]
        r_b, v_b = y[6:9], y[9:12]
        r_ab = r_b - r_a
        dist3 = np.linalg.norm(r_ab)**3 if np.linalg.norm(r_ab) != 0 else np.inf
        a_a = G * m_b * r_ab / dist3
        a_b = -G * m_a * r_ab / dist3
        return np.concatenate((v_a, a_a, v_b, a_b, np.zeros(6)))

    def rk4_step(f, t, y, dt):
        k1 = f(t, y)
        k2 = f(t + dt/2, y + dt/2 * k1)
        k3 = f(t + dt/2, y + dt/2 * k2)
        k4 = f(t + dt, y + dt * k3)
        return y + dt/6 * (k1 + 2*k2 + 2*k3 + k4)

    # ================================
    # 3. SIMULACIÓN TEMPORAL
    # ================================
    dt = 0.01          # Paso de tiempo
    t_final = 50       # Tiempo total simulado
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
        Ec = energia_cinetica(m_a, v_a) + energia_cinetica(m_b, v_b)
        Ep = energia_potencial(m_a, m_b, r_a, r_b)
        Em_traj.append(Ec + Ep)
        L_total_traj.append(np.linalg.norm(
            momento_angular(m_a, r_a, v_a) + momento_angular(m_b, r_b, v_b)
        ))
        y = rk4_step(derivadas, t, y, dt)
        t += dt

    r_a_traj = np.array(r_a_traj)
    r_b_traj = np.array(r_b_traj)
    time = np.arange(N) * dt

    # ================================
    # 4. ANIMACIÓN Y VISUALIZACIÓN
    # ================================
    fig = plt.figure(figsize=(14, 6))
    gs = gridspec.GridSpec(2, 2, width_ratios=[2, 1], height_ratios=[1, 1])

    ax1 = fig.add_subplot(gs[:, 0], projection='3d')
    ax1.set_title("Comportamiento de dos cuerpos en 3D inestables", fontsize=12)
    ax1.set_xlim(-1, 1)
    ax1.set_ylim(-1, 1)
    ax1.set_zlim(-1, 1)
    ax1.set_xlabel("x")
    ax1.set_ylabel("y")
    ax1.set_zlabel("z")

    # Trayectorias y leyenda
    ax1.plot(r_a_traj[:,0], r_a_traj[:,1], r_a_traj[:,2], color='orange', alpha=0.4, label='Estrella')
    ax1.plot(r_b_traj[:,0], r_b_traj[:,1], r_b_traj[:,2], color='blue', alpha=0.4, label='Planeta')
    p_a, = ax1.plot([], [], [], 'yo', markersize=10, label="Estrella (amarillo)")
    p_b, = ax1.plot([], [], [], 'bo', markersize=6, label="Planeta (azul)")
    ax1.legend(loc='upper left')

    # Recuadro con condiciones iniciales
    condiciones_texto = (
        f"Condiciones iniciales:\n"
        f"Paso de tiempo: {dt} unidades\n"
        f"Duración: {t_final} unidades\n"
        f"m_estrella: {m_a} u.m.\n"
        f"m_planeta: {m_b} u.m.\n"
        f"r_a0: {r_a0.tolist()}\n"
        f"r_b0: {r_b0.tolist()}\n"
        f"v_a0: {v_a0.tolist()}\n"
        f"v_b0: {v_b0.tolist()}"
    )
    ax1.text2D(0.02, 0.02, condiciones_texto, transform=ax1.transAxes, fontsize=8,
               bbox=dict(boxstyle="round", facecolor='white', edgecolor='gray', alpha=0.8))

    ax2 = fig.add_subplot(gs[0, 1])
    line1, = ax2.plot([], [], 'r-', label="Energía Mecánica Total (J)")
    ax2.set_xlim(0, time[-1])
    ax2.set_ylim(min(Em_traj)*0.95, max(Em_traj)*1.05)
    ax2.set_ylabel("Energía (J)")
    ax2.set_title("Energía Mecánica Total")
    ax2.legend()

    ax3 = fig.add_subplot(gs[1, 1])
    line2, = ax3.plot([], [], 'b-', label="Momento Angular Total (kg·m²/s)")
    ax3.set_xlim(0, time[-1])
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
        line1.set_data(time[:i], Em_traj[:i])
        line2.set_data(time[:i], L_total_traj[:i])
        return p_a, p_b, line1, line2

    ani = animation.FuncAnimation(fig, update, frames=range(0, N, 10),
                                  init_func=init, blit=True, interval=20)

    plt.tight_layout()
    plt.show()