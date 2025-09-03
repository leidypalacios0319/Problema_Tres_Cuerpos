# simulaciones/simulacion_tres_cuerpos_2d.py
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib import gridspec

def simular_tres_cuerpos_2d_estables(event=None):
    # ================================
    # 1. CONSTANTES Y PARÁMETROS
    # ================================

    G = 6.67430e-11  # Constante de gravitación universal en m³/kg/s²

    # Masas de los cuerpos (en kilogramos)
    m_a = 1.9890e30   # Estrella
    m_b = 3.3011e23   # Planeta 1
    m_c = 4.8675e24   # Planeta 2

    # ================================
    # 2. CONDICIONES INICIALES FÍSICAS
    # ================================

    # Posiciones iniciales [m]
    r_a0 = np.array([0.0, 0.0, 0.0])                 # Estrella en el origen
    r_b0 = np.array([5.79e10, 0.0, 0.0])             # Planeta 1 en eje x
    r_c0 = np.array([0.0, 1.082e11, 0.0])            # Planeta 2 en eje y

    # Cálculo de velocidades orbitales (v = sqrt(G * M / r))
    v_b_mag = np.sqrt(G * m_a / np.linalg.norm(r_b0))  # Velocidad de Planeta 1
    v_c_mag = np.sqrt(G * m_a / np.linalg.norm(r_c0))  # Velocidad de Planeta 2

    # Dirección tangencial de la velocidad (perpendicular al radio)
    z_hat = np.array([0, 0, 1])  # Normal al plano orbital (eje Z)

    # Calculamos vectores unitarios tangenciales a la órbita
    t_b = np.cross(z_hat, r_b0) / np.linalg.norm(r_b0)  # Tangente para Planeta 1
    t_c = np.cross(z_hat, r_c0) / np.linalg.norm(r_c0)  # Tangente para Planeta 2

    # Velocidades iniciales [m/s]
    v_b0 = v_b_mag * t_b
    v_c0 = v_c_mag * t_c

    # Ajustamos la velocidad del Sol para que el momento lineal total sea cero
    v_a0 = - (m_b * v_b0 + m_c * v_c0) / m_a

    # Estado inicial concatenado: [posición, velocidad] de cada cuerpo
    y0 = np.concatenate((r_a0, v_a0, r_b0, v_b0, r_c0, v_c0))

    # ================================
    # 3. FUNCIONES FÍSICAS
    # ================================

    def distancia(r1, r2):
        return np.linalg.norm(r2 - r1)

    def energia_cinetica(m, v):
        return 0.5 * m * np.dot(v, v)  # Ec = ½mv²

    def energia_potencial(m1, m2, r1, r2):
        return -G * m1 * m2 / distancia(r1, r2)  # Ep = -Gm1m2/r

    def momento_angular(m, r, v):
        return m * np.cross(r, v)  # L = m·r×v

    def derivadas(t, y):
        # Extraer posiciones y velocidades de cada cuerpo
        r_a, v_a = y[0:3], y[3:6]
        r_b, v_b = y[6:9], y[9:12]
        r_c, v_c = y[12:15], y[15:18]

        # Vectores de distancia
        r_ba = r_b - r_a  # Planeta 1 - Estrella
        r_ca = r_c - r_a  # Planeta 2 - Estrella
        r_cb = r_c - r_b  # Planeta 2 - Planeta 1

        # Aceleraciones usando ley de gravitación universal (a = G·m/r²)
        a_b = -G * m_a * r_ba / np.linalg.norm(r_ba)**3 + G * m_c * r_cb / np.linalg.norm(r_cb)**3
        a_c = -G * m_a * r_ca / np.linalg.norm(r_ca)**3 - G * m_b * r_cb / np.linalg.norm(r_cb)**3
        a_a = G * m_b * -r_ba / np.linalg.norm(r_ba)**3 + G * m_c * -r_ca / np.linalg.norm(r_ca)**3

        # Devolvemos todas las derivadas de posición (velocidad) y velocidad (aceleración)
        return np.concatenate((v_a, a_a, v_b, a_b, v_c, a_c))

    def rk4_step(f, t, y, dt):
        # Método de Runge-Kutta 4to orden para integración numérica
        k1 = f(t, y)
        k2 = f(t + dt/2, y + dt/2 * k1)
        k3 = f(t + dt/2, y + dt/2 * k2)
        k4 = f(t + dt, y + dt * k3)
        return y + dt/6 * (k1 + 2*k2 + 2*k3 + k4)

    # ================================
    # 4. SIMULACIÓN Y RECOLECCIÓN
    # ================================

    dt = 60 * 60                        # Paso de integración: 1 hora
    t_final = 365.25 * 24 * 3600        # Tiempo total: 1 año
    N = int(t_final / dt)               # Número de pasos

    t = 0
    y = y0.copy()

    # Almacenar trayectorias y valores físicos
    r_a_traj, r_b_traj, r_c_traj = [], [], []
    Em_traj, L_total_traj = [], []

    # Bucle principal de simulación
    for _ in range(N):
        r_a, v_a = y[0:3], y[3:6]
        r_b, v_b = y[6:9], y[9:12]
        r_c, v_c = y[12:15], y[15:18]

        # Guardar posiciones
        r_a_traj.append(r_a)
        r_b_traj.append(r_b)
        r_c_traj.append(r_c)

        # Cálculo de energía total del sistema (E = Ec + Ep)
        Ec = energia_cinetica(m_a, v_a) + energia_cinetica(m_b, v_b) + energia_cinetica(m_c, v_c)
        Ep = energia_potencial(m_a, m_b, r_a, r_b) + energia_potencial(m_a, m_c, r_a, r_c) + energia_potencial(m_b, m_c, r_b, r_c)
        Em_traj.append(Ec + Ep)

        # Cálculo del momento angular total del sistema
        L = momento_angular(m_a, r_a, v_a) + momento_angular(m_b, r_b, v_b) + momento_angular(m_c, r_c, v_c)
        L_total_traj.append(np.linalg.norm(L))

        # Avanzar un paso de integración
        y = rk4_step(derivadas, t, y, dt)
        t += dt

    # Convertir a arrays numpy
    r_a_traj = np.array(r_a_traj)
    r_b_traj = np.array(r_b_traj)
    r_c_traj = np.array(r_c_traj)
    time_days = np.arange(N) * dt / (24*3600)  # tiempo en días

    # ================================
    # 5. ANIMACIÓN + GRÁFICAS
    # ================================

    fig = plt.figure(figsize=(14, 6))
    gs = gridspec.GridSpec(2, 2, width_ratios=[2, 1], height_ratios=[1, 1])

    # Subgráfico principal: movimiento orbital 3D
    ax1 = fig.add_subplot(gs[:, 0], projection='3d')
    ax1.set_title("Comportamiento de tres cuerpos en 2D estables", fontsize=12)
    ax1.set_xlim(-3e11, 3e11)
    ax1.set_ylim(-3e11, 3e11)
    ax1.set_zlim(-1e10, 1e10)
    ax1.set_xlabel("x [m]")
    ax1.set_ylabel("y [m]")
    ax1.set_zlabel("z [m]")

    # Trayectorias
    ax1.plot(r_a_traj[:,0], r_a_traj[:,1], r_a_traj[:,2], 'orange', alpha=0.4, label='Estrella')
    ax1.plot(r_b_traj[:,0], r_b_traj[:,1], r_b_traj[:,2], 'blue', alpha=0.4, label='Planeta 1')
    ax1.plot(r_c_traj[:,0], r_c_traj[:,1], r_c_traj[:,2], 'green', alpha=0.4, label='Planeta 2')

    # Objetos móviles
    p_a, = ax1.plot([], [], [], 'yo', markersize=10, label='Estrella (amarillo)')
    p_b, = ax1.plot([], [], [], 'bo', markersize=6, label='Planeta 1 (azul)')
    p_c, = ax1.plot([], [], [], 'go', markersize=6, label='Planeta 2 (verde)')
    ax1.legend(loc='upper left')

    # Caja con condiciones iniciales
    condiciones_texto = (
        f"Condiciones iniciales:\n"
        f"Paso de tiempo: {dt/3600:.0f} h\n"
        f"Duración: {t_final/86400:.0f} días\n"
        f"m_a (Estrella): {m_a:.2e} kg\n"
        f"m_b (Planeta 1): {m_b:.2e} kg\n"
        f"m_c (Planeta 2): {m_c:.2e} kg"
    )
    ax1.text2D(0.02, 0.02, condiciones_texto, transform=ax1.transAxes, fontsize=8,
            bbox=dict(boxstyle="round", facecolor='white', edgecolor='gray', alpha=0.8))

    # Gráfica 2: Energía mecánica total
    ax2 = fig.add_subplot(gs[0, 1])
    line1, = ax2.plot([], [], 'r-', label="Energía Mecánica Total (J)")
    ax2.set_xlim(0, time_days[-1])
    ax2.set_ylim(min(Em_traj) * 0.95, max(Em_traj) * 1.05)
    ax2.set_ylabel("Energía (J)")
    ax2.set_title("Energía Mecánica Total")
    ax2.legend()

    # Gráfica 3: Momento angular total
    ax3 = fig.add_subplot(gs[1, 1])
    line2, = ax3.plot([], [], 'b-', label="Momento Angular Total (kg·m²/s)")
    ax3.set_xlim(0, time_days[-1])
    ax3.set_ylim(min(L_total_traj) * 0.95, max(L_total_traj) * 1.05)
    ax3.set_xlabel("Tiempo (días)")
    ax3.set_ylabel("Momento Angular")
    ax3.set_title("Momento Angular Total")
    ax3.legend()

    # Función de inicialización
    def init():
        for p in (p_a, p_b, p_c):
            p.set_data([] , [])
            p.set_3d_properties([])
        line1.set_data([], [])
        line2.set_data([], [])
        return p_a, p_b, p_c, line1, line2

    # Función de actualización por frame
    def update(i):
        p_a.set_data([r_a_traj[i,0]], [r_a_traj[i,1]])
        p_a.set_3d_properties([r_a_traj[i,2]])
        p_b.set_data([r_b_traj[i,0]], [r_b_traj[i,1]])
        p_b.set_3d_properties([r_b_traj[i,2]])
        p_c.set_data([r_c_traj[i,0]], [r_c_traj[i,1]])
        p_c.set_3d_properties([r_c_traj[i,2]])
        line1.set_data(time_days[:i], Em_traj[:i])
        line2.set_data(time_days[:i], L_total_traj[:i])
        return p_a, p_b, p_c, line1, line2

    # Animación
    ani = animation.FuncAnimation(fig, update, frames=range(0, N, 50),
                                init_func=init, blit=True, interval=40)

    plt.tight_layout()
    plt.show()
