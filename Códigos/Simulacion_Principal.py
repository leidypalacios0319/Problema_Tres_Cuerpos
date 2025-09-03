# ================================
# IMPORTACIÓN DE LIBRERÍAS
# ================================
import matplotlib.pyplot as plt
from matplotlib.widgets import Button
from matplotlib.patches import FancyBboxPatch
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
import matplotlib.image as mpimg

# ================================
# IMPORTACIÓN DE FUNCIONES DE SIMULACIÓN
# ================================
from Simulacion_Dos_Cuerpos_2d import simular_dos_cuerpos_2d_estables
from Simulacion_Dos_Cuerpos_2D_Inestables import simular_dos_cuerpos_2d_inestables
from Simulacion_Dos_Cuerpos_3D_Estables import simular_dos_cuerpos_3d_estables
from Simulacion_Dos_Cuerpos_3D_Inestables import simular_dos_cuerpos_3d_inestables
from Simulacion_Tres_Cuerpos_3d_Estables import simular_tres_cuerpos_3d_estables
from Simulacion_Tres_Cuerpos_2d import simular_tres_cuerpos_2d_estables
from Simulacion_Tres_Cuerpos_2d_Inestable import simular_tres_cuerpos_2d_inestable
from Simulacion_Tres_Cuerpos_3d_Inestables import simular_tres_cuerpos_3d_inestables

# ================================
# CLASE PRINCIPAL DEL SIMULADOR
# ================================
class SimuladorSistemaPlanetario:
    def __init__(self):
        # Crear la figura principal
        self.fig = plt.figure(figsize=(12, 8))

        # Área para encabezado con títulos y logo
        self.ax_encabezado = self.fig.add_axes([0, 0.76, 1, 0.22])
        self.ax_encabezado.axis("off")

        # Ruta del logo
        logo_path = 'C:/Users/kevin/OneDrive - utadeo.edu.co/Modelado y Simulación Computacional/Quinto Semestre/SISTEMAS DINÁMICOS/Proyecto/Nueva carpeta/Proyecto Final/Jorge_Tadeo_Lozano_University_logo.svg.png'
        try:
            logo_img = mpimg.imread(logo_path)
            imagebox = OffsetImage(logo_img, zoom=0.12)
            ab = AnnotationBbox(imagebox, (0.12, 0.68), frameon=False, xycoords='axes fraction')
            self.ax_encabezado.add_artist(ab)
        except Exception as e:
            print("Error al cargar el logo:", e)

        # Textos del encabezado
        self.ax_encabezado.text(0.5, 0.85, "Universidad Jorge Tadeo Lozano", ha='center', va='top', fontsize=15, weight='bold')
        self.ax_encabezado.text(0.5, 0.68, "De Newton a Caos: Explorando el Problema de los Tres cuerpos", ha='center', va='top', fontsize=14, weight='bold')
        self.ax_encabezado.text(0.5, 0.52, "Asignaturas:", ha='center', va='top', fontsize=12, weight='bold')
        self.ax_encabezado.text(0.5, 0.40, "Sistemas dinámicos, Simulación estocástica y Autómatas y agentes", ha='center', va='top', fontsize=11)
        self.ax_encabezado.text(0.5, 0.26, "Presentado por:", ha='center', va='top', fontsize=11, weight='bold')
        self.ax_encabezado.text(0.5, 0.14, "Jimenez Quintero Nicolle Tatiana, Palacios Saldarriaga Leidy Mariana, Prieto Chaves Kevin Stewarts", ha='center', va='top', fontsize=10)

        # Configuración de botones
        self.labels = [
            "Comportamiento de dos cuerpos en 2D estables",
            "Comportamiento de dos cuerpos en 2D inestables",
            "Comportamiento de dos cuerpos en 3D estables",
            "Comportamiento de dos cuerpos en 3D inestables",
            "Comportamiento de tres cuerpos en 2D estables",
            "Comportamiento de tres cuerpos en 2D inestables",
            "Comportamiento de tres cuerpos en 3D estables",
            "Comportamiento de tres cuerpos en 3D inestables"
        ]
        self.callbacks = [
            simular_dos_cuerpos_2d_estables,
            simular_dos_cuerpos_2d_inestables,
            simular_dos_cuerpos_3d_estables,
            simular_dos_cuerpos_3d_inestables,
            simular_tres_cuerpos_2d_estables,
            simular_tres_cuerpos_2d_inestable,
            simular_tres_cuerpos_3d_estables,
            simular_tres_cuerpos_3d_inestables
        ]
        self.colores = [
            '#AED6F1', '#A9DFBF', '#F9E79F', '#D7BDE2',
            '#F5CBA7', '#F1948A', '#AED6F1', '#F5CBA7'
        ]
        self.colores_hover = [
            '#3498DB', '#27AE60', '#F1C40F', '#8E44AD',
            '#EB984E', '#E74C3C', '#3498DB', '#EB984E'
        ]
        self.botones_info = []

    def cerrar_aplicacion(self, event):
        print("Cerrando el simulador...")
        plt.close('all')

    def handler_hover(self, event):
        for info in self.botones_info:
            contains = info["ax"].contains(event)[0]
            if contains:
                info["label"].set_color(info["text_hover_color"])
                info["btn"].ax.set_facecolor(info["hover_color"])
            else:
                info["label"].set_color(info["text_color"])
                info["btn"].ax.set_facecolor(info["color"])
        self.fig.canvas.draw_idle()

    def mostrar_menu(self):
        y_inicio = 0.68
        altura = 0.06
        espaciado = 0.01

        for i, (label, color, color_hover, callback) in enumerate(zip(self.labels, self.colores, self.colores_hover, self.callbacks)):
            ax_btn = self.fig.add_axes([0.15, y_inicio - i * (altura + espaciado), 0.7, altura])
            btn = Button(ax_btn, label, color=color, hovercolor=color_hover)
            btn.on_clicked(callback)

            for spine in ax_btn.spines.values():
                spine.set_visible(False)

            rect = FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0.3,rounding_size=0.15",
                                  transform=ax_btn.transAxes, facecolor=color, edgecolor='none', linewidth=0, zorder=-1)
            ax_btn.add_patch(rect)

            self.botones_info.append({
                "ax": ax_btn,
                "btn": btn,
                "label": btn.label,
                "color": color,
                "hover_color": color_hover,
                "text_color": 'black',
                "text_hover_color": 'white'
            })

        # Botón de salida
        ax_salir = self.fig.add_axes([0.35, 0.02, 0.3, 0.05])
        btn_salir = Button(ax_salir, "Salir", color='#D98880', hovercolor='#C0392B')
        btn_salir.on_clicked(self.cerrar_aplicacion)

        for spine in ax_salir.spines.values():
            spine.set_visible(False)
        rect_salir = FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0.3,rounding_size=0.15",
                                    transform=ax_salir.transAxes, facecolor='#D98880', edgecolor='none', linewidth=0, zorder=-1)
        ax_salir.add_patch(rect_salir)

        self.botones_info.append({
            "ax": ax_salir,
            "btn": btn_salir,
            "label": btn_salir.label,
            "color": '#D98880',
            "hover_color": '#C0392B',
            "text_color": 'black',
            "text_hover_color": 'white'
        })

        self.fig.canvas.mpl_connect("motion_notify_event", self.handler_hover)

        # ============================
        # ACTIVAR PANTALLA COMPLETA
        # ============================
        try:
            manager = plt.get_current_fig_manager()
            manager.full_screen_toggle()  # O usar manager.window.state('zoomed') en Windows
        except Exception as e:
            print("No se pudo activar pantalla completa:", e)

        plt.show()

# ================================
# PUNTO DE EJECUCIÓN
# ================================
if __name__ == "__main__":
    sim = SimuladorSistemaPlanetario()
    sim.mostrar_menu()
