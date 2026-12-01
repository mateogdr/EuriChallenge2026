"""Motor de rehabilitacion: logica de procesamiento sin ninguna dependencia de Streamlit.

La interfaz (app.py) y el evaluador automatico (eval.py) usan este mismo motor.
Todo el tiempo se calcula a partir de los timestamps de los fotogramas (milisegundos),
nunca contando fotogramas, de modo que el resultado no depende de los FPS del video
ni de la velocidad a la que se procese.
"""
import math
import threading
import time
from collections import deque

import cv2
import mediapipe as mp

from utils import calcular_angulo

import numpy as np

# indices de MediaPipe Pose
OREJA_I, OREJA_D = 7, 8
HOMBRO_I, HOMBRO_D = 11, 12
CODO_I, CODO_D = 13, 14
MUNECA_I, MUNECA_D = 15, 16
CADERA_I, CADERA_D = 23, 24
RODILLA_I, RODILLA_D = 25, 26
TOBILLO_I, TOBILLO_D = 27, 28

VISIBILIDAD_MIN = 0.5

# fase 1: abduccion de hombro (angulo cadera-hombro-muneca)
ABD_ARRIBA = 80.0
ABD_ABAJO = 35.0
ABD_PERSISTE_S = 0.3
COD_MIN_EXT = 135.0
DESV_Z_MAX = 30.0
# fase 2: sentadilla (angulo cadera-rodilla-tobillo)
SENT_ABAJO = 100.0
SENT_ARRIBA = 160.0
SENT_T_MIN_S = 0.5
SENT_T_MAX_S = 4.0
SENT_RATIO_ABAJO = 0.85
SENT_RATIO_ARRIBA = 0.90
PIES_DESNIVEL_MAX = 0.5
# fase 3: compensacion por inclinacion lateral del tronco
INCLINACION_MAX = 15.0       # grados respecto a la vertical
INCLINACION_PERSISTE_S = 0.3  # segundos seguidos para considerarlo error
ERROR_SEPARACION_S = 1.0      # separacion minima entre errores registrados
INCLINACION_SALIDA = 10.0 # por debajo se da por terminada
TAU_SUAVIZADO_S = 0.08 # constante de tiempo del filtro exponencial
TAU_DESV_Z_S = 0.25 

# Constantes de la compensacion por encogimiento de hombro

HOMBRO_ELEV_REDUCCION = 0.25  #25% acercamiento oreja-hombro relativo a estado de reposo
HOMBRO_ELEV_PERSISTE_S = 0.3 # Tiempo que persista para que cuente como compensación
HOMBRO_ELEV_SALIDA = 0.15 # histéresis de salida


class RehabEngine:
    def __init__(self):
        self.pose = mp.solutions.pose.Pose(
            static_image_mode=False,
            model_complexity=1,  # modelo incluido en el paquete: funciona sin conexion
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        # la interfaz lee el estado desde otro hilo mientras el callback de video lo escribe
        self.lock = threading.RLock()
        self.reiniciar()

    def reiniciar(self):
        with self.lock:
            self.t_prev = None
            self.fps = 0.0
            self.latencia_ms = 0.0
            self.resolucion = "-"
            self.pose_detectada = False
            self.visibles = 0
            self.lado = "-"
            self.vectores = {}
            self.rom_min = None
            self.rom_max = None
            self.log = deque(maxlen=30)
            self.abd = None
            self.desv_z = None
            self.sent = None
            self.abd_arriba = False
            self.abd_arriba_desde = None # AÑADIDA
            self.sent_t_abajo = 0.0 # AÑADIDA
            self.ancho, self.alto = 1, 1 # AÑADIDA
            self.sent_ratio = None # AÑADIDA
            self.sent_abajo = False
            self.sent_invalidada = False # Evita que cuente al levantarse tras exceder un tiempo (4s) abajo
            self.repeticiones_abduccion = 0
            self.repeticiones_sentadilla = 0
            self.inclinado_desde = None
            self.error_activo = False
            self.timestamps_errores = []
            self.incl = None
    # ---------------------------------------------------------------- entrada
    def procesar_fotograma(self, frame_bgr, t_ms):
        """Detecta la pose en un fotograma BGR y actualiza el estado con su timestamp (ms).

        Devuelve los landmarks de MediaPipe (o None) para que la interfaz pueda dibujarlos.
        """
        inicio = time.perf_counter()
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        res = self.pose.process(rgb)
        lm = res.pose_landmarks.landmark if res.pose_landmarks else None
        wlm = res.pose_world_landmarks.landmark if res.pose_world_landmarks else None
        with self.lock:
            alto, ancho = frame_bgr.shape[:2]
            self.alto, self.ancho = alto, ancho
            self.actualizar(lm, t_ms, wlm)
            self.resolucion = f"{ancho}x{alto}"
            self.latencia_ms = (time.perf_counter() - inicio) * 1000.0
        return res.pose_landmarks

    def actualizar(self, lm, t_ms, wlm=None):
        """Actualiza la logica con una lista de 33 landmarks (o None) y el tiempo en ms."""
        with self.lock:
            t = t_ms / 1000.0
            if self.t_prev is None:
                self._anotar(t, "stream iniciado")
                dt = 0.0
            else:
                dt = max(0.0, t - self.t_prev)
            self.t_prev = t
            if dt > 0:
                self.fps = self._suavizar(self.fps or None, 1.0 / dt, dt)

            if lm is None:
                if self.pose_detectada:
                    self._anotar(t, "pose perdida")
                self.pose_detectada = False
                self.visibles = 0
                self.abd_arriba_desde = None
                self.sent_t_abajo = 0
                self.sent_abajo = False
                self.sent_invalidada = False
                self.inclinado_desde = None
                return
            if not self.pose_detectada:
                self._anotar(t, "pose detectada")
            self.pose_detectada = True
            self.visibles = sum(1 for p in lm if p.visibility > VISIBILIDAD_MIN)

            self._fase_1(lm, dt, t)
            self._fase_2(lm, dt, t)
            self._fase_3(lm, dt, t)

    def _anotar(self, t, texto):
        self.log.append(f"{t:6.1f}s  {texto}")

    #----------------------------------------------------------------- funciones

    def angulo_vectores():
        producto_escalar = np.dot(v_HC, v_HE)

    # ---------------------------------------------------------------- utilidades
    @staticmethod
    def _p(lm, i):
        return (lm[i].x, lm[i].y)

    @staticmethod
    def _angulo_3d(a, b, c):
        u = np.array([a.x - b.x, a.y - b.y, a.z - b.z])
        v = np.array([c.x - b.x, c.y - b.y, c.z - b.z])
        cos = np.dot(u, v) /(np.linalg.norm(u) * np.linalg.norm(v) + 1e-9)
        return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))

    def _px (self, lm, i):
        return np.array([lm[i].x * self.ancho, lm[i].y * self.alto])

    @staticmethod
    def _visibles(lm, ids):
        return all(lm[i].visibility >= VISIBILIDAD_MIN for i in ids)

    @staticmethod
    def _suavizar(previo, nuevo, dt):
        if previo is None:
            return nuevo
        alfa = 1.0 - math.exp(-dt / TAU_SUAVIZADO_S) if dt > 0 else 0.0
        return previo + alfa * (nuevo - previo)

    # ---------------------------------------------------------------- fases
    def _fase_1(self, lm, dt, t):
        # abduccion: brazo que mas se separa del tronco con el codo extendido
        candidatos = []
        for lado, (cadera, hombro, codo, muneca) in (
            ("izquierdo", (CADERA_I, HOMBRO_I, CODO_I, MUNECA_I)),
            ("derecho", (CADERA_D, HOMBRO_D, CODO_D, MUNECA_D)),
        ):
            # exigimos que se vean las 4 articulaciones de la cadena cinematica
            if self._visibles(lm, (cadera, hombro, codo, muneca)):
                ang_hombro = calcular_angulo(self._px(lm, cadera), self._px(lm, hombro), self._px(lm, codo))
                ang_codo = calcular_angulo(self._px(lm, hombro), self._px(lm, codo), self._px(lm, muneca))

                dx, dy = self._px(lm, codo) - self._px(lm, hombro)
                dz = self.ancho * (lm[codo].z - lm[hombro].z)
                desv_z = math.degrees(math.atan2(abs(dz), math.hypot(dx, dy)))

                candidatos.append((ang_hombro, ang_codo, desv_z, lado, hombro, codo, muneca))

        if not candidatos:
            return

        # nos quedamos con el brazo que tiene mayor elevacion de hombro
        ang_hombro, ang_codo, desv_z, lado, hombro, codo, muneca = max(candidatos)
        self.lado = lado
        self.vectores = {
            nombre: (lm[i].x, lm[i].y, lm[i].visibility)
            for nombre, i in (("hombro", hombro), ("codo", codo), ("muneca", muneca))
        }

        self.abd = self._suavizar(self.abd, ang_hombro, dt)

        if self.desv_z is None or dt <= 0:
            self.desv_z = desv_z if self.desv_z is None else self.desv_z
        else:
            self.desv_z += (1.0 - math.exp(-dt / TAU_DESV_Z_S)) * (desv_z - self.desv_z)

        self.rom_min = self.abd if self.rom_min is None else min(self.rom_min, self.abd)
        self.rom_max = self.abd if self.rom_max is None else max(self.rom_max, self.abd)

        if not self.abd_arriba:
            if self.abd > ABD_ARRIBA and ang_codo >= COD_MIN_EXT and self.desv_z <= DESV_Z_MAX:
                if self.abd_arriba_desde is None:
                    self.abd_arriba_desde = t
                elif t - self.abd_arriba_desde >= ABD_PERSISTE_S:
                    self.abd_arriba = True
            else:
                # si baja el brazo o dobla el codo antes de cumplir t_min, se reinicia
                self.abd_arriba_desde = None
        elif self.abd < ABD_ABAJO:
            self.abd_arriba = False
            self.abd_arriba_desde = None
            self.repeticiones_abduccion += 1
            self._anotar(t, f"abduccion {self.repeticiones_abduccion}")

          

    def _fase_2(self, lm, dt, t):
        # sentadilla: la rodilla mas flexionad
        angulos = []
        ratios = []
        y_tobillos = []
        tibias = []
        for cadera, rodilla, tobillo in ((CADERA_I, RODILLA_I, TOBILLO_I), (CADERA_D, RODILLA_D, TOBILLO_D)):
            if self._visibles(lm, (cadera, rodilla, tobillo)):
                C, R, T = self._px(lm, cadera), self._px(lm, rodilla), self._px(lm, tobillo)
                u, v = C - R, T - R
                L_muslo, L_tibia = np.linalg.norm(u), np.linalg.norm(v)
                if L_muslo < 1e-6 or L_tibia < 1e-6:
                    continue
                cos = np.dot(u, v) / (L_muslo * L_tibia)
                angulos.append(float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))))
                muslo_v = R[1] - C[1]
                tibia_v = T[1] - R[1]
                if tibia_v > 1e-6: 
                    ratios.append(muslo_v / tibia_v)
                y_tobillos.append(T[1])
                tibias.append(L_tibia)
                
        if not angulos:
            return

        pies_apoyados = True
        if len(y_tobillos) == 2:
            desnivel = abs(y_tobillos[0] - y_tobillos[1]) / (sum(tibias) / 2)
            pies_apoyados = desnivel < PIES_DESNIVEL_MAX

        self.sent = self._suavizar(self.sent, sum(angulos)/len(angulos), dt)
        self.sent_ratio = self._suavizar(self.sent_ratio, sum(ratios) / len(ratios), dt)


        agachado = pies_apoyados and (self.sent < SENT_ABAJO or self.sent_ratio < SENT_RATIO_ABAJO)
        de_pie = self.sent > SENT_ARRIBA and self.sent_ratio > SENT_RATIO_ARRIBA


        if de_pie:
            if self.sent_abajo and not self.sent_invalidada:
                self.repeticiones_sentadilla += 1
                self._anotar(t, f"sentadilla {self.repeticiones_sentadilla}")
            self.sent_abajo = False
            self.sent_invalidada = False
            self.sent_t_abajo = 0.0

        elif not self.sent_invalidada:
            if agachado:
                self.sent_t_abajo += dt
                if self.sent_t_abajo > SENT_T_MAX_S: #Supera el tiempo máximo, se anula la sentadilla
                # La intención es que no cuente sentarse como sentadilla, y corriga sentadillas demasiado lentas
                    self.sent_abajo = False
                    self.sent_invalidada = True
                    self._anotar(t, f"sentadilla invalidada (tiempo excedido)")

                elif self.sent_t_abajo >= SENT_T_MIN_S:
                    self.sent_abajo = True
            
            elif not self.sent_abajo:
                # Si no llega al tiempo mínimo también se invalida la sentadilla
                self.sent_t_abajo = 0.0


            else: 
                self.sent_t_abajo = 0.0
        elif de_pie:
            self.sent_abajo = False
            self.sent_t_abajo = 0.0
            self.repeticiones_sentadilla += 1
            self._anotar(t, f"sentadilla {self.repeticiones_sentadilla}")

    def _fase_3(self, lm, dt, t):
        # compensacion: tronco inclinado lateralmente de forma sostenida
        if not self._visibles(lm, (HOMBRO_I, HOMBRO_D, CADERA_I, CADERA_D)):
            self.inclinado_desde = None
            return

        hombros = (self._px(lm, HOMBRO_I) + self._px(lm, HOMBRO_D)) /2
        caderas = (self._px(lm, CADERA_I) + self._px(lm, CADERA_D)) /2
        dx = hombros[0] - caderas[0]
        dy = caderas[1] - hombros[1] #en positivo porque los hombros están por encima de las caderas
        
        if dy <= 1e-6:
            return

        ancho_hombros = abs(self._px(lm, HOMBRO_I)[0] - self._px(lm, HOMBRO_D)[0])
        ratio_frontal = ancho_hombros / dy

        if ratio_frontal < 0.30:
            self.inclinado_desde = None
            self.error_activo = False
            return

        inclinacion = abs(math.degrees(math.atan2(dx, dy)))

        self.incl = self._suavizar(self.incl, inclinacion, dt)

        if self.error_activo:
            if self.incl < INCLINACION_SALIDA:
                self.error_activo = False
                self.inclinado_desde = None
            return

        if self.incl <= INCLINACION_MAX:
            self.inclinado_desde = None
            return

        if self.inclinado_desde is None:
            self.inclinado_desde = t

        if t - self.inclinado_desde >= INCLINACION_PERSISTE_S:
            self.error_activo = True
            inicio = self.inclinado_desde
            if not self.timestamps_errores or inicio - self.timestamps_errores[-1] >= ERROR_SEPARACION_S:
                self.timestamps_errores.append(round(inicio, 2))
                self._anotar(t, f"compensacion tronco (desde {inicio:.2f}s)")

    # ---------------------------------------------------------------- salida
    def resultados(self):
        """Diccionario con el esquema exacto exigido por el evaluador."""
        return {
            "fase_1": {"repeticiones_abduccion": int(self.repeticiones_abduccion)},
            "fase_2": {"repeticiones_sentadilla": int(self.repeticiones_sentadilla)},
            "fase_3": {
                "compensaciones_detectadas": bool(self.timestamps_errores),
                "timestamps_errores_segundos": list(self.timestamps_errores),
            },
        }

    def instantanea(self):
        """Estado actual para la interfaz en vivo (panel de metricas de app.py)."""
        with self.lock:
            rom = None if self.rom_min is None else round(self.rom_max - self.rom_min)
            if self.error_activo:
                fase = "compensación"
            elif self.abd_arriba:
                fase = "abduccion"
            elif self.sent_abajo:
                fase = "sentadilla"
            else:
                fase = "reposo"
            return {
                "live": True,
                "pose": self.pose_detectada,
                "angulo": None if self.sent is None else round(self.sent),
                "rom": rom,
                "reps": f"{self.repeticiones_abduccion} / {self.repeticiones_sentadilla}",
                "fase": fase,
                "lado": self.lado,
                "fps": round(self.fps, 1),
                "lat": round(self.latencia_ms, 1),
                "res": self.resolucion,
                "vis": self.visibles,
                "vec": {k: [round(v[0], 2), round(v[1], 2), round(v[2], 2)] for k, v in self.vectores.items()},
                "log": list(self.log)[-7:],
            }
