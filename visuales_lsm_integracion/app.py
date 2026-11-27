from pathlib import Path
from collections import deque
from threading import Lock
import json
import re
import time

import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf
import requests
from flask import (
    Flask,
    Response,
    jsonify,
    render_template,
    request,
    send_from_directory,
    url_for,
)
from limpiar_ruido import limpiar_secuencia_lista
from reproducir_frace import CARPETA_PALABRAS, buscar_video
from camera_utils import abrir_camara_integrada


# =========================================================
# CONFIGURACIÓN
# =========================================================

BASE_DIR = Path(__file__).resolve().parent
PROYECTO_DIR = BASE_DIR.parent

MODELO_PATH = (
    PROYECTO_DIR
    / "modelos_lstm"
    / "clasificador_lsm.keras"
)

CONFIG_PATH = (
    PROYECTO_DIR
    / "modelos_lstm"
    / "config_clasificador_lsm.json"
)

# Ollama / Qwen
QWEN_API = "http://localhost:11434/api/generate"
QWEN_MODELO = "qwen3:4b"
QWEN_TIMEOUT = 120

# Reconocimiento
FRAMES = 30
LANDMARKS = 21
COORDENADAS = 3
CARACTERISTICAS = LANDMARKS * COORDENADAS

VENTANA = FRAMES
INTERVALO_EVALUACION = 0.15
CONFIANZA_MINIMA = 0.80
HISTORIAL_PREDICCIONES = 10
MIN_FRAMES_DETECTADOS = 20

CALIDAD_JPEG = 85

# Una ausencia de mano reinicia la posibilidad de registrar
# la misma seña nuevamente.
FRAMES_AUSENCIA_REINICIO = 5


# =========================================================
# CLASE PRINCIPAL
# =========================================================

class ReconocedorLSM:

    def __init__(self):

        self.modelo = None
        self.clases = []
        self.config = {}

        self.camara = None
        self.holistic = None

        self.activo = False

        self.lock = Lock()
        self.lock_camara = Lock()

        self.secuencia = deque(maxlen=VENTANA)
        self.historial = deque(
            maxlen=HISTORIAL_PREDICCIONES
        )

        self.ultima_evaluacion = 0.0

        self.ultima_clase = "ESPERANDO MANO"
        self.ultima_confianza = 0.0

        self.mano_detectada = False
        self.frames_detectados = 0

        self.error = None

        # Historial de señas de la sesión.
        self.senas_detectadas = []

        # Evita registrar repetidamente la misma seña.
        self.ultima_sena_registrada = None
        self.frames_sin_mano = 0

        self.cargar_modelo()

    # =====================================================
    # CARGAR MODELO
    # =====================================================

    def cargar_modelo(self):

        print("\n" + "=" * 55)
        print("CARGANDO MODELO DE RECONOCIMIENTO LSM")
        print("=" * 55)

        print(f"Modelo: {MODELO_PATH}")
        print(f"Configuración: {CONFIG_PATH}")

        if not MODELO_PATH.is_file():
            raise FileNotFoundError(
                f"No se encontró el modelo:\n{MODELO_PATH}"
            )

        if not CONFIG_PATH.is_file():
            raise FileNotFoundError(
                f"No se encontró la configuración:\n{CONFIG_PATH}"
            )

        with open(
            CONFIG_PATH,
            "r",
            encoding="utf-8"
        ) as archivo:

            self.config = json.load(archivo)

        self.clases = self.config.get("clases", [])

        if not isinstance(self.clases, list) or not self.clases:
            raise ValueError(
                "El archivo de configuración no contiene "
                "una lista válida de clases."
            )

        self.modelo = tf.keras.models.load_model(
            MODELO_PATH
        )

        forma_entrada = self.modelo.input_shape
        forma_salida = self.modelo.output_shape

        if tuple(forma_entrada[-2:]) != (
            FRAMES,
            CARACTERISTICAS
        ):
            raise ValueError(
                "La entrada del modelo es incompatible.\n"
                f"Entrada encontrada: {forma_entrada}\n"
                f"Entrada esperada: "
                f"(None, {FRAMES}, {CARACTERISTICAS})"
            )

        if forma_salida[-1] != len(self.clases):
            raise ValueError(
                "La cantidad de salidas del modelo "
                "no coincide con las clases configuradas."
            )

        print("Modelo cargado correctamente.")
        print(f"Entrada: {forma_entrada}")
        print(f"Salida: {forma_salida}")
        print("Clases:", ", ".join(self.clases))
        print("=" * 55 + "\n")

    # =====================================================
    # NORMALIZAR MANO
    # =====================================================

    @staticmethod
    def normalizar_mano(landmarks):

        mano = landmarks.reshape(
            LANDMARKS,
            COORDENADAS
        ).copy()

        muñeca = mano[0].copy()
        mano -= muñeca

        distancias = np.linalg.norm(
            mano,
            axis=1
        )

        distancia_maxima = np.max(distancias)

        if distancia_maxima > 0:
            mano /= distancia_maxima

        return mano.flatten().astype(np.float32)

    # =====================================================
    # EXTRAER MANO IZQUIERDA
    # =====================================================

    def extraer_mano(self, resultado):

        landmarks = np.zeros(
            (LANDMARKS, COORDENADAS),
            dtype=np.float32
        )

        if resultado.left_hand_landmarks:

            for i, punto in enumerate(
                resultado.left_hand_landmarks.landmark
            ):

                if i >= LANDMARKS:
                    break

                landmarks[i] = [
                    punto.x,
                    punto.y,
                    punto.z
                ]

        vector = landmarks.flatten()

        if not np.any(vector):
            return vector

        return self.normalizar_mano(vector)

    # =====================================================
    # DIBUJAR LANDMARKS
    # =====================================================

    @staticmethod
    def dibujar_landmarks(frame, resultado):

        mp_holistic = mp.solutions.holistic
        mp_drawing = mp.solutions.drawing_utils

        estilo_izquierda = (
            mp_drawing.DrawingSpec(
                color=(121, 22, 76),
                thickness=2,
                circle_radius=2
            ),
            mp_drawing.DrawingSpec(
                color=(250, 44, 250),
                thickness=2,
                circle_radius=2
            )
        )

        estilo_derecha = (
            mp_drawing.DrawingSpec(
                color=(245, 117, 66),
                thickness=2,
                circle_radius=2
            ),
            mp_drawing.DrawingSpec(
                color=(245, 66, 230),
                thickness=2,
                circle_radius=2
            )
        )

        if resultado.left_hand_landmarks:

            mp_drawing.draw_landmarks(
                frame,
                resultado.left_hand_landmarks,
                mp_holistic.HAND_CONNECTIONS,
                estilo_izquierda[0],
                estilo_izquierda[1]
            )

        if resultado.right_hand_landmarks:

            mp_drawing.draw_landmarks(
                frame,
                resultado.right_hand_landmarks,
                mp_holistic.HAND_CONNECTIONS,
                estilo_derecha[0],
                estilo_derecha[1]
            )

    # =====================================================
    # OBTENER PREDICCIÓN ESTABLE
    # =====================================================

    def obtener_prediccion_estable(self):

        if not self.historial:
            return "ESPERANDO", 0.0

        promedio = np.mean(
            np.asarray(self.historial),
            axis=0
        )

        indice = int(np.argmax(promedio))
        confianza = float(promedio[indice])

        if confianza < CONFIANZA_MINIMA:
            return "INCIERTO", confianza

        return self.clases[indice], confianza

    # =====================================================
    # REGISTRAR SEÑA
    # =====================================================

    def registrar_sena(self, clase):

        if clase not in self.clases:
            return

        with self.lock:

            if clase == self.ultima_sena_registrada:
                return

            self.senas_detectadas.append(clase)
            self.ultima_sena_registrada = clase

            print(
                "Seña registrada:",
                clase,
                "| Secuencia:",
                " ".join(self.senas_detectadas)
            )

    # =====================================================
    # REINICIAR REGISTRO SI DESAPARECE LA MANO
    # =====================================================

    def actualizar_ausencia_mano(self, mano_detectada):

        with self.lock:

            if mano_detectada:
                self.frames_sin_mano = 0
                return

            self.frames_sin_mano += 1

            if (
                self.frames_sin_mano
                >= FRAMES_AUSENCIA_REINICIO
            ):
                self.ultima_sena_registrada = None

    # =====================================================
    # INICIAR CÁMARA
    # =====================================================

    def iniciar(self):

        with self.lock_camara:

            if self.activo:
                return {
                    "ok": True,
                    "mensaje": "La cámara ya está activa."
                }

            camara = abrir_camara_integrada()

            camara.set(
                cv2.CAP_PROP_BUFFERSIZE,
                1
            )

            self.camara = camara

            self.secuencia.clear()
            self.historial.clear()

            self.ultima_evaluacion = 0.0

            self.ultima_clase = "ESPERANDO MANO"
            self.ultima_confianza = 0.0

            self.mano_detectada = False
            self.frames_detectados = 0

            self.error = None

            with self.lock:
                self.senas_detectadas.clear()
                self.ultima_sena_registrada = None
                self.frames_sin_mano = 0

            self.activo = True

            return {
                "ok": True,
                "mensaje": "Cámara iniciada correctamente."
            }

    # =====================================================
    # DETENER CÁMARA
    # =====================================================

    def detener(self):

        with self.lock_camara:

            self.activo = False

            if self.camara is not None:

                self.camara.release()
                self.camara = None

            self.secuencia.clear()
            self.historial.clear()

            with self.lock:

                senas = self.senas_detectadas.copy()

                self.ultima_clase = "CÁMARA DETENIDA"
                self.ultima_confianza = 0.0

                self.mano_detectada = False
                self.frames_detectados = 0

            return {
                "ok": True,
                "mensaje": "Cámara detenida correctamente.",
                "senas_detectadas": senas
            }

    # =====================================================
    # ESTADO PARA LA API
    # =====================================================

    def obtener_estado(self):

        with self.lock:

            return {
                "activo": self.activo,
                "sena": self.ultima_clase,
                "confianza": round(
                    self.ultima_confianza,
                    4
                ),
                "mano_detectada": self.mano_detectada,
                "frames": len(self.secuencia),
                "frames_detectados": self.frames_detectados,
                "error": self.error,
                "senas_detectadas": self.senas_detectadas.copy()
            }

    # =====================================================
    # INTERPRETAR SECUENCIA CON QWEN 3
    # =====================================================

    def generar_frase_qwen(self, senas):

        detecciones_limpias = limpiar_secuencia_lista(
            senas,
            clases_validas=self.clases
        )
        secuencia_limpia = " ".join(detecciones_limpias)

        if not secuencia_limpia:
            return {
                "ok": False,
                "frase": "",
                "secuencia_limpia": "",
                "mensaje": (
                    "No quedaron detecciones válidas después de limpiar "
                    "la secuencia."
                )
            }

        secuencia = secuencia_limpia

        secuencia_json = json.dumps(
            detecciones_limpias,
            ensure_ascii=False
        )
        prompt = f"""Interpreta detecciones de un traductor experimental de Lengua de Señas Mexicana (LSM) y reconstruye el mensaje más probable en español.

Las detecciones están en orden y cada elemento de esta lista es una clase individual reconocida. Algunas clases pueden ser letras; otras pueden ser palabras o frases completas. No dividas una clase ni asumas que cada palabra dentro de su nombre es una detección distinta.

DETECCIONES:
{secuencia_json}

Instrucciones:
- Usa únicamente la información respaldada por las detecciones. No agregues una respuesta conversacional ni inventes datos.
- Interpreta la secuencia completa. Corrige errores evidentes de reconocimiento, omisiones pequeñas, repeticiones accidentales y orden ligeramente alterado solo cuando el contexto dé evidencia suficiente.
- Une letras individuales en palabras reconocibles; conserva palabras/frases completas y el significado de las clases válidas.
- Convierte la estructura telegráfica de LSM en español natural cuando la intención sea clara; añade solo la gramática necesaria.
- Si la secuencia es ambigua, conserva prudentemente las partes ambiguas en vez de adivinar.
- No favorezcas ningún saludo, frase de ejemplo ni interpretación frecuente. La salida debe depender de estas detecciones concretas.
- Si no hay evidencia suficiente para reconstruir el mensaje, devuelve la secuencia tal como está, con espacios y formato legibles.

Devuelve exclusivamente un objeto JSON con esta estructura:
{{"frase": "Texto final interpretado"}}"""

        try:

            respuesta = requests.post(
                QWEN_API,
                json={
                    "model": QWEN_MODELO,
                    "prompt": prompt,
                    "stream": False,
                    "think": False,
                    "format": {
                        "type": "object",
                        "properties": {
                            "frase": {"type": "string"}
                        },
                        "required": ["frase"],
                        "additionalProperties": False
                    },
                    "options": {
                        "temperature": 0.2,
                        "top_p": 0.8,
                        "repeat_penalty": 1.1,
                        "num_predict": 256
                    }
                },
                timeout=QWEN_TIMEOUT
            )

            respuesta.raise_for_status()

            datos = respuesta.json()

            respuesta_modelo = datos.get("response", "")
            if not isinstance(respuesta_modelo, str):
                raise ValueError("Qwen devolvió una respuesta inválida.")

            respuesta_modelo = respuesta_modelo.strip()
            if not respuesta_modelo:
                raise ValueError("Qwen devolvió una respuesta vacía.")

            try:
                resultado = json.loads(respuesta_modelo)
            except json.JSONDecodeError:
                inicio = respuesta_modelo.find("{")
                final = respuesta_modelo.rfind("}")
                if inicio == -1 or final == -1:
                    raise ValueError(
                        "No se encontró una respuesta JSON válida."
                    )
                resultado = json.loads(respuesta_modelo[inicio:final + 1])

            if not isinstance(resultado, dict):
                raise ValueError(
                    "La respuesta de Qwen no es un objeto JSON."
                )

            frase = resultado.get("frase")
            if not isinstance(frase, str):
                raise ValueError("Qwen no devolvió el campo 'frase'.")

            frase = frase.strip()
            if not frase:
                return {
                    "ok": False,
                    "frase": secuencia_limpia,
                    "secuencia_limpia": secuencia_limpia,
                    "mensaje": (
                        "Qwen devolvió una interpretación vacía; "
                        "se muestra la secuencia limpia."
                    )
                }

            return {
                "ok": True,
                "frase": frase,
                "secuencia_limpia": secuencia_limpia,
                "mensaje": "Interpretación completada."
            }

        except requests.exceptions.Timeout:

            return {
                "ok": False,
                "frase": secuencia,
                "secuencia_limpia": secuencia_limpia,
                "mensaje": "Qwen tardó demasiado en responder."
            }

        except requests.exceptions.ConnectionError:

            return {
                "ok": False,
                "frase": secuencia,
                "secuencia_limpia": secuencia_limpia,
                "mensaje": (
                    "No se pudo conectar con Ollama. "
                    "Comprueba que Ollama esté ejecutándose."
                )
            }

        except requests.exceptions.RequestException as error:

            return {
                "ok": False,
                "frase": secuencia,
                "secuencia_limpia": secuencia_limpia,
                "mensaje": f"Error de comunicación con Qwen: {error}"
            }

        except (ValueError, TypeError, KeyError) as error:

            return {
                "ok": False,
                "frase": secuencia,
                "secuencia_limpia": secuencia_limpia,
                "mensaje": f"Error al interpretar la secuencia: {error}"
            }

    # =====================================================
    # PROCESAR FRAME
    # =====================================================

    def procesar_frame(self, frame):

        frame = cv2.flip(frame, 1)

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        rgb.flags.writeable = False
        resultado = self.holistic.process(rgb)
        rgb.flags.writeable = True

        self.dibujar_landmarks(frame, resultado)

        mano = self.extraer_mano(resultado)

        mano_detectada = bool(np.any(mano != 0))

        self.secuencia.append(mano)

        frames_detectados = sum(
            np.any(frame_mano != 0)
            for frame_mano in self.secuencia
        )

        self.actualizar_ausencia_mano(mano_detectada)

        ahora = time.monotonic()

        with self.lock:

            self.mano_detectada = mano_detectada
            self.frames_detectados = int(frames_detectados)

        if (
            len(self.secuencia) == VENTANA
            and frames_detectados >= MIN_FRAMES_DETECTADOS
            and ahora - self.ultima_evaluacion
            >= INTERVALO_EVALUACION
        ):

            entrada = np.asarray(
                self.secuencia,
                dtype=np.float32
            )

            entrada = np.expand_dims(entrada, axis=0)

            probabilidades = self.modelo.predict(
                entrada,
                verbose=0
            )[0]

            self.historial.append(probabilidades)

            clase, confianza = self.obtener_prediccion_estable()

            with self.lock:
                self.ultima_clase = clase
                self.ultima_confianza = confianza

            if clase in self.clases:
                self.registrar_sena(clase)

            self.ultima_evaluacion = ahora

        elif frames_detectados < MIN_FRAMES_DETECTADOS:

            self.historial.clear()

            with self.lock:
                self.ultima_clase = "ESPERANDO MANO"
                self.ultima_confianza = 0.0

        alto, ancho = frame.shape[:2]
        alto_panel = min(150, alto)

        cv2.rectangle(
            frame,
            (0, 0),
            (ancho, alto_panel),
            (30, 30, 30),
            -1
        )

        with self.lock:
            clase_actual = self.ultima_clase
            confianza_actual = self.ultima_confianza
            total_senas = len(self.senas_detectadas)

        if clase_actual in self.clases:
            color = (0, 255, 0)
        else:
            color = (0, 200, 255)

        cv2.putText(
            frame,
            f"SENA: {clase_actual}",
            (10, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2,
            cv2.LINE_AA
        )

        cv2.putText(
            frame,
            f"Confianza: {confianza_actual:.1%}",
            (10, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )

        cv2.putText(
            frame,
            f"Frames: {len(self.secuencia)}/{VENTANA}",
            (10, 95),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )

        cv2.putText(
            frame,
            f"Senas registradas: {total_senas}",
            (10, 122),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )

        return frame

    # =====================================================
    # GENERAR FRAMES PARA FLASK
    # =====================================================

    def generar_frames(self):

        mp_holistic = mp.solutions.holistic

        if not self.activo:

            yield self.generar_frame_mensaje(
                "Presiona INICIAR para activar la camara."
            )

            return

        try:

            with mp_holistic.Holistic(
                static_image_mode=False,
                model_complexity=1,
                smooth_landmarks=True,
                enable_segmentation=False,
                refine_face_landmarks=True,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5
            ) as holistic:

                self.holistic = holistic

                while self.activo:

                    camara = self.camara

                    if camara is None:
                        break

                    correcto, frame = camara.read()

                    if not correcto:

                        with self.lock:
                            self.error = "No se pudo leer la cámara."

                        break

                    frame = self.procesar_frame(frame)

                    correcto, buffer = cv2.imencode(
                        ".jpg",
                        frame,
                        [
                            cv2.IMWRITE_JPEG_QUALITY,
                            CALIDAD_JPEG
                        ]
                    )

                    if not correcto:
                        continue

                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n\r\n"
                        + buffer.tobytes()
                        + b"\r\n"
                    )

        except GeneratorExit:
            return

        except Exception as error:

            with self.lock:
                self.error = str(error)
                self.ultima_clase = "ERROR"
                self.ultima_confianza = 0.0

            print(
                f"Error durante el reconocimiento: {error}"
            )

        finally:
            self.holistic = None

    # =====================================================
    # GENERAR FRAME INFORMATIVO
    # =====================================================

    @staticmethod
    def generar_frame_mensaje(mensaje):

        frame = np.zeros(
            (480, 640, 3),
            dtype=np.uint8
        )

        cv2.putText(
            frame,
            mensaje,
            (25, 240),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
            cv2.LINE_AA
        )

        correcto, buffer = cv2.imencode(".jpg", frame)

        if not correcto:
            return b""

        return (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n"
            + buffer.tobytes()
            + b"\r\n"
        )


# =========================================================
# APLICACIÓN WEB
# =========================================================

app = Flask(__name__)
reconocedor = ReconocedorLSM()


@app.get("/")
def inicio():
    return render_template("index.html", texto_manual="")


@app.post("/prueba-manual")
def prueba_manual():
    texto = request.form.get("sena", "").strip()
    return render_template("index.html", texto_manual=texto)


@app.post("/api/reproducir-frase")
def preparar_reproduccion_frase():
    datos = request.get_json(silent=True)
    if not isinstance(datos, dict):
        return jsonify({"ok": False, "mensaje": "Envía una frase válida."}), 400

    frase = datos.get("frase")
    if not isinstance(frase, str) or not frase.strip():
        return jsonify({"ok": False, "mensaje": "Escribe una frase para reproducir."}), 400

    if len(frase) > 300:
        return jsonify({"ok": False, "mensaje": "La frase no puede superar los 300 caracteres."}), 400

    if not CARPETA_PALABRAS.is_dir():
        return jsonify({
            "ok": False,
            "mensaje": f"No se encontró la carpeta de videos: {CARPETA_PALABRAS}",
        }), 503

    palabras = re.findall(r"[\wáéíóúüñ]+", frase)
    if not palabras:
        return jsonify({"ok": False, "mensaje": "La frase no contiene palabras para reproducir."}), 400

    videos = []
    no_encontradas = []

    for palabra in palabras:
        video = buscar_video(palabra)
        if video is None:
            no_encontradas.append(palabra)
            continue

        videos.append({
            "palabra": palabra,
            "url": url_for(
                "video_palabra",
                nombre=video.relative_to(CARPETA_PALABRAS).as_posix(),
            ),
        })

    return jsonify({
        "ok": True,
        "videos": videos,
        "no_encontradas": no_encontradas,
    })


@app.get("/api/videos-palabras/<path:nombre>")
def video_palabra(nombre):
    return send_from_directory(CARPETA_PALABRAS, nombre, conditional=True)


@app.post("/api/iniciar")
def iniciar_camara():
    try:
        return jsonify(reconocedor.iniciar())
    except RuntimeError as error:
        return jsonify({"ok": False, "mensaje": str(error)}), 503


@app.post("/api/detener")
def detener_camara():
    resultado = reconocedor.detener()
    interpretacion = reconocedor.generar_frase_qwen(
        resultado["senas_detectadas"]
    )

    return jsonify({
        "ok": True,
        "senas": resultado["senas_detectadas"],
        "secuencia_limpia": interpretacion["secuencia_limpia"],
        "frase": interpretacion["frase"],
        "qwen_ok": interpretacion["ok"],
        "mensaje": interpretacion["mensaje"],
    })


@app.get("/api/estado")
def estado_reconocedor():
    estado = reconocedor.obtener_estado()
    return jsonify({
        **estado,
        "camara_activa": estado["activo"],
        "prediccion": estado["sena"],
        "estado": (
            estado["error"]
            or estado["sena"]
            or ("Reconociendo señas…" if estado["activo"] else "Cámara detenida")
        ),
    })


@app.get("/video")
def video():
    return Response(
        reconocedor.generar_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store"},
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, threaded=True, debug=False)