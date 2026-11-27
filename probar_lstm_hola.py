from pathlib import Path
from collections import deque
import json
import time

import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf


# =========================================================
# CONFIGURACIÓN
# =========================================================

BASE_DIR = Path(__file__).resolve().parent

MODELO_PATH = BASE_DIR / "modelos_lstm" / "clasificador_lsm.keras"
CONFIG_PATH = BASE_DIR / "modelos_lstm" / "config_clasificador_lsm.json"

FRAMES = 30
LANDMARKS = 21
COORDENADAS = 3
CARACTERISTICAS = LANDMARKS * COORDENADAS  # 63

# Sección de la mano utilizada durante el entrenamiento.
INICIO_MANO = 1566
FIN_MANO = 1629

VENTANA = FRAMES
INTERVALO_EVALUACION = 0.15  # Ligeramente más fluido para tiempo real

CONFIANZA_MINIMA = 0.90      # Subido un poco para evitar falsos positivos
HISTORIAL_PREDICCIONES = 20

# Número mínimo de frames con mano detectada dentro
# de la ventana antes de ejecutar una predicción.
MIN_FRAMES_DETECTADOS = 10   # Aumentado para asegurar estabilidad temporal


# =========================================================
# NORMALIZACIÓN ESPACIAL (Igual al entrenamiento)
# =========================================================

def normalizar_secuencia(mano):
    """
    Normaliza la mano centrando respecto a la muñeca (landmark 0)
    y escalando por la distancia máxima.
    """
    mano_reshaped = mano.reshape((FRAMES, LANDMARKS, COORDENADAS))
    secuencia_normalizada = np.zeros_like(mano_reshaped)
    
    for i in range(FRAMES):
        frame = mano_reshaped[i]
        if not np.any(frame):
            continue
            
        muñeca = frame[0]
        frame_centrado = frame - muñeca
        
        distancias = np.linalg.norm(frame_centrado, axis=1)
        max_dist = np.max(distancias)
        
        if max_dist > 0:
            frame_normalizado = frame_centrado / max_dist
        else:
            frame_normalizado = frame_centrado
            
        secuencia_normalizada[i] = frame_normalizado
        
    return secuencia_normalizada.reshape((FRAMES, CARACTERISTICAS))


# =========================================================
# CARGAR CONFIGURACIÓN Y MODELO
# =========================================================

def cargar_modelo():
    if not MODELO_PATH.exists():
        raise FileNotFoundError(
            f"No existe el modelo entrenado:\n{MODELO_PATH}\n\n"
            "Ejecuta primero el script de entrenamiento optimizado."
        )

    if not CONFIG_PATH.exists():
        raise FileNotFoundError(
            f"No existe la configuración:\n{CONFIG_PATH}"
        )

    with open(CONFIG_PATH, "r", encoding="utf-8") as archivo:
        config = json.load(archivo)

    clases = config.get("clases")

    if not isinstance(clases, list) or not clases:
        raise ValueError(
            "El archivo de configuración no contiene una lista válida de clases."
        )

    print("\nCargando modelo...")
    modelo = tf.keras.models.load_model(MODELO_PATH)

    forma_entrada = modelo.input_shape
    forma_salida = modelo.output_shape

    if forma_entrada[-2:] != (FRAMES, CARACTERISTICAS):
        raise ValueError(
            f"Entrada del modelo incompatible: {forma_entrada}. "
            f"Se esperaba (None, {FRAMES}, {CARACTERISTICAS})."
        )

    print("Modelo cargado correctamente.")
    print("Clases:", ", ".join(clases))

    return modelo, clases, config


# =========================================================
# EXTRAER MANO
# =========================================================

def extraer_mano(resultado):
    """
    Extrae los 21 landmarks de la mano izquierda de Holistic
    y aplica la normalización espacial correspondiente.
    """
    landmarks = np.zeros((21, 3), dtype=np.float32)

    if resultado.left_hand_landmarks:
        for i, punto in enumerate(
            resultado.left_hand_landmarks.landmark
        ):
            if i >= 21:
                break

            landmarks[i] = [
                punto.x,
                punto.y,
                punto.z,
            ]

    vector_plano = landmarks.flatten()
    
    # Si hay mano detectada, aplicamos normalización inmediata
    if np.any(vector_plano != 0):
        # Para normalizar un solo frame de forma segura dentro del flujo:
        # Reconstruimos temporalmente la ventana o normalizamos el frame individual
        frame_reshaped = vector_plano.reshape((LANDMARKS, COORDENADAS))
        muñeca = frame_reshaped[0]
        centrado = frame_reshaped - muñeca
        max_dist = np.max(np.linalg.norm(centrado, axis=1))
        if max_dist > 0:
            centrado = centrado / max_dist
        vector_plano = centrado.flatten()

    return vector_plano


# =========================================================
# DIBUJAR LANDMARKS
# =========================================================

def dibujar_landmarks(frame, resultado):
    mp_holistic = mp.solutions.holistic
    mp_drawing = mp.solutions.drawing_utils

    if resultado.left_hand_landmarks:
        mp_drawing.draw_landmarks(
            frame,
            resultado.left_hand_landmarks,
            mp_holistic.HAND_CONNECTIONS,
            mp_drawing.DrawingSpec(color=(121, 22, 76), thickness=2, circle_radius=2),
            mp_drawing.DrawingSpec(color=(250, 44, 250), thickness=2, circle_radius=2)
        )

    if resultado.right_hand_landmarks:
        mp_drawing.draw_landmarks(
            frame,
            resultado.right_hand_landmarks,
            mp_holistic.HAND_CONNECTIONS,
            mp_drawing.DrawingSpec(color=(245, 117, 66), thickness=2, circle_radius=2),
            mp_drawing.DrawingSpec(color=(245, 66, 230), thickness=2, circle_radius=2)
        )


# =========================================================
# SUAVIZAR PREDICCIONES
# =========================================================

def obtener_prediccion_estable(historial, clases):
    if not historial:
        return "ESPERANDO", 0.0

    probabilidades_promedio = np.mean(
        [probabilidades for probabilidades in historial],
        axis=0,
    )

    indice = int(np.argmax(probabilidades_promedio))
    confianza = float(probabilidades_promedio[indice])

    if confianza < CONFIANZA_MINIMA:
        return "INCIERTO", confianza

    return clases[indice], confianza


# =========================================================
# PROGRAMA PRINCIPAL
# =========================================================

def main():
    print("=" * 60)
    print("RECONOCIMIENTO DE SEÑAS LSM (OPTIMIZADO)")
    print("=" * 60)

    try:
        modelo, clases, config = cargar_modelo()
    except (FileNotFoundError, ValueError, OSError) as error:
        print(f"\nERROR: {error}")
        return

    mp_holistic = mp.solutions.holistic
    camara = None

    secuencia = deque(maxlen=VENTANA)
    historial = deque(maxlen=HISTORIAL_PREDICCIONES)

    ultima_evaluacion = 0.0
    ultima_clase = "ESPERANDO MANO"
    ultima_confianza = 0.0
    mano_detectada = False

    try:
        with mp_holistic.Holistic(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=True,
            enable_segmentation=False,
            refine_face_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        ) as holistic:

            camara = cv2.VideoCapture(0)

            if not camara.isOpened():
                print("ERROR: No se pudo abrir la cámara.")
                return

            print("\nCámara iniciada correctamente.")
            print("Presiona 'Q' para salir.\n")

            while True:
                correcto, frame = camara.read()
                if not correcto:
                    print("No se pudo leer la cámara.")
                    break

                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                rgb.flags.writeable = False
                resultado = holistic.process(rgb)
                rgb.flags.writeable = True

                dibujar_landmarks(frame, resultado)

                mano = extraer_mano(resultado)
                mano_detectada = bool(np.any(mano != 0))

                secuencia.append(mano)

                frames_detectados = sum(
                    np.any(frame_mano != 0)
                    for frame_mano in secuencia
                )

                ahora = time.monotonic()

                if (
                    len(secuencia) == VENTANA
                    and frames_detectados >= MIN_FRAMES_DETECTADOS
                    and ahora - ultima_evaluacion >= INTERVALO_EVALUACION
                ):
                    entrada = np.asarray(secuencia, dtype=np.float32)
                    entrada = np.expand_dims(entrada, axis=0)

                    probabilidades = modelo.predict(entrada, verbose=0)[0]
                    historial.append(probabilidades)

                    ultima_clase, ultima_confianza = obtener_prediccion_estable(
                        historial, clases
                    )
                    ultima_evaluacion = ahora

                elif frames_detectados < MIN_FRAMES_DETECTADOS:
                    ultima_clase = "ESPERANDO MANO"
                    ultima_confianza = 0.0
                    historial.clear()

                # =================================================
                # INTERFAZ VISUAL EN PANTALLA
                # =================================================

                cv2.rectangle(frame, (0, 0), (frame.shape[1], 150), (30, 30, 30), -1)

                color = (
                    (0, 255, 0)
                    if ultima_clase not in ("INCIERTO", "ESPERANDO MANO")
                    else (0, 200, 255)
                )

                cv2.putText(
                    frame, f"SEÑA: {ultima_clase}", (10, 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA
                )

                cv2.putText(
                    frame, f"Confianza: {ultima_confianza:.1%}", (10, 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA
                )

                cv2.putText(
                    frame, f"Frames: {len(secuencia)}/{VENTANA} (Validos: {frames_detectados})", (10, 95),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA
                )

                estado_mano = "Mano detectada" if mano_detectada else "Mano no detectada"
                cv2.putText(
                    frame, estado_mano, (10, 122),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA
                )

                cv2.putText(
                    frame, "Presiona 'Q' para salir", (10, 143),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1, cv2.LINE_AA
                )

                cv2.imshow("Reconocimiento LSM Optimizado", frame)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    except Exception as error:
        print(f"\nERROR durante el reconocimiento: {error}")

    finally:
        if camara is not None:
            camara.release()
        cv2.destroyAllWindows()
        print("\nReconocimiento finalizado.")


if __name__ == "__main__":
    main()