
import cv2
import mediapipe as mp
import numpy as np

import json
import time

from pathlib import Path


# =========================================================
# CONFIGURACIÓN
# =========================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "datos_holistic"
SINTETICOS_DIR = BASE_DIR / "datos_holistic_sinteticos"

DURACION_SECUENCIA = 3
FRAMES_OBJETIVO = 30

MUESTRAS_REALES_OBJETIVO = 10
MUESTRAS_TOTALES_OBJETIVO = 100

# Intensidad de las transformaciones sintéticas.
# Valores demasiado grandes pueden deformar la seña.
RUIDO_COORDENADAS = 0.003
ESCALA_MIN = 0.97
ESCALA_MAX = 1.03
DESPLAZAMIENTO_MAX = 0.015

SEMILLA = 42

mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles

GENERADOR = np.random.default_rng(SEMILLA)


# =========================================================
# EXTRAER LANDMARKS
# =========================================================

def extraer_landmarks(resultado):
    rostro = np.zeros((478, 3), dtype=np.float32)
    cuerpo = np.zeros((33, 4), dtype=np.float32)
    mano_izquierda = np.zeros((21, 3), dtype=np.float32)
    mano_derecha = np.zeros((21, 3), dtype=np.float32)

    if resultado.face_landmarks:
        for i, punto in enumerate(resultado.face_landmarks.landmark):
            if i >= len(rostro):
                break

            rostro[i] = [punto.x, punto.y, punto.z]

    if resultado.pose_landmarks:
        for i, punto in enumerate(resultado.pose_landmarks.landmark):
            if i >= len(cuerpo):
                break

            cuerpo[i] = [
                punto.x,
                punto.y,
                punto.z,
                punto.visibility,
            ]

    if resultado.left_hand_landmarks:
        for i, punto in enumerate(resultado.left_hand_landmarks.landmark):
            if i >= len(mano_izquierda):
                break

            mano_izquierda[i] = [punto.x, punto.y, punto.z]

    if resultado.right_hand_landmarks:
        for i, punto in enumerate(resultado.right_hand_landmarks.landmark):
            if i >= len(mano_derecha):
                break

            mano_derecha[i] = [punto.x, punto.y, punto.z]

    return np.concatenate([
        rostro.flatten(),
        cuerpo.flatten(),
        mano_izquierda.flatten(),
        mano_derecha.flatten(),
    ]).astype(np.float32)


# =========================================================
# NORMALIZAR SECUENCIA
# =========================================================

def normalizar_secuencia(secuencia, frames_objetivo=30):
    datos = np.asarray(secuencia, dtype=np.float32)

    if len(datos) == 0:
        raise ValueError("La secuencia está vacía.")

    if len(datos) == 1:
        return np.repeat(datos, frames_objetivo, axis=0)

    posiciones_originales = np.linspace(
        0, len(datos) - 1, num=len(datos)
    )

    posiciones_nuevas = np.linspace(
        0, len(datos) - 1, num=frames_objetivo
    )

    normalizada = np.empty(
        (frames_objetivo, datos.shape[1]),
        dtype=np.float32,
    )

    for columna in range(datos.shape[1]):
        normalizada[:, columna] = np.interp(
            posiciones_nuevas,
            posiciones_originales,
            datos[:, columna],
        )

    return normalizada


# =========================================================
# GENERAR UNA VARIANTE SINTÉTICA
# =========================================================

def generar_sintetica(secuencia):
    """
    Aplica transformaciones pequeñas a las coordenadas detectadas.

    Conserva los ceros para no inventar landmarks donde MediaPipe
    no detectó puntos. Las características de visibilidad del cuerpo
    no reciben ruido.
    """

    datos = np.asarray(secuencia, dtype=np.float32).copy()

    if datos.shape != (FRAMES_OBJETIVO, 1692):
        raise ValueError(
            f"Dimensiones inesperadas: {datos.shape}"
        )

    # Divisiones del vector:
    # rostro: 0:1434
    # cuerpo: 1434:1566 (x, y, z, visibility)
    # mano izquierda: 1566:1629
    # mano derecha: 1629:1692
    regiones = [
        (0, 1434, 3),       # Rostro
        (1434, 1566, 4),    # Cuerpo
        (1566, 1629, 3),    # Mano izquierda
        (1629, 1692, 3),    # Mano derecha
    ]

    escala = GENERADOR.uniform(ESCALA_MIN, ESCALA_MAX)
    desplazamiento_x = GENERADOR.uniform(
        -DESPLAZAMIENTO_MAX,
        DESPLAZAMIENTO_MAX,
    )
    desplazamiento_y = GENERADOR.uniform(
        -DESPLAZAMIENTO_MAX,
        DESPLAZAMIENTO_MAX,
    )

    for inicio, fin, dimensiones in regiones:
        region = datos[:, inicio:fin].reshape(
            FRAMES_OBJETIVO, -1, dimensiones
        )

        # Un punto solo se transforma si sus coordenadas originales
        # indican que fue detectado.
        puntos_detectados = np.any(region != 0, axis=2)

        coordenadas = region[:, :, :3]

        # Escala y desplazamiento moderados.
        coordenadas[puntos_detectados] *= escala
        coordenadas[puntos_detectados, 0] += desplazamiento_x
        coordenadas[puntos_detectados, 1] += desplazamiento_y

        # Ruido únicamente en puntos detectados.
        ruido = GENERADOR.normal(
            loc=0.0,
            scale=RUIDO_COORDENADAS,
            size=coordenadas.shape,
        ).astype(np.float32)

        coordenadas += ruido * puntos_detectados[:, :, None]

        # Restaurar a cero los puntos que no estaban detectados.
        coordenadas[~puntos_detectados] = 0

        # En el cuerpo, preservar visibility.
        region[:, :, :3] = coordenadas

        if dimensiones == 4:
            region[:, :, 3] = np.clip(region[:, :, 3], 0, 1)

        datos[:, inicio:fin] = region.reshape(
            FRAMES_OBJETIVO, -1
        )

    return datos.astype(np.float32)


# =========================================================
# CONTAR MUESTRAS
# =========================================================

def contar_muestras(carpeta):
    if not carpeta.exists():
        return []

    return sorted(carpeta.glob("*.npy"))


# =========================================================
# GENERAR SINTÉTICAS HASTA ALCANZAR EL OBJETIVO
# =========================================================

def generar_muestras_sinteticas(etiqueta):
    carpeta_original = DATA_DIR / etiqueta
    carpeta_sintetica = SINTETICOS_DIR / etiqueta

    carpeta_sintetica.mkdir(parents=True, exist_ok=True)

    originales = contar_muestras(carpeta_original)
    sinteticas_existentes = contar_muestras(carpeta_sintetica)

    if len(originales) < MUESTRAS_REALES_OBJETIVO:
        print(
            f"\nSolo hay {len(originales)} muestras reales de "
            f"{etiqueta}. Se necesitan "
            f"{MUESTRAS_REALES_OBJETIVO} antes de generar sintéticas."
        )
        return

    necesarias = max(
        0,
        MUESTRAS_TOTALES_OBJETIVO - len(originales),
    )

    faltantes = max(
        0,
        necesarias - len(sinteticas_existentes),
    )

    if faltantes == 0:
        print(
            f"\n{etiqueta}: ya hay suficientes muestras. "
            f"Reales: {len(originales)}; "
            f"sintéticas: {len(sinteticas_existentes)}."
        )
        return

    print(f"\nGenerando {faltantes} muestras sintéticas para {etiqueta}...")

    # Elegir originales de forma equilibrada.
    for i in range(faltantes):
        origen = originales[i % len(originales)]

        secuencia = np.load(origen)

        if secuencia.shape != (FRAMES_OBJETIVO, 1692):
            print(f"Se omite archivo con dimensiones incorrectas: {origen}")
            continue

        sintetica = generar_sintetica(secuencia)

        indice = len(sinteticas_existentes) + i + 1
        destino = carpeta_sintetica / (
            f"{etiqueta}_sintetica_{indice:03d}.npy"
        )

        np.save(destino, sintetica)

        print(f"  Guardada: {destino.name}")

    print(f"\nProceso sintético terminado para {etiqueta}.")


# =========================================================
# DIBUJAR LANDMARKS
# =========================================================

def dibujar_landmarks(frame, resultado):
    if resultado.face_landmarks:
        mp_drawing.draw_landmarks(
            frame,
            resultado.face_landmarks,
            mp_holistic.FACEMESH_CONTOURS,
            landmark_drawing_spec=None,
            connection_drawing_spec=(
                mp_styles.get_default_face_mesh_contours_style()
            ),
        )

    if resultado.pose_landmarks:
        mp_drawing.draw_landmarks(
            frame,
            resultado.pose_landmarks,
            mp_holistic.POSE_CONNECTIONS,
            landmark_drawing_spec=(
                mp_styles.get_default_pose_landmarks_style()
            ),
        )

    if resultado.left_hand_landmarks:
        mp_drawing.draw_landmarks(
            frame,
            resultado.left_hand_landmarks,
            mp_holistic.HAND_CONNECTIONS,
        )

    if resultado.right_hand_landmarks:
        mp_drawing.draw_landmarks(
            frame,
            resultado.right_hand_landmarks,
            mp_holistic.HAND_CONNECTIONS,
        )


# =========================================================
# METADATOS
# =========================================================

def guardar_metadata(etiqueta):
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    archivo_metadata = DATA_DIR / "metadata.json"

    metadata = {
        "formato": "MediaPipe Holistic",
        "duracion_segundos": DURACION_SECUENCIA,
        "frames_por_secuencia": FRAMES_OBJETIVO,
        "caracteristicas_por_frame": 1692,
        "muestras_reales_objetivo": MUESTRAS_REALES_OBJETIVO,
        "muestras_totales_objetivo": MUESTRAS_TOTALES_OBJETIVO,
        "etiquetas": [],
    }

    if archivo_metadata.exists():
        try:
            with open(archivo_metadata, "r", encoding="utf-8") as archivo:
                anterior = json.load(archivo)

            metadata["etiquetas"] = anterior.get("etiquetas", [])
        except (json.JSONDecodeError, OSError):
            pass

    if etiqueta not in metadata["etiquetas"]:
        metadata["etiquetas"].append(etiqueta)

    with open(archivo_metadata, "w", encoding="utf-8") as archivo:
        json.dump(metadata, archivo, indent=4, ensure_ascii=False)


# =========================================================
# CAPTURAR MUESTRAS REALES
# =========================================================

def capturar_muestras(etiqueta):
    carpeta = DATA_DIR / etiqueta
    carpeta.mkdir(parents=True, exist_ok=True)

    contador = len(contar_muestras(carpeta))

    if contador >= MUESTRAS_REALES_OBJETIVO:
        print(
            f"\nYa existen {contador} muestras reales de {etiqueta}."
        )
        return

    camara = None
    grabando = False
    inicio_grabacion = 0.0
    secuencia_actual = []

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

            print(f"\nCapturando seña: {etiqueta}")
            print(f"Muestras reales: {contador}/{MUESTRAS_REALES_OBJETIVO}")
            print("S = grabar muestra | Q = salir")

            while contador < MUESTRAS_REALES_OBJETIVO:
                correcto, frame = camara.read()

                if not correcto:
                    print("ERROR: No se pudo leer la cámara.")
                    break

                frame = cv2.flip(frame, 1)

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                resultado = holistic.process(rgb)

                dibujar_landmarks(frame, resultado)

                if grabando:
                    transcurrido = time.monotonic() - inicio_grabacion
                    restante = max(0, DURACION_SECUENCIA - transcurrido)

                    secuencia_actual.append(
                        extraer_landmarks(resultado)
                    )

                    estado = f"GRABANDO | {restante:.1f} s"
                    color = (0, 0, 255)

                    if transcurrido >= DURACION_SECUENCIA:
                        try:
                            normalizada = normalizar_secuencia(
                                secuencia_actual,
                                FRAMES_OBJETIVO,
                            )

                            nuevo_contador = contador + 1
                            destino = carpeta / (
                                f"{etiqueta}_{nuevo_contador:03d}.npy"
                            )

                            np.save(destino, normalizada)
                            contador = nuevo_contador

                            print(f"Muestra real guardada: {destino.name}")

                        except (ValueError, OSError) as error:
                            print(f"Error al guardar muestra: {error}")

                        grabando = False
                        secuencia_actual = []

                else:
                    estado = (
                        f"{etiqueta} | Reales: "
                        f"{contador}/{MUESTRAS_REALES_OBJETIVO}"
                    )
                    color = (0, 255, 0)

                cv2.rectangle(
                    frame, (0, 0), (frame.shape[1], 75), (30, 30, 30), -1
                )

                cv2.putText(
                    frame, estado, (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                    color, 2, cv2.LINE_AA,
                )

                cv2.putText(
                    frame,
                    "S = grabar | Q = salir",
                    (10, 57),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

                cv2.imshow("Captura LSM", frame)
                tecla = cv2.waitKey(1) & 0xFF

                if tecla == ord("q"):
                    break

                if tecla == ord("s") and not grabando:
                    grabando = True
                    inicio_grabacion = time.monotonic()
                    secuencia_actual = []

                    print(f"\nGrabando muestra real {contador + 1}...")

            if contador >= MUESTRAS_REALES_OBJETIVO:
                print("\nSe alcanzó el objetivo de muestras reales.")

    except Exception as error:
        print(f"ERROR: {error}")

    finally:
        if camara is not None:
            camara.release()

        cv2.destroyAllWindows()

    print(f"\nMuestras reales guardadas: {contador}")


# =========================================================
# PROGRAMA PRINCIPAL
# =========================================================

def main():
    print("=" * 55)
    print("CAPTURA Y AUMENTO DE DATOS PARA RECONOCIMIENTO LSM")
    print("=" * 55)

    etiqueta = input(
        "Nombre de la seña (por ejemplo, HOLA): "
    ).strip().upper()

    if not etiqueta or any(
        caracter in etiqueta for caracter in r'\/:*?"<>|'
    ):
        print("ERROR: Nombre de seña no válido.")
        return

    carpeta_original = DATA_DIR / etiqueta
    carpeta_sintetica = SINTETICOS_DIR / etiqueta

    reales = len(contar_muestras(carpeta_original))
    sinteticas = len(contar_muestras(carpeta_sintetica))

    print(f"\nSeña: {etiqueta}")
    print(f"Muestras reales actuales: {reales}")
    print(f"Muestras sintéticas actuales: {sinteticas}")
    print(f"Objetivo real: {MUESTRAS_REALES_OBJETIVO}")
    print(f"Objetivo total: {MUESTRAS_TOTALES_OBJETIVO}")

    if reales < MUESTRAS_REALES_OBJETIVO:
        opcion = input(
            "\n¿Quieres grabar las muestras reales que faltan? (s/n): "
        ).strip().lower()

        if opcion == "s":
            capturar_muestras(etiqueta)

    reales = len(contar_muestras(carpeta_original))

    if reales >= MUESTRAS_REALES_OBJETIVO:
        opcion = input(
            "\n¿Generar las muestras sintéticas que faltan? (s/n): "
        ).strip().lower()

        if opcion == "s":
            generar_muestras_sinteticas(etiqueta)
    else:
        print(
            "\nAún faltan muestras reales. "
            "Completa las 10 antes de generar las sintéticas."
        )

    guardar_metadata(etiqueta)

    reales = len(contar_muestras(carpeta_original))
    sinteticas = len(contar_muestras(carpeta_sintetica))

    print("\n" + "=" * 55)
    print(f"RESULTADO PARA {etiqueta}")
    print("=" * 55)
    print(f"Reales: {reales}")
    print(f"Sintéticas: {sinteticas}")
    print(f"Total: {reales + sinteticas}")
    print(f"Objetivo: {MUESTRAS_TOTALES_OBJETIVO}")
    print(f"Originales: {carpeta_original}")
    print(f"Sintéticas: {carpeta_sintetica}")


if __name__ == "__main__":
    main()