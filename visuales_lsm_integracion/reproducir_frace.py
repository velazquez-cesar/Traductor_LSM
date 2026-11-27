import cv2
import unicodedata
import re
from pathlib import Path

# ==========================================
# CONFIGURACIÓN
# ==========================================

CARPETA_PALABRAS = Path(__file__).parent / "palabras"

EXTENSIONES_VIDEO = [
    ".mp4",
    ".mov",
    ".avi",
    ".mkv"
]


# ==========================================
# NORMALIZAR PALABRAS
# ==========================================

def normalizar(texto):

    texto = texto.lower().strip()

    texto = unicodedata.normalize("NFD", texto)

    texto = "".join(
        caracter for caracter in texto
        if unicodedata.category(caracter) != "Mn"
    )

    return texto


# ==========================================
# BUSCAR VIDEO DE UNA PALABRA
# ==========================================

def buscar_video(palabra):

    palabra_normalizada = normalizar(palabra)

    for carpeta in CARPETA_PALABRAS.iterdir():

        if not carpeta.is_dir():
            continue

        if normalizar(carpeta.name) == palabra_normalizada:

            videos = [
                archivo
                for archivo in carpeta.iterdir()
                if archivo.is_file()
                and archivo.suffix.lower() in EXTENSIONES_VIDEO
            ]

            if videos:
                return sorted(videos)[0]

    return None


# ==========================================
# REPRODUCIR VIDEO
# ==========================================

def reproducir_video(ruta_video, palabra):

    captura = cv2.VideoCapture(str(ruta_video))

    if not captura.isOpened():

        print(f"No se pudo abrir el video: {palabra}")

        return

    fps = captura.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        fps = 30

    tiempo_espera = max(1, int(1000 / fps))

    print(f"Reproduciendo: {palabra}")

    while True:

        correcto, frame = captura.read()

        if not correcto:
            break

        cv2.imshow("Traductor de LSM", frame)

        tecla = cv2.waitKey(tiempo_espera) & 0xFF

        if tecla == ord("q"):
            captura.release()
            cv2.destroyAllWindows()
            return False

    captura.release()

    return True


# ==========================================
# REPRODUCIR FRASE COMPLETA
# ==========================================

def reproducir_frase(frase):

    palabras = re.findall(r"[\wáéíóúüñ]+", frase)

    print("\n================================")
    print("FRASE:", frase)
    print("================================\n")

    for palabra in palabras:

        video = buscar_video(palabra)

        if video is None:

            print(f"No se encontró la palabra: {palabra}")

            continue

        continuar = reproducir_video(video, palabra)

        if continuar is False:
            print("Reproducción detenida.")
            return

    cv2.destroyAllWindows()

    print("\nFrase terminada.")


# ==========================================
# PROGRAMA PRINCIPAL
# ==========================================

def main():

    if not CARPETA_PALABRAS.exists():

        print("No se encontró la carpeta palabras.")

        return

    print("================================")
    print("       TRADUCTOR DE LSM")
    print("================================")

    print("Escribe una frase para reproducirla.")
    print("Escribe SALIR para cerrar el programa.\n")

    while True:

        frase = input("Escribe tu frase: ")

        if frase.lower().strip() == "salir":
            break

        if not frase.strip():
            continue

        reproducir_frase(frase)


if __name__ == "__main__":
    main()