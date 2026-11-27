from pathlib import Path

import numpy as np


# =========================================================
# CONFIGURACIÓN
# =========================================================

BASE_DIR = Path(__file__).resolve().parent

DATOS_ORIGINALES = BASE_DIR / "datos_holistic"
DATOS_SINTETICOS = BASE_DIR / "datos_holistic_sinteticos"

# Número de variantes por muestra original.
VARIANTES_POR_MUESTRA = 4

# Intensidad de las perturbaciones.
RUIDO_STD = 0.005

# Semilla para reproducir los resultados.
SEMILLA = 42

# Evita generar variantes de muestras con valores inválidos.
EXIGIR_VALORES_FINITOS = True


# =========================================================
# GENERADOR
# =========================================================

rng = np.random.default_rng(SEMILLA)


def generar_variante(secuencia):
    """
    Genera una variante sintética de una secuencia.

    Conserva las dimensiones originales y aplica pequeñas
    perturbaciones numéricas a las características.

    IMPORTANTE:
    Este método es una aproximación inicial. No conoce la
    estructura semántica de las 1692 características, por lo
    que sus resultados deben validarse antes del entrenamiento.
    """

    datos = secuencia.astype(np.float32, copy=True)

    # Ruido gaussiano pequeño.
    ruido = rng.normal(
        loc=0.0,
        scale=RUIDO_STD,
        size=datos.shape,
    ).astype(np.float32)

    sintetica = datos + ruido

    return sintetica.astype(np.float32)


def procesar_muestras():
    if not DATOS_ORIGINALES.exists():
        raise FileNotFoundError(
            f"No existe la carpeta: {DATOS_ORIGINALES}"
        )

    archivos = sorted(DATOS_ORIGINALES.rglob("*.npy"))

    if not archivos:
        print("No se encontraron archivos .npy.")
        return

    total_originales = 0
    total_sinteticos = 0
    errores = []

    print(f"Carpeta original: {DATOS_ORIGINALES}")
    print(f"Carpeta sintética: {DATOS_SINTETICOS}")
    print(f"Archivos encontrados: {len(archivos)}")
    print()

    for archivo in archivos:
        try:
            secuencia = np.load(
                archivo,
                allow_pickle=False,
            )

            if secuencia.ndim != 2:
                raise ValueError(
                    f"Dimensiones inesperadas: {secuencia.shape}"
                )

            if EXIGIR_VALORES_FINITOS:
                if not np.isfinite(secuencia).all():
                    raise ValueError(
                        "La secuencia contiene NaN o infinito."
                    )

            # Conservamos la estructura de carpetas por seña.
            ruta_relativa = archivo.relative_to(
                DATOS_ORIGINALES
            )

            carpeta_salida = (
                DATOS_SINTETICOS
                / ruta_relativa.parent
            )

            carpeta_salida.mkdir(
                parents=True,
                exist_ok=True,
            )

            total_originales += 1

            for indice in range(
                1,
                VARIANTES_POR_MUESTRA + 1,
            ):
                variante = generar_variante(secuencia)

                nombre = (
                    f"{archivo.stem}"
                    f"_sintetica_{indice:02d}.npy"
                )

                destino = carpeta_salida / nombre

                # No sobrescribimos archivos existentes.
                if destino.exists():
                    continue

                np.save(
                    destino,
                    variante,
                    allow_pickle=False,
                )

                total_sinteticos += 1

        except Exception as error:
            errores.append((archivo, str(error)))

    print("=" * 55)
    print("RESULTADOS")
    print("=" * 55)
    print(f"Muestras originales procesadas: {total_originales}")
    print(f"Muestras sintéticas nuevas: {total_sinteticos}")
    print(f"Variantes configuradas por muestra: {VARIANTES_POR_MUESTRA}")
    print(f"Errores: {len(errores)}")

    if errores:
        print("\nArchivos con problemas:")

        for archivo, mensaje in errores:
            print(f"- {archivo}: {mensaje}")

    print(
        "\nLas muestras originales permanecen intactas."
    )


if __name__ == "__main__":
    procesar_muestras()