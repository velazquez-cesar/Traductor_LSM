import re
import unicodedata


# =========================================================
# CONFIGURACIÓN
# =========================================================

MAX_REPETICIONES = 1


# =========================================================
# NORMALIZAR TEXTO
# =========================================================

def normalizar_texto(texto):
    """
    Normaliza mayúsculas, espacios y caracteres Unicode.
    Conserva las tildes y la letra Ñ.
    """

    if not isinstance(texto, str):
        return ""

    texto = unicodedata.normalize("NFC", texto)
    texto = texto.upper()
    texto = re.sub(r"\s+", " ", texto)

    return texto.strip()


# =========================================================
# NORMALIZAR CLASE
# =========================================================

def normalizar_clase(clase):
    """
    Normaliza una clase reconocida por el modelo.
    """

    if not isinstance(clase, str):
        return ""

    return normalizar_texto(clase)


# =========================================================
# FILTRAR CLASES INVÁLIDAS
# =========================================================

def filtrar_clases_invalidas(secuencia, clases_validas=None):
    """
    Elimina elementos vacíos y clases desconocidas
    cuando se proporciona una lista de clases válidas.
    """

    conjunto_validas = None

    if clases_validas is not None:
        conjunto_validas = {
            normalizar_clase(clase)
            for clase in clases_validas
        }

    resultado = []

    for elemento in secuencia:

        clase = normalizar_clase(elemento)

        if not clase:
            continue

        if conjunto_validas is not None:
            if clase not in conjunto_validas:
                continue

        resultado.append(clase)

    return resultado


# =========================================================
# ELIMINAR REPETICIONES CONSECUTIVAS
# =========================================================

def eliminar_repeticiones_consecutivas(
    secuencia,
    max_repeticiones=MAX_REPETICIONES
):
    """
    Reduce las repeticiones consecutivas de una misma clase.

    Ejemplo:
        ['HOLA', 'HOLA', 'HOLA', 'GRACIAS']
        -> ['HOLA', 'GRACIAS']

    No elimina repeticiones separadas por otras clases.

    IMPORTANTE:
    Este filtro debe utilizarse sobre clases individuales
    reconocidas, no sobre palabras completas si las
    repeticiones pueden tener significado.
    """

    if max_repeticiones < 1:
        raise ValueError(
            "max_repeticiones debe ser al menos 1."
        )

    resultado = []
    anterior = None
    repeticiones = 0

    for elemento in secuencia:

        clase = normalizar_clase(elemento)

        if not clase:
            continue

        if clase == anterior:
            repeticiones += 1
        else:
            anterior = clase
            repeticiones = 1

        if repeticiones <= max_repeticiones:
            resultado.append(clase)

    return resultado


# =========================================================
# LIMPIAR SECUENCIA PARA QWEN
# =========================================================

def limpiar_secuencia(
    secuencia,
    clases_validas=None,
    max_repeticiones=MAX_REPETICIONES
):
    """
    Limpia una secuencia de detecciones antes de enviarla
    a Qwen.

    Acepta una lista:
        ['HOLA', 'HOLA', 'M', 'I']

    O una cadena:
        'HOLA HOLA M I'

    Devuelve:
        'HOLA M I'

    Este módulo elimina repeticiones consecutivas,
    normaliza el texto y filtra clases desconocidas.

    No corrige automáticamente letras mal reconocidas
    ni reconstruye palabras incompletas.
    """

    elementos = limpiar_secuencia_lista(
        secuencia,
        clases_validas=clases_validas,
        max_repeticiones=max_repeticiones
    )

    return " ".join(elementos)


def limpiar_secuencia_lista(
    secuencia,
    clases_validas=None,
    max_repeticiones=MAX_REPETICIONES
):
    """Limpia detecciones y conserva cada clase como un elemento."""

    if isinstance(secuencia, str):
        elementos = secuencia.split()
    elif isinstance(secuencia, (list, tuple)):
        elementos = list(secuencia)
    else:
        return []

    elementos = filtrar_clases_invalidas(
        elementos,
        clases_validas=clases_validas
    )

    elementos = eliminar_repeticiones_consecutivas(
        elementos,
        max_repeticiones=max_repeticiones
    )

    return elementos


# =========================================================
# PRUEBAS
# =========================================================

if __name__ == "__main__":

    ejemplos = [
        [
            "HOLA", "HOLA", "Q",
            "COMO", "ESTAS", "ESTAS"
        ],
        [
            "M", "M", "I", "M", "O",
            "N", "B", "R", "E"
        ],
        [
            "H", "O", "L", "A", "A", "A"
        ],
        [
            "Ñ", "M", "I", "M", "Ñ", "O",
            "N", "B", "U", "R", "E",
            "S", "C", "E", "S", "A", "R",
            "R", "R", "R"
        ]
    ]

    for numero, ejemplo in enumerate(ejemplos, start=1):

        print(f"\n{'=' * 45}")
        print(f"EJEMPLO {numero}")
        print("=" * 45)

        print("Original:")
        print(" ".join(ejemplo))

        limpio = limpiar_secuencia(ejemplo)

        print("\nSecuencia limpia:")
        print(limpio)