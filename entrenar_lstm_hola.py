
from pathlib import Path
import json

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks


# =========================================================
# CONFIGURACIÓN
# =========================================================

BASE_DIR = Path(__file__).resolve().parent

CARPETA_DATOS = BASE_DIR / "datos_holistic"
CARPETA_SINTETICOS = BASE_DIR / "datos_holistic_sinteticos"
CARPETA_MODELOS = BASE_DIR / "modelos_lstm"

ARCHIVO_MODELO = CARPETA_MODELOS / "clasificador_lsm.keras"
ARCHIVO_CONFIG = CARPETA_MODELOS / "config_clasificador_lsm.json"

CLASES = ["HOLA", "GRACIAS", "MAL", "MAS O MENOS", "COMO ESTAS", "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "LL", "M", "N", "Ñ", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z", "SI", "NO", "POR FAVOR", "BUENOS DIAS", "BUENAS TARDES", "BUENAS NOCHES", "ADIOS", "BIENVENIDO", "NOMBRE", "ME GUSTA", "NO ME GUSTA", "IGUAL", "DIFERENTE", "DUDAS", "PERDON", "YO" ]

FRAMES = 30
CARACTERISTICAS_ORIGINALES = 1692

LANDMARKS = 21
COORDENADAS = 3
CARACTERISTICAS = LANDMARKS * COORDENADAS

EPOCAS = 150
TAMANO_LOTE = 16  # Aumentado para mayor estabilidad en el entrenamiento
SEMILLA = 42

# Sección de la mano izquierda del vector Holistic.
INICIO_MANO = 1566
FIN_MANO = 1629

MINIMO_REALES = 5

np.random.seed(SEMILLA)
tf.random.set_seed(SEMILLA)


# =========================================================
# PREPROCESAMIENTO Y NORMALIZACIÓN ESPACIAL
# =========================================================

def normalizar_secuencia(mano):
    """
    Normaliza la mano centrando respecto a la muñeca (landmark 0)
    y escalando por la distancia máxima para hacer el modelo
    invariante a la distancia de la cámara y posición en pantalla.
    """
    # Forma de mano: (FRAMES, 21, 3)
    mano_reshaped = mano.reshape((FRAMES, LANDMARKS, COORDENADAS))
    
    secuencia_normalizada = np.zeros_like(mano_reshaped)
    
    for i in range(FRAMES):
        frame = mano_reshaped[i]
        # Si el frame está vacío (todos ceros), se omite la normalización
        if not np.any(frame):
            continue
            
        # Tomar la muñeca como referencia (landmark 0)
        muñeca = frame[0]
        frame_centrado = frame - muñeca
        
        # Escalar respecto a la distancia máxima desde la muñeca
        distancias = np.linalg.norm(frame_centrado, axis=1)
        max_dist = np.max(distancias)
        
        if max_dist > 0:
            frame_normalizado = frame_centrado / max_dist
        else:
            frame_normalizado = frame_centrado
            
        secuencia_normalizada[i] = frame_normalizado
        
    return secuencia_normalizada.reshape((FRAMES, CARACTERISTICAS))


def aumentar_datos(secuencia):
    """
    Aplica ligeras variaciones aleatorias para robustecer el entrenamiento.
    """
    secuencia = secuencia.reshape((FRAMES, LANDMARKS, COORDENADAS))
    
    # Ruido gaussiano leve
    ruido = np.random.normal(0, 0.01, secuencia.shape)
    secuencia_aug = secuencia + ruido
    
    return secuencia_aug.reshape((FRAMES, CARACTERISTICAS))


# =========================================================
# CARGAR UNA SECUENCIA
# =========================================================

def cargar_secuencia(archivo):
    try:
        datos = np.load(archivo, allow_pickle=False)
    except Exception as error:
        print(f"AVISO: no se pudo leer {archivo}: {error}")
        return None

    if datos.shape != (FRAMES, CARACTERISTICAS_ORIGINALES):
        print(f"AVISO: dimensiones incorrectas en {archivo.name}: {datos.shape}")
        return None

    if not np.isfinite(datos).all():
        print(f"AVISO: valores no finitos en {archivo.name}")
        return None

    mano = datos[:, INICIO_MANO:FIN_MANO].astype(np.float32)
    detectados = np.any(mano != 0, axis=1)

    if detectados.sum() < 5:
        print(f"AVISO: menos de 5 frames con la mano detectada en {archivo.name}")
        return None

    # Aplicar normalización espacial
    mano_normalizada = normalizar_secuencia(mano)
    return mano_normalizada


# =========================================================
# CARGAR MUESTRAS REALES Y SINTÉTICAS
# =========================================================

def cargar_datos():
    X = []
    y = []
    grupos = []

    print("\nBuscando muestras reales y sintéticas...\n")

    for indice_clase, clase in enumerate(CLASES):
        carpeta_real = CARPETA_DATOS / clase
        carpeta_sintetica = CARPETA_SINTETICOS / clase

        if not carpeta_real.exists():
            raise FileNotFoundError(f"No existe la carpeta real de {clase}:\n{carpeta_real}")

        archivos_reales = sorted(carpeta_real.glob("*.npy"))
        archivos_sinteticos = sorted(carpeta_sintetica.glob("*.npy"))

        if len(archivos_reales) < MINIMO_REALES:
            raise ValueError(f"La clase {clase} tiene {len(archivos_reales)} archivos reales. Mínimo {MINIMO_REALES}.")

        validas_reales = 0
        validas_sinteticas = 0
        grupos_por_original = {}

        for archivo in archivos_reales:
            secuencia = cargar_secuencia(archivo)
            if secuencia is None:
                continue

            grupo = f"{clase}__{archivo.stem}"
            grupos_por_original[archivo.stem] = grupo

            X.append(secuencia)
            y.append(indice_clase)
            grupos.append(grupo)
            validas_reales += 1

        originales_ordenados = sorted(archivo.stem for archivo in archivos_reales)

        for indice, archivo in enumerate(archivos_sinteticos):
            secuencia = cargar_secuencia(archivo)
            if secuencia is None or not originales_ordenados:
                continue

            original_stem = originales_ordenados[indice % len(originales_ordenados)]
            grupo = grupos_por_original.get(original_stem)

            if grupo is None:
                continue

            X.append(secuencia)
            y.append(indice_clase)
            grupos.append(grupo)
            validas_sinteticas += 1

        print(f"{clase}: {validas_reales} reales, {validas_sinteticas} sintéticas, {validas_reales + validas_sinteticas} totales")

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.int32)
    grupos = np.asarray(grupos)

    print("\nDatos preparados. Forma de X:", X.shape, "| Forma de y:", y.shape)
    return X, y, grupos


# =========================================================
# DIVIDIR POR GRUPOS DE ORIGEN
# =========================================================

def dividir_datos(X, y, grupos):
    rng = np.random.default_rng(SEMILLA)

    grupos_entrenamiento = set()
    grupos_validacion = set()
    grupos_prueba = set()

    for indice_clase, clase in enumerate(CLASES):
        indices_clase = np.where(y == indice_clase)[0]
        grupos_clase = np.unique(grupos[indices_clase])
        rng.shuffle(grupos_clase)

        cantidad = len(grupos_clase)
        if cantidad < 5:
            raise ValueError(f"La clase {clase} tiene pocas grabaciones originales.")

        n_prueba = max(1, round(cantidad * 0.15))
        n_validacion = max(1, round(cantidad * 0.15))

        while n_prueba + n_validacion >= cantidad:
            if n_validacion > 1:
                n_validacion -= 1
            else:
                n_prueba -= 1

        grupos_prueba.update(grupos_clase[:n_prueba].tolist())
        grupos_validacion.update(grupos_clase[n_prueba:n_prueba + n_validacion].tolist())
        grupos_entrenamiento.update(grupos_clase[n_prueba + n_validacion:].tolist())

    mascara_train = np.isin(grupos, list(grupos_entrenamiento))
    mascara_val = np.isin(grupos, list(grupos_validacion))
    mascara_test = np.isin(grupos, list(grupos_prueba))

    X_train, y_train = X[mascara_train], y[mascara_train]
    X_val, y_val = X[mascara_val], y[mascara_val]
    X_test, y_test = X[mascara_test], y[mascara_test]

    # Aumento de datos solo en entrenamiento para expandir variedad
    X_train_aumentado = [X_train]
    y_train_aumentado = [y_train]
    
    for seq in X_train:
        X_train_aumentado.append(aumentar_datos(seq))
        y_train_aumentado.append(y_train[np.where(X_train == seq)[0][0]]) # O mantener etiqueta directa
        
    # Forma simplificada de duplicar con aumento aleatorio controlado
    X_aug = np.array([aumentar_datos(x) for x in X_train], dtype=np.float32)
    X_train = np.concatenate([X_train, X_aug], axis=0)
    y_train = np.concatenate([y_train, y_train], axis=0)

    return (
        X_train, y_train,
        X_val, y_val,
        X_test, y_test,
        len(grupos_entrenamiento),
        len(grupos_validacion),
        len(grupos_prueba),
    )


# =========================================================
# CONSTRUIR CLASIFICADOR OPTIMIZADO (BiLSTM)
# =========================================================

def construir_modelo():
    entrada = layers.Input(
        shape=(FRAMES, CARACTERISTICAS),
        name="secuencia_landmarks",
    )

    # Uso de Bidirectional LSTM para capturar contexto temporal completo
    x = layers.Bidirectional(
        layers.LSTM(128, return_sequences=True, kernel_regularizer=tf.keras.regularizers.l2(0.001)),
        name="bilstm_1"
    )(entrada)
    x = layers.Dropout(0.4)(x)

    x = layers.Bidirectional(
        layers.LSTM(64, return_sequences=False, kernel_regularizer=tf.keras.regularizers.l2(0.001)),
        name="bilstm_2"
    )(x)
    x = layers.Dropout(0.4)(x)

    x = layers.Dense(64, activation="relu", name="capa_densa_1")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)

    salida = layers.Dense(
        len(CLASES),
        activation="softmax",
        name="clasificacion",
    )(x)

    modelo = models.Model(
        inputs=entrada,
        outputs=salida,
        name="Clasificador_LSM_Optimizado",
    )

    modelo.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0008),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    return modelo


# =========================================================
# ENTRENAR Y EVALUAR
# =========================================================

def main():
    print("=" * 60)
    print("CLASIFICADOR LSM OPTIMIZADO (BiLSTM + Normalización)")
    print("=" * 60)

    CARPETA_MODELOS.mkdir(parents=True, exist_ok=True)

    X, y, grupos = cargar_datos()
    (
        X_train, y_train,
        X_val, y_val,
        X_test, y_test,
        grupos_train,
        grupos_val,
        grupos_test,
    ) = dividir_datos(X, y, grupos)

    print(f"\nTamaño Entrenamiento con Aumento: {len(X_train)}")
    print(f"Tamaño Validación: {len(X_val)}")
    print(f"Tamaño Prueba: {len(X_test)}")

    modelo = construir_modelo()
    modelo.summary()

    parada_temprana = callbacks.EarlyStopping(
        monitor="val_loss",
        patience=20,
        restore_best_weights=True,
    )

    reducir_lr = callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=6,
        min_lr=0.00001,
        verbose=1,
    )

    guardar_mejor_modelo = callbacks.ModelCheckpoint(
        filepath=str(ARCHIVO_MODELO),
        monitor="val_loss",
        save_best_only=True,
        verbose=1,
    )

    print("\nComenzando entrenamiento...")
    historial = modelo.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCAS,
        batch_size=TAMANO_LOTE,
        shuffle=True,
        callbacks=[parada_temprana, reducir_lr, guardar_mejor_modelo],
        verbose=1,
    )

    mejor_modelo = tf.keras.models.load_model(ARCHIVO_MODELO)
    perdida_prueba, exactitud_prueba = mejor_modelo.evaluate(X_test, y_test, verbose=0)

    print(f"\nExactitud final en conjunto de prueba: {exactitud_prueba:.2%}")


if __name__ == "__main__":
    main()