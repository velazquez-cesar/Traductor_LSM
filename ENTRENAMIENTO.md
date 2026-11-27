# Captura de datos y entrenamiento

Esta guía resume el proceso que debe seguir una persona que quiera ampliar el vocabulario reconocido o entrenar nuevamente el clasificador.

## Antes de comenzar

Se requiere:

- Python 3.12 y el entorno de dependencias instalado.
- Cámara funcional.
- Scripts de captura, preparación y entrenamiento incluidos en el repositorio.
- Conocimiento básico de ejecución de scripts de Python.
- Espacio suficiente para almacenar las muestras y el modelo resultante.

Los nombres y argumentos exactos de los scripts deben consultarse en el código de la versión descargada.

## Proceso general

### 1. Definir las señas

Antes de grabar, decide qué señas formarán parte del vocabulario. El script de entrenamiento debe incluir o leer la lista de clases que se desean entrenar.

Se recomienda mantener esa lista en un único lugar configurable, en vez de modificar varias partes del código. Añade una clase solo después de contar con ejemplos suficientes y revisar que su etiqueta esté escrita de forma consistente.

### 2. Grabar muestras

Graba ejemplos de cada seña con la cámara y sigue las instrucciones del script de captura. Procura:

- Mantener una ejecución consistente del proceso de captura.
- Registrar correctamente la etiqueta de cada seña.
- Obtener varias muestras por clase.
- Evitar que todos los ejemplos sean prácticamente idénticos.
- Revisar que las manos y movimientos relevantes sean visibles.

### 3. Preparar secuencias

El sistema prepara secuencias temporales para alimentar el modelo. La configuración informada utiliza 30 pasos por secuencia y 63 características por paso.

### 4. Generar muestras sintéticas

El proyecto incluye un proceso de generación de muestras sintéticas para ampliar los datos disponibles. Estas muestras complementan los ejemplos grabados; no sustituyen la necesidad de datos reales variados y correctamente etiquetados.

### 5. Entrenar el modelo

El clasificador documentado es bidireccional:

- Dos capas BiLSTM.
- Una capa densa de 64 neuronas.
- Una salida de 49 clases.
- Entrada de 30 × 63 características.

El resultado del entrenamiento se guarda como modelo Keras (`.keras`) junto con la configuración necesaria para interpretarlo.

### 6. Validar

No basta con comprobar que el entrenamiento termina. Prueba el modelo con ejemplos que no se hayan utilizado para entrenarlo. Revisa especialmente las confusiones entre señas, la estabilidad de las predicciones y el comportamiento con distintas personas y posiciones.

## Recomendaciones

- Mantén separados los datos originales, los sintéticos y los datos de prueba.
- Conserva un registro de las clases y el número de muestras por clase.
- No evalúes el modelo únicamente con los mismos ejemplos usados durante el entrenamiento.
- Al cambiar el número de clases o la forma de entrada, actualiza también la configuración y la aplicación que carga el modelo.
- Documenta las versiones de TensorFlow/Keras con las que se entrenó el archivo publicado.

## Datos no incluidos

Los datos de entrenamiento originales no se publican en el repositorio. Se comparten los pesos/modelos ya entrenados, cuando estén disponibles. Quien desee reproducir el entrenamiento deberá generar sus propias muestras o utilizar un conjunto de datos público cuya licencia permita el uso previsto.
