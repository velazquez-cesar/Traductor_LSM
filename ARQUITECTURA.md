# Arquitectura del sistema

## Visión general

El prototipo reúne dos flujos principales:

1. **Reconocimiento:** captura de movimientos mediante cámara, extracción de características, formación de secuencias y clasificación con una red LSTM.
2. **Texto a representación visual:** recepción de una frase, procesamiento lingüístico mediante Qwen y búsqueda/reproducción de videos asociados a las palabras disponibles.

El entrenamiento es una etapa separada del uso normal de la aplicación.

## Flujo 1: cámara a texto

1. OpenCV obtiene los fotogramas de la cámara.
2. MediaPipe Holistic detecta puntos corporales y de las manos.
3. El sistema prepara secuencias temporales para el clasificador.
4. El modelo LSTM bidireccional predice una de las clases conocidas.
5. La aplicación presenta el resultado reconocido.

El vocabulario reconocido depende de las clases representadas en el modelo entrenado. Una seña que no pertenezca a esas clases no debe considerarse reconocible por el sistema.

## Flujo 2: texto a representación visual

1. El usuario introduce una frase en español.
2. El texto se envía al componente de procesamiento basado en Qwen mediante Ollama.
3. La salida procesada se utiliza para localizar las palabras disponibles.
4. El sistema reproduce los videos correspondientes en el orden establecido por la aplicación.

La calidad del resultado depende tanto del procesamiento de texto como de la cobertura de la carpeta de videos. La salida de Qwen debe considerarse susceptible de errores.

## Entrenamiento

El flujo de preparación y entrenamiento comprende:

1. Grabar ejemplos de señas.
2. Extraer características con MediaPipe.
3. Preparar secuencias de entrenamiento.
4. Generar muestras sintéticas.
5. Entrenar el clasificador LSTM.
6. Guardar el modelo entrenado y su configuración.

Quien solo quiera ejecutar la aplicación no necesita repetir este proceso si dispone de los modelos publicados y de los demás recursos necesarios.

## Tecnologías por función

| Componente | Tecnología |
|---|---|
| Captura de cámara y procesamiento de imagen | OpenCV |
| Detección de puntos corporales y manos | MediaPipe Holistic |
| Clasificación temporal | TensorFlow / Keras |
| Operaciones con datos | NumPy |
| Servidor/interfaz web | Flask |
| Interfaz de escritorio | Tkinter |
| Procesamiento de texto local | Ollama + Qwen 3 (`qwen3:4b`) |
| Comunicación con servicios | Requests |
| Lenguaje | Python 3.12 |

## Componentes independientes

- La reproducción de videos puede funcionar sin el modelo LSTM.
- El reconocimiento puede ejecutarse como un flujo separado del entrenamiento.
- La traducción de texto depende de Ollama/Qwen en la implementación actual.
- El entrenamiento no necesita permanecer activo durante el uso normal.
- La aplicación no requiere ejecutar simultáneamente los scripts de captura y entrenamiento.

## Elemento no implementado

La conversión de movimientos a archivos JSON para animación se exploró mediante pruebas, pero no se considera una funcionalidad terminada ni parte del flujo operativo actual.
