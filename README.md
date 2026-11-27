# Traductor de Lengua de Señas Mexicana (LSM)

Prototipo universitario que busca facilitar la comunicación entre personas oyentes y personas sordas o con dificultades del habla mediante dos funciones: reconocer un conjunto limitado de señas frente a una cámara y representar visualmente en LSM frases escritas en español mediante videos previamente grabados.

> **Estado del proyecto:** prototipo funcional en desarrollo. No es un traductor universal ni sustituye la interpretación profesional. El reconocimiento está limitado a las clases incluidas en el modelo y la traducción depende del vocabulario disponible en videos.

## Funcionalidades

| Funcionalidad | Estado documentado |
|---|---|
| Captura de movimientos con MediaPipe Holistic | Implementada |
| Preparación de secuencias para entrenamiento | Implementada; requiere intervención del usuario |
| Generación de muestras sintéticas | Implementada |
| Entrenamiento del clasificador LSTM | Implementado; lo ejecuta quien reconstruya o actualice el modelo |
| Reconocimiento de señas mediante cámara | Implementado; vocabulario limitado |
| Procesamiento de texto con Qwen | Funciona, pero puede mejorar y cometer errores |
| Reproducción de videos de señas | Implementada; requiere que el usuario consiga y organice los videos |
| Conversión de movimientos a JSON para animación | No implementada; quedó en fase de pruebas |
| Traducción de frases de español a LSM | Funciona como prototipo; requiere mejoras |

## Modos de uso

- **Cámara a texto:** la persona realiza una seña frente a la cámara y el sistema intenta reconocerla. El resultado depende de las clases y muestras con las que se entrenó el modelo.
- **Texto a representación visual:** la persona introduce una frase en español; el sistema la procesa y reproduce los videos disponibles para representar las palabras reconocidas.
- **Ambas funciones:** el prototipo contempla los dos sentidos de interacción, aunque no debe interpretarse como traducción completa y bidireccional de toda la LSM.

## Tecnologías

- Python 3.12
- MediaPipe Holistic
- TensorFlow / Keras
- OpenCV
- Flask
- Ollama y Qwen 3 (etiqueta local: `qwen3:4b`)
- Tkinter
- NumPy
- Requests

También se utilizan módulos de la biblioteca estándar de Python, entre ellos `pathlib`, `collections`, `threading`, `datetime`, `platform`, `json`, `re`, `time`, `math`, `unicodedata`, `sys`, `types` y `unittest`.

## Modelo de reconocimiento

El clasificador informado para este prototipo es una red LSTM bidireccional con:

- Entrada: secuencias de 30 pasos y 63 características por paso.
- Arquitectura: dos capas BiLSTM.
- Capa densa intermedia: 64 neuronas.
- Salida: 49 clases.

Los archivos `.keras` publicados contienen los pesos aprendidos del modelo. Los datos originales de entrenamiento no se incluyen en el repositorio.

## Requisitos generales

- macOS: es el único sistema operativo en el que se ha probado el proyecto hasta ahora.
- Python 3.12. Se recomienda instalarlo desde el instalador oficial de Python y crear un entorno virtual.
- Cámara funcional para el reconocimiento.
- Ollama y el modelo `qwen3:4b` para el procesamiento de texto.
- Dependencias de Python del proyecto.

La compatibilidad de versiones de MediaPipe y TensorFlow puede variar. No se ha verificado el funcionamiento en Windows ni Linux.

## Instalación y ejecución

Consulta [INSTALACION.md](INSTALACION.md). Antes de ejecutar, revisa la estructura real del repositorio y ajusta las rutas o nombres de scripts si tu copia difiere.

Una vez instaladas las dependencias, descargado el modelo de Ollama y colocados los recursos necesarios, el flujo de uso normal consiste en ejecutar la aplicación principal (`app.py`, si ese es el nombre conservado en esta versión). El entrenamiento es un proceso independiente y no necesita ejecutarse cada vez que se utiliza el traductor.

## Datos y videos

Los videos utilizados en el prototipo no se redistribuyen en este repositorio. Para utilizar la función de español a representación visual, cada palabra debe contar con su video correspondiente y estar organizada dentro de `palabras/`.

Consulta [RECURSOS.md](RECURSOS.md) y [ENTRENAMIENTO.md](ENTRENAMIENTO.md). Como punto de partida para buscar datos públicos se señala el conjunto alojado en [Zenodo](https://zenodo.org/records/6554337); revisa sus condiciones de uso y atribución antes de incorporarlo.

## Limitaciones conocidas

- El reconocimiento solo identifica las señas incluidas en el modelo.
- La precisión depende de las muestras de entrenamiento, la ejecución y la posición de la persona frente a la cámara.
- La traducción de frases puede ser incompleta.
- El vocabulario visual depende de los videos disponibles.
- Qwen puede alterar, omitir o interpretar incorrectamente partes del mensaje.
- Las rutas absolutas o cambios en la estructura de carpetas pueden provocar errores.
- La conversión de movimientos a JSON no forma parte de las funciones terminadas.

Más detalles en [LIMITACIONES.md](LIMITACIONES.md).

## Equipo

Proyecto desarrollado en la Universidad Autónoma de Sinaloa, Facultad de Informática Mazatlán, como proyecto universitario.

- **César Velázquez Zamora:** desarrollo backend.
- **Paul Aldebarán Tafolla Brambila:** desarrollo backend.
- **Yara Ximena Covarrubias Bastidas:** desarrollo frontend.

**Asesor:** Héctor Joaquín Escobar Cuevas.

## Colaboraciones

El repositorio se comparte como prototipo abierto a mejoras. Consulta [CONTRIBUTING.md](CONTRIBUTING.md) antes de proponer cambios.

## Licencia

Se propone la licencia MIT para el código fuente. Consulta el archivo [LICENSE](LICENSE). Esta licencia no concede automáticamente derechos sobre videos, conjuntos de datos, marcas o materiales de terceros.
