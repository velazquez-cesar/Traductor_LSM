# Instalación y ejecución

Esta guía describe el entorno en el que se desarrolló el prototipo. La instalación puede requerir ajustes según las versiones disponibles de las dependencias.

## 1. Entorno probado

- Sistema operativo: macOS.
- Python: 3.12.
- MediaPipe: se desarrolló con una versión compatible con Python 3.12.

No se ha validado la instalación en Windows ni Linux. No se recomienda asumir que versiones posteriores de Python funcionarán con las dependencias utilizadas.

## 2. Instalar Python

1. Descarga Python 3.12 desde el sitio oficial: https://www.python.org/downloads/
2. Utiliza el instalador correspondiente a tu equipo.
3. Comprueba la versión desde una terminal:

```bash
python3.12 --version
```

Debe mostrar una versión 3.12.x.

## 3. Obtener el proyecto y crear el entorno virtual

Clona el repositorio o descarga su contenido. Desde la carpeta raíz:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python --version
```

En macOS y Linux, el último comando debe mostrar Python 3.12.x. En Windows, la activación suele realizarse con:

```powershell
.venv\Scripts\Activate.ps1
```

## 4. Instalar dependencias

Si el repositorio incluye `requirements.txt`, instala las dependencias con:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Si todavía no existe un `requirements.txt`, créalo a partir del entorno funcional del proyecto. No conviene inventar versiones: registra las versiones que realmente se probaron. Entre las dependencias principales se encuentran MediaPipe, TensorFlow, OpenCV, Flask, NumPy y Requests.

## 5. Instalar Ollama y Qwen

1. Descarga e instala Ollama desde https://ollama.com/
2. Abre una terminal y descarga el modelo utilizado:

```bash
ollama pull qwen3:4b
```

3. Comprueba que esté disponible:

```bash
ollama list
```

La aplicación utiliza Ollama localmente para procesar texto. Si Ollama no está instalado, el servicio no está activo o el modelo no está descargado, la función de traducción que depende de él no podrá ejecutarse correctamente.

## 6. Preparar la cámara

Conecta una cámara compatible y concede a la aplicación los permisos de acceso correspondientes en macOS. La cámara es necesaria para el reconocimiento de señas, pero no para reproducir videos de palabras.

## 7. Preparar recursos

- Coloca el modelo `.keras` y su archivo de configuración en las rutas que espera el código.
- Prepara la carpeta `palabras/` con los videos requeridos para la representación visual.
- Comprueba que las rutas utilizadas por los scripts sean relativas al proyecto o estén configuradas para el equipo actual.

La estructura esperada de `palabras/` se explica en [RECURSOS.md](RECURSOS.md).

## 8. Ejecutar la aplicación

En la versión documentada, el flujo de uso habitual consiste en iniciar Ollama y ejecutar la aplicación principal:

```bash
python app.py
```

**Importante:** confirma que el archivo principal de tu repositorio se llame `app.py`. Si tiene otro nombre, utiliza el nombre real. El entrenamiento de modelos es independiente del uso cotidiano y no necesita repetirse mientras se utilice un modelo ya entrenado.

## Problemas frecuentes

- **MediaPipe no instala o no importa:** comprueba que el entorno utiliza Python 3.12 y que instalaste las dependencias dentro del entorno virtual.
- **No se encuentra Qwen:** ejecuta `ollama list` y confirma que aparece `qwen3:4b`.
- **No conecta con Ollama:** verifica que Ollama esté abierto y funcionando localmente.
- **No se encuentra un video:** revisa el nombre de la carpeta, el nombre del archivo y la ruta esperada por el código.
- **No se detecta la cámara:** revisa permisos de macOS, conexión y selección del dispositivo.
- **El modelo no carga:** comprueba que el archivo `.keras`, la configuración y las versiones de TensorFlow/Keras coincidan con las utilizadas para entrenarlo.

## Antes de publicar una versión definitiva

Completa esta guía con las versiones exactas de cada dependencia, los comandos probados en una instalación limpia, el nombre real de la aplicación principal y las rutas definitivas de los modelos.
