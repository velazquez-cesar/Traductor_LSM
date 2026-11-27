# Integración visual del reconocedor LSM

## Archivos incluidos
- `app.py`: servidor Flask y endpoints de cámara/estado.
- `probar_lstm_hola.py`: copia adaptada para el navegador. No modifica el archivo original.
- `reproducir_frace.py` y `palabras/`: búsqueda y videos de señas por palabra para reproducir frases.
- `templates/index.html`: interfaz web.
- `static/style.css`: estilos de la interfaz.

## Ubicación esperada
Copia la carpeta `visuales` dentro de `~/Desktop/señas/`. El modelo debe seguir en:
- `~/Desktop/señas/modelos_lstm/clasificador_lsm.keras`
- `~/Desktop/señas/modelos_lstm/config_clasificador_lsm.json`

## Ejecutar en macOS
```bash
cd ~/Desktop/señas
source .venv312-oficial/bin/activate
python -m pip install flask
python -m pip install -r visuales_lsm_integracion/requirements-macos.txt
cd visuales_lsm_integracion
python app.py
```
Abre `http://127.0.0.1:5000` en el navegador. Para terminar, presiona `Ctrl+C` en la terminal.

## Notas
- No reemplaces ni edites `~/Desktop/señas/probar_lstm_hola.py`; esta carpeta contiene su versión adaptada.
- El JSON de configuración debe incluir la lista de clases (`clases`, `classes`, `acciones`, `words` o `labels`) y coincidir con las 30 imágenes temporales y 63 características por frame usadas por el modelo.
- El código extrae la mano izquierda, como el script original descrito. Si el entrenamiento usó la mano derecha, hay que cambiar la extracción para que coincida exactamente.
- La cámara se abre cuando se pulsa **Iniciar cámara** y se libera al pulsar **Detener**.
- La aplicación selecciona una cámara integrada enumerada por AVFoundation. Si no encuentra una integrada, informa el error y no cambia a una cámara externa.
- Puedes escribir una frase o reproducir la frase interpretada para ver, en secuencia, los videos disponibles dentro de `palabras/`. Las palabras sin video se indican en la interfaz; la reproducción usa un clip por palabra y no genera una traducción nueva.
