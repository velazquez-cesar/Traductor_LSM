# Modelos, videos y recursos externos

## Modelos entrenados

El repositorio incluye archivos de modelo Keras (`.keras`) con los pesos aprendidos del clasificador, además de los archivos de configuración que acompañan al modelo cuando corresponda.

Los datos originales de entrenamiento no se distribuyen. Por tanto, disponer del modelo entrenado permite utilizar el clasificador, pero no reconstruir exactamente el conjunto de datos con el que fue entrenado.

## Carpeta `palabras/`

La carpeta `palabras/` contiene los videos que utiliza la función de español a representación visual en LSM. Los videos grabados específicamente para el prototipo no se publican.

La estructura conceptual es:

```text
palabras/
├── hola/
│   └── video_de_hola.mp4
├── gracias/
│   └── video_de_gracias.mp4
└── ...
```

Los nombres de las carpetas deben corresponder a las palabras que la aplicación busca. El nombre y formato del archivo de video deben coincidir con lo que espera el código. Revisa la implementación antes de preparar los recursos.

## ¿Son indispensables los videos?

Sí, para la función que representa visualmente una frase mediante videos. Sin videos compatibles, el sistema no puede reproducir las señas correspondientes a esas palabras.

Los videos no son necesarios para el flujo de reconocimiento de señas mediante cámara.

## Cómo conseguir o crear los videos

Una persona que descargue el código puede:

1. Grabar sus propios videos de señas y organizarlos en la estructura indicada.
2. Buscar un conjunto de datos público compatible con el uso previsto.
3. Adaptar el código para utilizar los nombres, formatos y estructura del conjunto de datos elegido.

Como referencia se proporciona este conjunto alojado en Zenodo:

https://zenodo.org/records/6554337

Antes de utilizarlo, consulta su ficha, licencia, condiciones de redistribución, atribución y restricciones. Que un conjunto de datos sea accesible públicamente no significa necesariamente que pueda reutilizarse sin condiciones.

## Recursos que deben acompañar una publicación

Antes de etiquetar una versión como lista para instalar, especifica:

- Ruta exacta del modelo `.keras`.
- Ruta exacta del archivo de configuración.
- Nombre y formato de video admitidos.
- Convención exacta para nombrar carpetas y archivos.
- Si los videos se descargan aparte o se generan localmente.
- Tamaño aproximado de los recursos requeridos.

No publiques videos de terceros sin comprobar sus permisos y licencias.
