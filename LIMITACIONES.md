# Limitaciones y estado actual

El Traductor LSM es un prototipo académico. Sus resultados deben interpretarse considerando las siguientes limitaciones.

## Reconocimiento de señas

- **Vocabulario limitado:** el clasificador solo puede predecir las clases con las que fue entrenado. No reconoce automáticamente cualquier seña de la LSM.
- **Precisión:** puede equivocarse o confundir señas. La precisión depende de la calidad, cantidad y variedad de las muestras.
- **Posición:** la posición de la persona y la cámara puede afectar la captura y el reconocimiento.
- **Generalización:** todavía debe evaluarse de forma sistemática el comportamiento con personas distintas de quienes generaron los datos.
- **Velocidad:** el rendimiento depende del equipo, la cámara y la configuración de inferencia.

No se dispone aquí de una métrica de precisión validada que pueda presentarse como resultado general. No debe publicarse un porcentaje sin indicar el conjunto de prueba y el método de evaluación.

## Traducción de español a representación visual

- La traducción de oraciones completas es parcial y puede no conservar todo el significado.
- El vocabulario está limitado por las palabras para las que existen videos.
- El procesamiento de Qwen puede cometer errores, modificar el significado u omitir información.
- No se ha establecido una implementación gramatical completa de la LSM.
- No se debe afirmar que el sistema aplica correctamente una estructura gramatical formal de LSM.

La salida es una representación basada en los recursos disponibles, no una traducción lingüística completa garantizada.

## Dependencias y portabilidad

- El proyecto solo se ha probado en macOS.
- Se utiliza Python 3.12 por compatibilidad con el entorno de MediaPipe utilizado durante el desarrollo.
- No se ha comprobado la instalación en Windows ni Linux.
- Los cambios de rutas y nombres de carpetas pueden causar errores.
- Las versiones incompatibles de dependencias pueden impedir importar módulos o cargar modelos.

## Funcionalidad no terminada

La conversión de movimientos a archivos JSON para animación quedó en fase de pruebas y no se considera viable ni terminada en esta versión.

## Problemas conocidos

- Errores de precisión en el reconocimiento.
- Respuestas o transformaciones incorrectas del texto por parte de Qwen.
- Errores ocasionados por cambios en las rutas o direcciones de carpetas.
- Posibles incompatibilidades de dependencias al instalar el proyecto en otros equipos.

## Trabajo futuro recomendado

1. Construir un conjunto de prueba independiente y publicar métricas por clase.
2. Ampliar y equilibrar el vocabulario de señas.
3. Evaluar el modelo con distintas personas, distancias y posiciones.
4. Mejorar las instrucciones y validaciones de Qwen para evitar alteraciones del significado.
5. Definir e implementar un proceso de traducción que considere la gramática de la LSM con validación de personas competentes en la lengua.
6. Hacer configurables las rutas y eliminar dependencias de rutas absolutas.
7. Probar la instalación en otros sistemas operativos.
8. Documentar versiones exactas y automatizar la instalación.
