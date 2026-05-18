# Simulación HMM de Clima - Actividad Didáctica 2-M2

## Descripción

Este proyecto implementa en Python un Modelo Oculto de Markov, HMM, aplicado a la simulación probabilística del clima a partir de observaciones visibles de humedad.

El modelo trabaja con estados climáticos ocultos y observaciones visibles. Los estados ocultos representan el clima real del sistema, mientras que las observaciones corresponden a niveles de humedad que permiten analizar el comportamiento del modelo.

## Estados ocultos

- Soleado
- Nublado
- Lluvioso

## Observaciones visibles

- Humedad Baja
- Humedad Media
- Humedad Alta

## Componentes del modelo

### Distribución inicial π

Indica la probabilidad con la que inicia el sistema climático:

- Soleado: 0.6
- Nublado: 0.3
- Lluvioso: 0.1

### Matriz de transición A

Representa la probabilidad de pasar de un estado climático a otro entre un día y el siguiente:

0.7, 0.2, 0.1
0.3, 0.4, 0.3
0.2, 0.3, 0.5

### Matriz de emisión B

Representa la probabilidad de observar cada nivel de humedad según el estado climático oculto:

0.7, 0.2, 0.1
0.2, 0.5, 0.3
0.1, 0.3, 0.6

## Ejecución

Para ejecutar el proyecto:

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python .\main.py

## Archivos principales

- main.py: contiene la lógica del Modelo Oculto de Markov, la interfaz gráfica en Tkinter, la simulación, los cálculos estadísticos, las gráficas y la generación de evidencias.
- requirements.txt: contiene las librerías necesarias para ejecutar el proyecto.
- results/: contiene las evidencias generadas por la simulación.
- docs/: contiene explicaciones académicas de apoyo para la sustentación.

## Evidencias generadas

En la carpeta results se guardan los siguientes archivos:

- simulacion_clima_30_dias.csv
- matriz_confusion.csv
- convergencia.csv
- resumen_resultados.txt
- graficas_resultados.png

## Autor

Pablo Emilio Gómez Gómez

Ingeniería en Desarrollo de Software y Datos

Institución Universitaria Digital de Antioquia
