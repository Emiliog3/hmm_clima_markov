# Explicación académica del modelo HMM de clima

El proyecto implementa un Modelo Oculto de Markov aplicado a la predicción probabilística del clima.

Se denomina modelo oculto porque el estado principal del sistema, es decir, el clima real, se representa como una variable interna del modelo. La humedad, en cambio, se usa como observación visible.

La matriz de transición explica cómo cambia el clima de un día al siguiente. La matriz de emisión explica qué humedad se observa según el estado climático. La distribución inicial indica desde qué estado puede comenzar la simulación.

El análisis de convergencia se realiza ejecutando múltiples simulaciones independientes. En este proyecto, cada simulación corresponde a una secuencia de 30 días. Por eso, 2000 simulaciones no significan 2000 días, sino 2000 repeticiones independientes de una simulación de 30 días.
