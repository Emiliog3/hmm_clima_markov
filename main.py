# -*- coding: utf-8 -*-

"""
Proyecto: Simulación HMM de Clima
Actividad didáctica 2-M2

Este programa implementa un Modelo Oculto de Markov (HMM) aplicado a la predicción
probabilística del clima, tomando como observaciones visibles los niveles de humedad.

Estados ocultos:
- Soleado
- Nublado
- Lluvioso

Observaciones visibles:
- Humedad Baja
- Humedad Media
- Humedad Alta
"""

# Cómo se lee: importamos tkinter con el alias tk.
# Para qué sirve: permite crear la ventana visual de la simulación.
import tkinter as tk

# Cómo se lee: importamos messagebox desde tkinter.
# Para qué sirve: permite mostrar mensajes emergentes cuando algo sale bien o hay errores.
from tkinter import messagebox

# Cómo se lee: importamos os.
# Para qué sirve: permite crear carpetas y manejar rutas de archivos.
import os

# Cómo se lee: importamos Counter.
# Para qué sirve: permite contar cuántas veces aparece cada estado o cada observación.
from collections import Counter

# Cómo se lee: importamos numpy como np.
# Para qué sirve: permite trabajar con matrices, probabilidades y selección aleatoria.
import numpy as np

# Cómo se lee: importamos pandas como pd.
# Para qué sirve: permite crear tablas y exportar resultados en CSV.
import pandas as pd

# Cómo se lee: importamos Figure de matplotlib.
# Para qué sirve: permite construir gráficas dentro de la ventana.
from matplotlib.figure import Figure

# Cómo se lee: importamos FigureCanvasTkAgg.
# Para qué sirve: permite insertar gráficas de matplotlib dentro de Tkinter.
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


class HMMClima:
    """
    Esta clase representa el Modelo Oculto de Markov aplicado al clima.
    """

    def __init__(self, estados, observaciones, inicial, transicion, emision, semilla=42):
        # Cómo se lee: self.estados guarda la lista de estados ocultos.
        # Para qué sirve: representa el clima real que no se observa directamente.
        self.estados = estados

        # Cómo se lee: self.observaciones guarda las observaciones visibles.
        # Para qué sirve: representa la humedad observada que ayuda a inferir el clima.
        self.observaciones = observaciones

        # Cómo se lee: convertimos la distribución inicial en arreglo de numpy.
        # Para qué sirve: permite escoger probabilísticamente el primer estado.
        self.inicial = np.array(inicial, dtype=float)

        # Cómo se lee: convertimos la matriz de transición en arreglo de numpy.
        # Para qué sirve: define cómo se pasa de un estado climático a otro.
        self.transicion = np.array(transicion, dtype=float)

        # Cómo se lee: convertimos la matriz de emisión en arreglo de numpy.
        # Para qué sirve: define qué humedad puede observarse según cada estado oculto.
        self.emision = np.array(emision, dtype=float)

        # Cómo se lee: creamos un generador aleatorio con semilla.
        # Para qué sirve: permite que los resultados puedan reproducirse.
        self.rng = np.random.default_rng(semilla)

        # Cómo se lee: validamos que las probabilidades estén bien construidas.
        # Para qué sirve: evita ejecutar una simulación con matrices inválidas.
        self.validar_modelo()

    def validar_modelo(self):
        # Cómo se lee: revisamos que la distribución inicial sume 1.
        # Para qué sirve: una distribución de probabilidad válida debe sumar 100%.
        if not np.isclose(self.inicial.sum(), 1.0):
            raise ValueError("La distribución inicial debe sumar 1.")

        # Cómo se lee: revisamos que cada fila de la matriz de transición sume 1.
        # Para qué sirve: desde cada estado, todas las probabilidades de cambio deben sumar 100%.
        if not np.allclose(self.transicion.sum(axis=1), 1.0):
            raise ValueError("Cada fila de la matriz de transición debe sumar 1.")

        # Cómo se lee: revisamos que cada fila de la matriz de emisión sume 1.
        # Para qué sirve: desde cada estado, todas las probabilidades de humedad deben sumar 100%.
        if not np.allclose(self.emision.sum(axis=1), 1.0):
            raise ValueError("Cada fila de la matriz de emisión debe sumar 1.")

    def simular(self, dias=30):
        # Cómo se lee: seleccionamos el primer estado con la distribución inicial.
        # Para qué sirve: define cómo inicia la cadena de Markov.
        estado_actual = self.rng.choice(len(self.estados), p=self.inicial)

        # Cómo se lee: creamos listas vacías para guardar estados y observaciones.
        # Para qué sirve: almacenan los resultados día por día.
        estados_generados = []
        observaciones_generadas = []

        # Cómo se lee: repetimos el proceso por la cantidad de días definida.
        # Para qué sirve: genera la simulación completa de la secuencia climática.
        for _ in range(dias):
            # Cómo se lee: guardamos el estado oculto actual.
            # Para qué sirve: conserva el clima real simulado de ese día.
            estados_generados.append(estado_actual)

            # Cómo se lee: generamos una observación según la matriz de emisión.
            # Para qué sirve: produce la humedad visible asociada al estado oculto.
            observacion = self.rng.choice(len(self.observaciones), p=self.emision[estado_actual])

            # Cómo se lee: guardamos la observación generada.
            # Para qué sirve: conserva la humedad observada de ese día.
            observaciones_generadas.append(observacion)

            # Cómo se lee: elegimos el siguiente estado según la matriz de transición.
            # Para qué sirve: aplica la propiedad de Markov: el futuro depende del estado presente.
            estado_actual = self.rng.choice(len(self.estados), p=self.transicion[estado_actual])

        # Cómo se lee: retornamos las dos secuencias generadas.
        # Para qué sirve: permite analizarlas y graficarlas.
        return estados_generados, observaciones_generadas

    def distribucion_estacionaria(self, iteraciones=10000, tolerancia=1e-12):
        # Cómo se lee: empezamos con una distribución uniforme.
        # Para qué sirve: sirve como punto de partida para calcular la convergencia teórica.
        distribucion = np.ones(len(self.estados)) / len(self.estados)

        # Cómo se lee: multiplicamos muchas veces por la matriz de transición.
        # Para qué sirve: permite encontrar la distribución de largo plazo.
        for _ in range(iteraciones):
            nueva = distribucion @ self.transicion
            if np.max(np.abs(nueva - distribucion)) < tolerancia:
                return nueva
            distribucion = nueva

        # Cómo se lee: retornamos la última distribución calculada.
        # Para qué sirve: entrega una aproximación si no se detuvo antes.
        return distribucion

    def probabilidad_secuencia(self, estados, observaciones):
        # Cómo se lee: iniciamos la probabilidad con el primer estado y su observación.
        # Para qué sirve: calcula la probabilidad completa de la secuencia simulada.
        prob = self.inicial[estados[0]] * self.emision[estados[0], observaciones[0]]

        # Cómo se lee: recorremos desde el segundo día hasta el final.
        # Para qué sirve: multiplica transiciones y emisiones, como indicó el profesor.
        for i in range(1, len(estados)):
            estado_anterior = estados[i - 1]
            estado_actual = estados[i]
            observacion_actual = observaciones[i]
            prob *= self.transicion[estado_anterior, estado_actual]
            prob *= self.emision[estado_actual, observacion_actual]

        # Cómo se lee: retornamos la probabilidad acumulada.
        # Para qué sirve: muestra qué tan probable fue la secuencia completa.
        return prob


class AplicacionHMMClima:
    """
    Esta clase construye la ventana gráfica del simulador.
    """

    def __init__(self, root):
        # Cómo se lee: root es la ventana principal.
        # Para qué sirve: sobre ella se dibuja todo el tablero.
        self.root = root

        # Cómo se lee: configuramos el título de la ventana.
        # Para qué sirve: identifica el programa en el sistema.
        self.root.title("Simulación HMM de Clima - Actividad 2-M2")

        # Cómo se lee: configuramos el tamaño de la ventana.
        # Para qué sirve: permite mostrar el tablero completo.
        self.root.geometry("1200x760")

        # Cómo se lee: configuramos el fondo de la ventana.
        # Para qué sirve: da una apariencia visual más ordenada.
        self.root.configure(bg="#0f172a")

        # Cómo se lee: definimos los estados ocultos.
        # Para qué sirve: representan el clima real no observable directamente.
        self.estados = ["Soleado", "Nublado", "Lluvioso"]

        # Cómo se lee: definimos las observaciones visibles.
        # Para qué sirve: representan los niveles de humedad observados.
        self.observaciones = ["Humedad Baja", "Humedad Media", "Humedad Alta"]

        # Cómo se lee: definimos colores para cada estado oculto.
        # Para qué sirve: facilita distinguir visualmente los estados en pantalla.
        self.colores_estados = {
            "Soleado": "#ffd60a",
            "Nublado": "#7dd3fc",
            "Lluvioso": "#1d4ed8"
        }

        # Cómo se lee: definimos colores para cada observación.
        # Para qué sirve: facilita distinguir los niveles de humedad.
        self.colores_observaciones = {
            "Humedad Baja": "#fef9c3",
            "Humedad Media": "#93c5fd",
            "Humedad Alta": "#2563eb"
        }

        # Cómo se lee: creamos variables para guardar resultados.
        # Para qué sirve: permiten reutilizar los datos en estadísticas, animación y archivos.
        self.modelo = None
        self.estados_simulados = []
        self.observaciones_simuladas = []
        self.indice_animacion = 0
        self.trabajo_animacion = None

        # Cómo se lee: creamos carpetas de resultados.
        # Para qué sirve: allí se guardan evidencias para el documento y GitHub.
        os.makedirs("results", exist_ok=True)
        os.makedirs("assets", exist_ok=True)

        # Cómo se lee: construimos la interfaz.
        # Para qué sirve: crea títulos, entradas, botones, tablero y gráficas.
        self.construir_interfaz()

    def construir_interfaz(self):
        # Cómo se lee: creamos el título principal.
        # Para qué sirve: presenta el tema del proyecto.
        titulo = tk.Label(
            self.root,
            text="Simulación HMM de Clima",
            bg="#0f172a",
            fg="white",
            font=("Arial", 24, "bold")
        )
        titulo.pack(pady=12)

        # Cómo se lee: creamos un subtítulo explicativo.
        # Para qué sirve: conecta el tablero con el concepto de HMM.
        subtitulo = tk.Label(
            self.root,
            text="Estados ocultos: clima real | Observaciones visibles: humedad | Modelo probabilístico de Markov",
            bg="#0f172a",
            fg="#cbd5e1",
            font=("Arial", 12)
        )
        subtitulo.pack(pady=4)

        # Cómo se lee: creamos un contenedor principal.
        # Para qué sirve: organiza la pantalla en zona izquierda y zona derecha.
        contenedor = tk.Frame(self.root, bg="#0f172a")
        contenedor.pack(fill="both", expand=True, padx=15, pady=10)

        # Cómo se lee: creamos el panel izquierdo.
        # Para qué sirve: allí se ubican los parámetros configurables.
        panel_izquierdo = tk.Frame(contenedor, bg="#111827", width=360)
        panel_izquierdo.pack(side="left", fill="y", padx=(0, 12))

        # Cómo se lee: creamos el panel derecho.
        # Para qué sirve: allí se muestran simulación, resultados y gráficas.
        panel_derecho = tk.Frame(contenedor, bg="#0f172a")
        panel_derecho.pack(side="right", fill="both", expand=True)

        # Cómo se lee: agregamos explicación conceptual.
        # Para qué sirve: ayuda a sustentar la comprensión del HMM.
        tk.Label(
            panel_izquierdo,
            text="Configuración del modelo",
            bg="#111827",
            fg="white",
            font=("Arial", 16, "bold")
        ).pack(pady=12)

        texto_conceptual = (
            "En este HMM, el clima real es el estado oculto.\n"
            "La humedad es la observación visible.\n"
            "La matriz de transición indica cómo cambia el clima.\n"
            "La matriz de emisión indica qué humedad se observa."
        )

        tk.Label(
            panel_izquierdo,
            text=texto_conceptual,
            bg="#111827",
            fg="#d1d5db",
            justify="left",
            font=("Arial", 10)
        ).pack(padx=12, pady=8, anchor="w")

        # Cómo se lee: caja para matriz de transición.
        # Para qué sirve: permite modificar probabilidades de cambio entre estados.
        tk.Label(
            panel_izquierdo,
            text="Matriz de transición A",
            bg="#111827",
            fg="white",
            font=("Arial", 11, "bold")
        ).pack(anchor="w", padx=12, pady=(10, 2))

        self.txt_transicion = tk.Text(panel_izquierdo, height=4, width=38, font=("Consolas", 10))
        self.txt_transicion.pack(padx=12)
        self.txt_transicion.insert("1.0", "0.7, 0.2, 0.1\n0.3, 0.4, 0.3\n0.2, 0.3, 0.5")

        # Cómo se lee: caja para matriz de emisión.
        # Para qué sirve: permite modificar probabilidades de humedad según clima.
        tk.Label(
            panel_izquierdo,
            text="Matriz de emisión B",
            bg="#111827",
            fg="white",
            font=("Arial", 11, "bold")
        ).pack(anchor="w", padx=12, pady=(10, 2))

        self.txt_emision = tk.Text(panel_izquierdo, height=4, width=38, font=("Consolas", 10))
        self.txt_emision.pack(padx=12)
        self.txt_emision.insert("1.0", "0.7, 0.2, 0.1\n0.2, 0.5, 0.3\n0.1, 0.3, 0.6")

        # Cómo se lee: caja para distribución inicial.
        # Para qué sirve: permite definir la probabilidad del primer día.
        tk.Label(
            panel_izquierdo,
            text="Distribución inicial π",
            bg="#111827",
            fg="white",
            font=("Arial", 11, "bold")
        ).pack(anchor="w", padx=12, pady=(10, 2))

        self.txt_inicial = tk.Entry(panel_izquierdo, width=38, font=("Consolas", 10))
        self.txt_inicial.pack(padx=12)
        self.txt_inicial.insert(0, "0.6, 0.3, 0.1")

        # Cómo se lee: entrada para días simulados.
        # Para qué sirve: define la longitud de la simulación principal.
        tk.Label(panel_izquierdo, text="Días a simular", bg="#111827", fg="white").pack(anchor="w", padx=12, pady=(10, 2))
        self.txt_dias = tk.Entry(panel_izquierdo, width=12)
        self.txt_dias.pack(anchor="w", padx=12)
        self.txt_dias.insert(0, "30")

        # Cómo se lee: entrada para simulaciones de convergencia.
        # Para qué sirve: permite demostrar estabilidad con muchas corridas.
        tk.Label(panel_izquierdo, text="Simulaciones para convergencia", bg="#111827", fg="white").pack(anchor="w", padx=12, pady=(10, 2))
        self.txt_simulaciones = tk.Entry(panel_izquierdo, width=12)
        self.txt_simulaciones.pack(anchor="w", padx=12)
        self.txt_simulaciones.insert(0, "2000")

        # Cómo se lee: entrada para velocidad.
        # Para qué sirve: controla el tiempo entre cambios de la animación.
        tk.Label(panel_izquierdo, text="Velocidad animación ms", bg="#111827", fg="white").pack(anchor="w", padx=12, pady=(10, 2))
        self.txt_velocidad = tk.Entry(panel_izquierdo, width=12)
        self.txt_velocidad.pack(anchor="w", padx=12)
        self.txt_velocidad.insert(0, "300")

        # Cómo se lee: entrada para semilla.
        # Para qué sirve: permite repetir los mismos resultados cuando se desea.
        tk.Label(panel_izquierdo, text="Semilla aleatoria", bg="#111827", fg="white").pack(anchor="w", padx=12, pady=(10, 2))
        self.txt_semilla = tk.Entry(panel_izquierdo, width=12)
        self.txt_semilla.pack(anchor="w", padx=12)
        self.txt_semilla.insert(0, "42")

        # Cómo se lee: botón para ejecutar.
        # Para qué sirve: inicia la simulación y genera resultados.
        tk.Button(
            panel_izquierdo,
            text="Ejecutar simulación",
            command=self.ejecutar_simulacion,
            bg="#22c55e",
            fg="white",
            font=("Arial", 11, "bold"),
            width=25
        ).pack(pady=15)

        # Cómo se lee: botón para animar.
        # Para qué sirve: muestra día por día cómo cambia el estado del clima.
        tk.Button(
            panel_izquierdo,
            text="Reproducir animación",
            command=self.iniciar_animacion,
            bg="#2563eb",
            fg="white",
            font=("Arial", 11, "bold"),
            width=25
        ).pack(pady=4)

        # Cómo se lee: botón para guardar evidencias.
        # Para qué sirve: exporta tablas e imágenes para Word y GitHub.
        tk.Button(
            panel_izquierdo,
            text="Guardar evidencias",
            command=self.guardar_evidencias,
            bg="#9333ea",
            fg="white",
            font=("Arial", 11, "bold"),
            width=25
        ).pack(pady=4)

        # Cómo se lee: zona superior del panel derecho.
        # Para qué sirve: muestra el estado actual de la simulación.
        self.lbl_estado = tk.Label(
            panel_derecho,
            text="Estado oculto actual: --",
            bg="#0f172a",
            fg="white",
            font=("Arial", 18, "bold")
        )
        self.lbl_estado.pack(pady=8)

        self.lbl_observacion = tk.Label(
            panel_derecho,
            text="Observación visible: --",
            bg="#0f172a",
            fg="#cbd5e1",
            font=("Arial", 14)
        )
        self.lbl_observacion.pack(pady=3)

        # Cómo se lee: lienzo para animación.
        # Para qué sirve: dibuja los estados y la observación actual.
        self.canvas_animacion = tk.Canvas(panel_derecho, height=210, bg="#020617", highlightthickness=0)
        self.canvas_animacion.pack(fill="x", padx=8, pady=8)

        # Cómo se lee: área de texto para resultados.
        # Para qué sirve: muestra estadísticas y explicación de la simulación.
        self.txt_resultados = tk.Text(
            panel_derecho,
            height=12,
            bg="#020617",
            fg="#e5e7eb",
            font=("Consolas", 10),
            wrap="word"
        )
        self.txt_resultados.pack(fill="x", padx=8, pady=8)

        # Cómo se lee: marco para gráfica.
        # Para qué sirve: allí se insertan las visualizaciones de matplotlib.
        self.marco_grafica = tk.Frame(panel_derecho, bg="#0f172a")
        self.marco_grafica.pack(fill="both", expand=True, padx=8, pady=8)

        # Cómo se lee: dibujamos un mensaje inicial.
        # Para qué sirve: indica que falta ejecutar la simulación.
        self.dibujar_animacion_inicial()

    def leer_matriz(self, texto):
        # Cómo se lee: separamos el texto por líneas.
        # Para qué sirve: cada línea representa una fila de la matriz.
        filas = texto.strip().splitlines()

        # Cómo se lee: convertimos cada fila en valores decimales.
        # Para qué sirve: transforma el texto escrito en números reales.
        matriz = []
        for fila in filas:
            valores = [float(x.strip()) for x in fila.split(",")]
            matriz.append(valores)

        # Cómo se lee: retornamos la matriz como arreglo numpy.
        # Para qué sirve: permite usarla en cálculos probabilísticos.
        return np.array(matriz, dtype=float)

    def leer_vector(self, texto):
        # Cómo se lee: separamos el texto por comas.
        # Para qué sirve: convierte la distribución inicial en números.
        valores = [float(x.strip()) for x in texto.strip().split(",")]

        # Cómo se lee: retornamos el vector como arreglo numpy.
        # Para qué sirve: permite usarlo en el modelo.
        return np.array(valores, dtype=float)

    def ejecutar_simulacion(self):
        try:
            # Cómo se lee: leemos los parámetros escritos por el usuario.
            # Para qué sirve: permite ejecutar el modelo con la configuración actual.
            transicion = self.leer_matriz(self.txt_transicion.get("1.0", "end"))
            emision = self.leer_matriz(self.txt_emision.get("1.0", "end"))
            inicial = self.leer_vector(self.txt_inicial.get())

            dias = int(self.txt_dias.get())
            simulaciones = int(self.txt_simulaciones.get())
            semilla = int(self.txt_semilla.get())

            # Cómo se lee: construimos el modelo HMM.
            # Para qué sirve: deja listas las probabilidades para simular.
            self.modelo = HMMClima(
                estados=self.estados,
                observaciones=self.observaciones,
                inicial=inicial,
                transicion=transicion,
                emision=emision,
                semilla=semilla
            )

            # Cómo se lee: simulamos la secuencia principal.
            # Para qué sirve: genera los 30 días del ejercicio base.
            self.estados_simulados, self.observaciones_simuladas = self.modelo.simular(dias)

            # Cómo se lee: reiniciamos la animación en el primer día.
            # Para qué sirve: permite visualizar la secuencia desde el inicio.
            self.indice_animacion = 0

            # Cómo se lee: actualizamos resultados y gráficas.
            # Para qué sirve: presenta evidencia completa de la ejecución.
            self.mostrar_resultados(simulaciones)
            self.dibujar_graficas()
            self.actualizar_animacion()

            # Cómo se lee: mostramos confirmación.
            # Para qué sirve: informa que la ejecución fue correcta.
            messagebox.showinfo("Simulación completada", "La simulación se ejecutó correctamente.")

        except Exception as error:
            # Cómo se lee: mostramos el error ocurrido.
            # Para qué sirve: facilita corregir matrices o entradas mal escritas.
            messagebox.showerror("Error", str(error))

    def mostrar_resultados(self, simulaciones):
        # Cómo se lee: convertimos índices de estados en nombres.
        # Para qué sirve: facilita leer los resultados.
        estados_nombres = [self.estados[i] for i in self.estados_simulados]

        # Cómo se lee: convertimos índices de observaciones en nombres.
        # Para qué sirve: facilita leer la humedad observada.
        observaciones_nombres = [self.observaciones[i] for i in self.observaciones_simuladas]

        # Cómo se lee: contamos estados y observaciones.
        # Para qué sirve: calcula estadísticas básicas del modelo.
        conteo_estados = Counter(estados_nombres)
        conteo_observaciones = Counter(observaciones_nombres)

        # Cómo se lee: creamos una tabla con pandas.
        # Para qué sirve: sirve para guardar evidencia en CSV.
        tabla = pd.DataFrame({
            "Dia": list(range(1, len(estados_nombres) + 1)),
            "Estado oculto": estados_nombres,
            "Observacion visible": observaciones_nombres
        })

        # Cómo se lee: guardamos la tabla de simulación.
        # Para qué sirve: deja un archivo verificable de resultados.
        tabla.to_csv("results/simulacion_clima_30_dias.csv", index=False, encoding="utf-8-sig")

        # Cómo se lee: construimos la matriz de confusión.
        # Para qué sirve: cruza estados ocultos con observaciones visibles.
        matriz_confusion = pd.crosstab(
            pd.Series(estados_nombres, name="Estado oculto"),
            pd.Series(observaciones_nombres, name="Observacion visible")
        )

        # Cómo se lee: guardamos la matriz de confusión.
        # Para qué sirve: deja evidencia para el informe y GitHub.
        matriz_confusion.to_csv("results/matriz_confusion.csv", encoding="utf-8-sig")

        # Cómo se lee: calculamos la distribución estacionaria teórica.
        # Para qué sirve: permite comparar el comportamiento de largo plazo.
        estacionaria = self.modelo.distribucion_estacionaria()

        # Cómo se lee: calculamos la probabilidad de la secuencia.
        # Para qué sirve: aplica la multiplicación de probabilidades de una secuencia.
        probabilidad = self.modelo.probabilidad_secuencia(
            self.estados_simulados,
            self.observaciones_simuladas
        )

        # Cómo se lee: hacemos análisis de convergencia.
        # Para qué sirve: ejecuta muchas simulaciones para demostrar estabilidad.
        convergencia = self.analizar_convergencia(simulaciones)

        # Cómo se lee: limpiamos el área de resultados.
        # Para qué sirve: evita mezclar resultados viejos con nuevos.
        self.txt_resultados.delete("1.0", "end")

        # Cómo se lee: construimos el texto del informe de resultados.
        # Para qué sirve: se puede usar en el documento Word.
        texto = ""
        texto += "RESULTADOS DE LA SIMULACIÓN HMM DE CLIMA\n"
        texto += "=" * 70 + "\n\n"

        texto += "Primeras 10 observaciones:\n"
        for i in range(min(10, len(estados_nombres))):
            texto += f"Día {i + 1}: {estados_nombres[i]} -> {observaciones_nombres[i]}\n"

        texto += "\nNúmero de días por estado climático:\n"
        for estado in self.estados:
            cantidad = conteo_estados.get(estado, 0)
            porcentaje = cantidad / len(estados_nombres) * 100
            texto += f"- {estado}: {cantidad} días ({porcentaje:.2f}%)\n"

        texto += "\nPorcentaje de cada tipo de humedad observada:\n"
        for observacion in self.observaciones:
            cantidad = conteo_observaciones.get(observacion, 0)
            porcentaje = cantidad / len(observaciones_nombres) * 100
            texto += f"- {observacion}: {cantidad} veces ({porcentaje:.2f}%)\n"

        texto += "\nMatriz de confusión entre estados y observaciones:\n"
        texto += matriz_confusion.to_string()
        texto += "\n\n"

        texto += "Distribución estacionaria teórica:\n"
        for estado, valor in zip(self.estados, estacionaria):
            texto += f"- {estado}: {valor:.4%}\n"

        texto += "\nProbabilidad conjunta de la secuencia simulada:\n"
        texto += f"- P(secuencia): {probabilidad:.8e}\n"

        texto += "\nAnálisis de convergencia:\n"
        texto += convergencia

        texto += "\nInterpretación académica:\n"
        texto += (
            "El modelo permite representar un proceso donde el clima real no se observa directamente, "
            "pero puede analizarse a partir de señales visibles como la humedad. La matriz de transición "
            "explica la dinámica entre estados climáticos, mientras que la matriz de emisión explica la "
            "probabilidad de observar cada nivel de humedad en función del estado oculto. Por ello, el HMM "
            "es pertinente para este problema, ya que permite simular y analizar un fenómeno con información "
            "parcialmente observable.\n"
        )

        # Cómo se lee: insertamos el texto en pantalla.
        # Para qué sirve: muestra resultados listos para interpretar.
        self.txt_resultados.insert("1.0", texto)

        # Cómo se lee: guardamos el resumen en archivo TXT.
        # Para qué sirve: deja evidencia textual para repositorio y documento.
        with open("results/resumen_resultados.txt", "w", encoding="utf-8") as archivo:
            archivo.write(texto)

    def analizar_convergencia(self, simulaciones):
        # Cómo se lee: calculamos la distribución teórica estacionaria.
        # Para qué sirve: será el punto de comparación contra las simulaciones.
        teorica = self.modelo.distribucion_estacionaria()

        # Cómo se lee: creamos un contador acumulado.
        # Para qué sirve: suma estados de muchas simulaciones independientes.
        acumulado = np.zeros(len(self.estados))

        # Cómo se lee: definimos puntos de control.
        # Para qué sirve: permite ver cómo mejora el error con más simulaciones.
        puntos = [10, 50, 100, 200, 500, 1000, 1500, 2000]
        puntos = [p for p in puntos if p <= simulaciones]

        # Cómo se lee: creamos lista para guardar resultados.
        # Para qué sirve: luego se exporta como tabla CSV.
        registros = []

        # Cómo se lee: ejecutamos muchas simulaciones independientes.
        # Para qué sirve: demuestra convergencia y estabilidad probabilística.
        for i in range(1, simulaciones + 1):
            estados_temp, _ = self.modelo.simular(int(self.txt_dias.get()))
            acumulado += np.bincount(estados_temp, minlength=len(self.estados))

            if i in puntos:
                empirica = acumulado / acumulado.sum()
                error = np.max(np.abs(empirica - teorica)) * 100
                registros.append([i, empirica[0], empirica[1], empirica[2], error])

        # Cómo se lee: convertimos registros en DataFrame.
        # Para qué sirve: permite guardar la convergencia en archivo CSV.
        df = pd.DataFrame(
            registros,
            columns=["Simulaciones", "Soleado", "Nublado", "Lluvioso", "Error"]
        )

        # Cómo se lee: guardamos el análisis de convergencia.
        # Para qué sirve: deja evidencia para el repositorio.
        df.to_csv("results/convergencia.csv", index=False, encoding="utf-8-sig")

        # Cómo se lee: construimos texto de convergencia.
        # Para qué sirve: explica el comportamiento de las múltiples simulaciones.
        texto = ""
        for _, fila in df.iterrows():
            texto += (
                f"- {int(fila['Simulaciones'])} simulaciones: "
                f"Soleado {fila['Soleado']:.2%}, "
                f"Nublado {fila['Nublado']:.2%}, "
                f"Lluvioso {fila['Lluvioso']:.2%}, "
                f"error {fila['Error']:.4f}%\n"
            )

        return texto

    def dibujar_animacion_inicial(self):
        # Cómo se lee: limpiamos el lienzo.
        # Para qué sirve: prepara el espacio visual.
        self.canvas_animacion.delete("all")

        # Cómo se lee: escribimos un mensaje inicial.
        # Para qué sirve: orienta al usuario antes de ejecutar.
        self.canvas_animacion.create_text(
            500,
            100,
            text="Ejecute la simulación para visualizar los estados del clima.",
            fill="white",
            font=("Arial", 16, "bold")
        )

    def actualizar_animacion(self):
        # Cómo se lee: verificamos que haya datos simulados.
        # Para qué sirve: evita errores si aún no se ha ejecutado el modelo.
        if not self.estados_simulados:
            return

        # Cómo se lee: tomamos el índice actual.
        # Para qué sirve: identifica qué día se está mostrando.
        i = self.indice_animacion

        # Cómo se lee: obtenemos el nombre del estado actual.
        # Para qué sirve: muestra el clima oculto simulado.
        estado = self.estados[self.estados_simulados[i]]

        # Cómo se lee: obtenemos el nombre de la observación actual.
        # Para qué sirve: muestra la humedad visible generada.
        observacion = self.observaciones[self.observaciones_simuladas[i]]

        # Cómo se lee: actualizamos las etiquetas superiores.
        # Para qué sirve: informa el día, estado y observación actual.
        self.lbl_estado.config(
            text=f"Día {i + 1}: Estado oculto actual: {estado}",
            fg=self.colores_estados[estado]
        )

        self.lbl_observacion.config(
            text=f"Observación visible emitida: {observacion}"
        )

        # Cómo se lee: limpiamos el lienzo.
        # Para qué sirve: permite redibujar la escena del día actual.
        self.canvas_animacion.delete("all")

        # Cómo se lee: definimos posiciones de los tres estados.
        # Para qué sirve: ubica cada estado en el tablero visual.
        posiciones = {
            "Soleado": (220, 95),
            "Nublado": (500, 95),
            "Lluvioso": (780, 95)
        }

        # Cómo se lee: dibujamos cada estado oculto.
        # Para qué sirve: muestra visualmente los nodos del HMM.
        for nombre, (x, y) in posiciones.items():
            color = self.colores_estados[nombre]
            borde = "white" if nombre == estado else "#475569"
            ancho = 5 if nombre == estado else 2
            self.canvas_animacion.create_oval(
                x - 65,
                y - 65,
                x + 65,
                y + 65,
                fill=color,
                outline=borde,
                width=ancho
            )
            texto_color = "white" if nombre == "Lluvioso" else "black"
            self.canvas_animacion.create_text(
                x,
                y,
                text=nombre,
                fill=texto_color,
                font=("Arial", 13, "bold")
            )

        # Cómo se lee: dibujamos flechas entre nodos.
        # Para qué sirve: recuerda que existen transiciones probabilísticas.
        self.canvas_animacion.create_line(285, 95, 435, 95, fill="#94a3b8", width=2, arrow="last")
        self.canvas_animacion.create_line(565, 95, 715, 95, fill="#94a3b8", width=2, arrow="last")
        self.canvas_animacion.create_line(780, 160, 220, 160, fill="#94a3b8", width=2, arrow="last")

        # Cómo se lee: dibujamos la observación visible.
        # Para qué sirve: muestra la humedad emitida por el estado oculto.
        self.canvas_animacion.create_rectangle(
            360,
            170,
            640,
            205,
            fill=self.colores_observaciones[observacion],
            outline="white"
        )
        self.canvas_animacion.create_text(
            500,
            188,
            text=observacion,
            fill="black",
            font=("Arial", 12, "bold")
        )

    def iniciar_animacion(self):
        # Cómo se lee: validamos que exista una simulación.
        # Para qué sirve: no se puede animar sin resultados.
        if not self.estados_simulados:
            messagebox.showwarning("Sin simulación", "Primero ejecute la simulación.")
            return

        # Cómo se lee: cancelamos animaciones anteriores.
        # Para qué sirve: evita duplicar procesos.
        if self.trabajo_animacion:
            self.root.after_cancel(self.trabajo_animacion)

        # Cómo se lee: reiniciamos el índice.
        # Para qué sirve: la animación comienza desde el día 1.
        self.indice_animacion = 0

        # Cómo se lee: llamamos el avance automático.
        # Para qué sirve: empieza la reproducción de la secuencia.
        self.avanzar_animacion()

    def avanzar_animacion(self):
        # Cómo se lee: actualizamos el cuadro actual.
        # Para qué sirve: muestra el día correspondiente.
        self.actualizar_animacion()

        # Cómo se lee: leemos la velocidad definida.
        # Para qué sirve: controla cada cuánto cambia el estado.
        velocidad = int(self.txt_velocidad.get())

        # Cómo se lee: avanzamos si quedan días por mostrar.
        # Para qué sirve: recorre toda la secuencia simulada.
        if self.indice_animacion < len(self.estados_simulados) - 1:
            self.indice_animacion += 1
            self.trabajo_animacion = self.root.after(velocidad, self.avanzar_animacion)

    def dibujar_graficas(self):
        # Cómo se lee: limpiamos el marco de gráficas.
        # Para qué sirve: evita que se acumulen gráficas anteriores.
        for widget in self.marco_grafica.winfo_children():
            widget.destroy()

        # Cómo se lee: convertimos índices en nombres.
        # Para qué sirve: facilita contar y graficar categorías.
        estados_nombres = [self.estados[i] for i in self.estados_simulados]
        observaciones_nombres = [self.observaciones[i] for i in self.observaciones_simuladas]

        # Cómo se lee: creamos figura de matplotlib.
        # Para qué sirve: contiene las gráficas requeridas por la actividad.
        figura = Figure(figsize=(8.5, 4.2), dpi=100)

        # Cómo se lee: creamos tres subgráficas.
        # Para qué sirve: muestra estados, observaciones y matriz de confusión.
        ax1 = figura.add_subplot(1, 3, 1)
        ax2 = figura.add_subplot(1, 3, 2)
        ax3 = figura.add_subplot(1, 3, 3)

        # Cómo se lee: graficamos conteo de estados.
        # Para qué sirve: muestra cuántos días hubo por cada clima.
        conteo_estados = Counter(estados_nombres)
        ax1.bar(
            self.estados,
            [conteo_estados.get(e, 0) for e in self.estados],
            color=[self.colores_estados[e] for e in self.estados],
            edgecolor="black"
        )
        ax1.set_title("Días por estado")
        ax1.tick_params(axis="x", rotation=25)

        # Cómo se lee: graficamos conteo de observaciones.
        # Para qué sirve: muestra la distribución de humedad observada.
        conteo_observaciones = Counter(observaciones_nombres)
        ax2.bar(
            ["Baja", "Media", "Alta"],
            [conteo_observaciones.get(o, 0) for o in self.observaciones],
            color=[self.colores_observaciones[o] for o in self.observaciones],
            edgecolor="black"
        )
        ax2.set_title("Observaciones de humedad")

        # Cómo se lee: creamos matriz de confusión.
        # Para qué sirve: relaciona estados ocultos con observaciones visibles.
        matriz = pd.crosstab(
            pd.Series(estados_nombres),
            pd.Series(observaciones_nombres)
        )
        matriz = matriz.reindex(index=self.estados, columns=self.observaciones, fill_value=0)

        # Cómo se lee: mostramos la matriz como imagen.
        # Para qué sirve: facilita interpretar la relación estado-observación.
        imagen = ax3.imshow(matriz.values)
        ax3.set_title("Matriz de confusión")
        ax3.set_xticks(range(3))
        ax3.set_xticklabels(["Baja", "Media", "Alta"], rotation=25)
        ax3.set_yticks(range(3))
        ax3.set_yticklabels(self.estados)

        # Cómo se lee: escribimos los valores dentro de la matriz.
        # Para qué sirve: permite leer la frecuencia exacta.
        for i in range(3):
            for j in range(3):
                ax3.text(j, i, str(matriz.values[i, j]), ha="center", va="center", color="black", fontweight="bold")

        figura.colorbar(imagen, ax=ax3, fraction=0.046, pad=0.04)
        figura.tight_layout()

        # Cómo se lee: guardamos la gráfica.
        # Para qué sirve: queda lista para incluir en Word y GitHub.
        figura.savefig("results/graficas_resultados.png", bbox_inches="tight")

        # Cómo se lee: insertamos la gráfica dentro de Tkinter.
        # Para qué sirve: permite verla en la ventana de simulación.
        canvas = FigureCanvasTkAgg(figura, master=self.marco_grafica)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)

    def guardar_evidencias(self):
        # Cómo se lee: verificamos que ya existan resultados.
        # Para qué sirve: evita guardar archivos vacíos.
        if not self.estados_simulados:
            messagebox.showwarning("Sin resultados", "Primero ejecute la simulación.")
            return

        # Cómo se lee: mostramos mensaje de confirmación.
        # Para qué sirve: informa qué archivos quedaron disponibles.
        messagebox.showinfo(
            "Evidencias guardadas",
            "Se guardaron evidencias en la carpeta results:\n"
            "- simulacion_clima_30_dias.csv\n"
            "- matriz_confusion.csv\n"
            "- convergencia.csv\n"
            "- resumen_resultados.txt\n"
            "- graficas_resultados.png"
        )


def main():
    # Cómo se lee: creamos la ventana principal.
    # Para qué sirve: inicia la aplicación de escritorio.
    root = tk.Tk()

    # Cómo se lee: creamos la aplicación HMM.
    # Para qué sirve: construye el tablero completo.
    app = AplicacionHMMClima(root)

    # Cómo se lee: iniciamos el ciclo de eventos.
    # Para qué sirve: mantiene abierta la ventana y permite usar los botones.
    root.mainloop()


# Cómo se lee: verificamos si este archivo se ejecuta directamente.
# Para qué sirve: permite iniciar el programa con python main.py.
if __name__ == "__main__":
    main()
