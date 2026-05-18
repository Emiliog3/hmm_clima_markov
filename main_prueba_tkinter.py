import tkinter as tk

def main():
    root = tk.Tk()
    root.title("Prueba HMM Clima - Ventana funcionando")
    root.geometry("650x300")
    root.configure(bg="#0f172a")

    titulo = tk.Label(
        root,
        text="Simulación HMM de Clima",
        font=("Arial", 22, "bold"),
        fg="white",
        bg="#0f172a"
    )
    titulo.pack(pady=30)

    mensaje = tk.Label(
        root,
        text="La ventana de Tkinter abrió correctamente.\nAhora sí podemos cargar el tablero completo.",
        font=("Arial", 14),
        fg="#cbd5e1",
        bg="#0f172a"
    )
    mensaje.pack(pady=10)

    boton = tk.Button(
        root,
        text="Cerrar prueba",
        command=root.destroy,
        font=("Arial", 12),
        bg="#22c55e",
        fg="white"
    )
    boton.pack(pady=20)

    root.mainloop()

if __name__ == "__main__":
    main()
