# ====================================================================
# Proyecto Ecosystem: Modelos de Clasificación y Regresión unificados
# Algoritmo utilizado: Árboles de Decisión
# ====================================================================

# 1. Importar librerías necesarias
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.metrics import accuracy_score, mean_squared_error

# 2. Crear dataset simulado del panel solar
# Variables de entrada (X): 
# - luz_este: Nivel de luz en el sensor este (0-1000)
# - luz_oeste: Nivel de luz en el sensor oeste (0-1000)
# Etiquetas (y):
# - mover_servo (Clasificación): 1 si el panel debe girar, 0 si no.
# - energia_generada (Regresión): Watts producidos bajo esas condiciones.

data = {
    "luz_este": [800, 200, 500, 100, 900, 450, 150, 850],
    "luz_oeste": [200, 800, 480, 150, 300, 460, 900, 200],
    "mover_servo": [1, 1, 0, 0, 1, 0, 1, 1],          # Etiqueta Discreta
    "energia_generada": [15.2, 14.8, 8.5, 2.1, 16.0, 8.1, 15.5, 15.8] # Etiqueta Continua
}
df = pd.DataFrame(data)

print("--- Datos iniciales del sistema solar ---")
print(df, "\n")

# ====================================================================
# MODELO 1: CLASIFICACIÓN (¿Debe moverse el servomotor?)
# ====================================================================
print("--- 1. Entrenando Modelo de Clasificación ---")

# Definir X y y para clasificación
X_clas = df[["luz_este", "luz_oeste"]]
y_clas = df["mover_servo"]

# Dividir en entrenamiento y prueba (70% - 30%)
X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(X_clas, y_clas, test_size=0.3, random_state=42)

# Crear y entrenar el modelo (max_depth para evitar sobreajuste)
modelo_clasificacion = DecisionTreeClassifier(max_depth=3, random_state=42)
modelo_clasificacion.fit(X_train_c, y_train_c)

# Predicción y Evaluación
y_pred_c = modelo_clasificacion.predict(X_test_c)
print("Predicciones de movimiento (Test):", y_pred_c)
print("Precisión del modelo de clasificación:", accuracy_score(y_test_c, y_pred_c), "\n")


# ====================================================================
# MODELO 2: REGRESIÓN (¿Cuánta energía se va a generar?)
# ====================================================================
print("--- 2. Entrenando Modelo de Regresión ---")

# Definir y para regresión (X sigue siendo la misma)
y_reg = df["energia_generada"]

# Dividir en entrenamiento y prueba
X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(X_clas, y_reg, test_size=0.3, random_state=42)

# Crear y entrenar el modelo (Nota: Usamos Regressor en lugar de Classifier)
modelo_regresion = DecisionTreeRegressor(max_depth=3, random_state=42)
modelo_regresion.fit(X_train_r, y_train_r)

# Predicción y Evaluación
y_pred_r = modelo_regresion.predict(X_test_r)
print("Predicciones de energía (Watts):", y_pred_r)
# En regresión no se usa accuracy_score, se usa el margen de error (MSE)
print("Error Cuadrático Medio (MSE):", mean_squared_error(y_test_r, y_pred_r), "\n")


# ====================================================================
# PRUEBA CON UN DATO NUEVO (LECTURA EN TIEMPO REAL)
# ====================================================================
print("--- Prueba del sistema con datos nuevos ---")
# Caso: Mucha luz al este, poca al oeste
nuevo_dato_sensores = [[750, 180]]

decision_servo = modelo_clasificacion.predict(nuevo_dato_sensores)
estimacion_energia = modelo_regresion.predict(nuevo_dato_sensores)

print(f"Lectura de sensores: Este=750, Oeste=180")
print("¿Activar Servomotor?:", "Sí" if decision_servo[0] == 1 else "No")
print(f"Energía estimada a producir: {estimacion_energia[0]:.2f} Watts")
