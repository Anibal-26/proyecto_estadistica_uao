

import pandas as pd
import scipy.stats as stats
import os

print("--- DESARROLLO PUNTO 2: DETECCIÓN DE ANOMALÍAS (FRAUDES) ---")

# 1. Definir las rutas relativas a los archivos de datos
# Usamos os.path para evitar problemas con las barras inclinadas en las rutas de Windows
ruta_train = os.path.join("data", "det_fraudes_train.csv")
ruta_test = os.path.join("data", "det_fraudes_test.csv")

# 2. Cargar los conjuntos de datos
try:
    df_train = pd.read_csv(ruta_train)
    df_test = pd.read_csv(ruta_test)
except FileNotFoundError:
    print("\n[ERROR] No se encontraron los archivos .csv en la carpeta 'data/'.")
    print("Por favor, asegúrate de haber copiado det_fraudes_train.csv y det_fraudes_test.csv allí.")
    exit()

# =============================================================================
# INCISO A: Mostrar cómo están distribuidos los sets de datos
# =============================================================================
print("\na) Distribución y estadísticas descriptivas de los conjuntos de datos:")

# Asumiendo que la columna con los montos en USD se llama 'monto' o similar. 
# Si tu archivo tiene otro nombre de columna (ej. 'Amount' o 'valor'), cámbialo aquí:
columna_monto = df_train.columns[0] # Toma automáticamente la primera columna si no sabemos el nombre

print(f"\n--- Conjunto de ENTRENAMIENTO (Train) ---")
print(f"Total de transacciones: {len(df_train)}")
print(df_train[columna_monto].describe())

print(f"\n--- Conjunto de PRUEBA (Test) ---")
print(f"Total de transacciones: {len(df_test)}")
print(df_test[columna_monto].describe())



# =============================================================================
# INCISO B: Definir criterio de clasificación basado en la Distribución Normal
# =============================================================================
print("\nb) Definiendo el criterio de clasificación (Umbral Estadístico):")

# Calculamos la media y desviación estándar estrictamente del set de ENTRENAMIENTO
media_train = df_train[columna_monto].mean()
std_train = df_train[columna_monto].std()

# Definimos el umbral usando k = 2 desviaciones estándar (criterio del 95.4% central)
k = 2
limite_inferior = media_train - k * std_train
limite_superior = media_train + k * std_train

print(f"   Utilizando la regla empírica con {k} desviaciones estándar:")
print(f"   - Límite Inferior (Mínimo normal): ${limite_inferior:.2f} USD")
print(f"   - Límite Superior (Máximo normal): ${limite_superior:.2f} USD")
print(f"   Criterio: Si el monto está fuera de este rango [${limite_inferior:.2f}, ${limite_superior:.2f}], se clasificará como 'fraudulenta'.")



# =============================================================================
# INCISO C: Evaluar el clasificador en el set de Entrenamiento (Train)
# =============================================================================
print("\nc) Evaluando el clasificador en el conjunto de Entrenamiento:")

# 1. Definimos la función de Exactitud solicitada por el enunciado
def calcular_exactitud(aciertos, total_datos):
    return 100 * (aciertos / total_datos)

# 2. Aplicamos el criterio estadístico a cada fila del set de entrenamiento
# Si está fuera de los límites k=2, predecimos 1 (fraude), si no, 0 (normal)
predicciones_train = []
for monto in df_train[columna_monto]:
    if monto < limite_inferior or monto > limite_superior:
        predicciones_train.append(1) # Predice Fraude
    else:
        predicciones_train.append(0) # Predice Normal

# 3. Contamos cuántos aciertos tuvimos comparando con la columna 'categoría'
columna_categoria = 'categoría'
aciertos_train = 0
total_train = len(df_train)

for i in range(total_train):
    real = df_train[columna_categoria].iloc[i]
    predicho = predicciones_train[i]
    if real == predicho:
        aciertos_train += 1

# 4. Calculamos el indicador final usando nuestra función
exactitud_train = calcular_exactitud(aciertos_train, total_train)

print(f"   - Total de datos evaluados: {total_train}")
print(f"   - Número de aciertos:       {aciertos_train}")
print(f"   - Exactitud del modelo:     {exactitud_train:.2f}%")



# =============================================================================
# INCISO D: Clasificar los datos del set de Prueba (Test)
# =============================================================================
print("\nd) Clasificando las transacciones del conjunto de Prueba (Test):")

# Listas para almacenar los montos según su clasificación
montos_normales_test = []
montos_fraudes_test = []

# Recorremos el set de prueba aplicando el umbral de entrenamiento
for monto in df_test[columna_monto]:
    if monto < limite_inferior or monto > limite_superior:
        montos_fraudes_test.append(monto)
    else:
        montos_normales_test.append(monto)

total_test = len(df_test)
total_fraudes = len(montos_fraudes_test)
total_normales = len(montos_normales_test)

print(f"   - Total de transacciones en Test:      {total_test}")
print(f"   - Transacciones clasificadas NORMALES: {total_normales} ({100 * total_normales / total_test:.2f}%)")
print(f"   - Transacciones detectadas FRAUDULENTAS: {total_fraudes} ({100 * total_fraudes / total_test:.2f}%)")

# Pequeño resumen de los montos sospechosos hallados en Test
if total_fraudes > 0:
    print(f"\n   [INFO] Las transacciones fraudulentas detectadas en Test van desde ${min(montos_fraudes_test):.2f} hasta ${max(montos_fraudes_test):.2f} USD.")