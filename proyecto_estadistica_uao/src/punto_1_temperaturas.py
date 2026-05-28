
#Punto 1: Monitoreo de Temperaturas
 # A)

import scipy.stats as stats

# 1. Definición de los parámetros de la distribución normal (Media y Desviación)
MEDIA = 35        # mu = 35°C
DESV_ESTANDAR = 2.5 # sigma = 2.5°C

print("--- DESARROLLO PUNTO 1: MONITOREO DE TEMPERATURAS ---")

# =============================================================================
# INCISO A: Probabilidad de que la temperatura sea mayor a 40°C -> P(X > 40)
# =============================================================================
limite_enfriamiento = 40

# Usamos 'sf' (Survival Function), que calcula el área de la cola derecha: 1 - CDF
prob_a = stats.norm.sf(limite_enfriamiento, loc=MEDIA, scale=DESV_ESTANDAR)

print(f"a) Probabilidad de activación del enfriamiento (X > 40°C):")
print(f"   Valor decimal: {prob_a:.4f}")
print(f"   Porcentaje:    {prob_a * 100:.2f}%\n")



# =============================================================================
# INCISO B: Probabilidad entre 30°C y 38°C -> P(30 <= X <= 38)
# =============================================================================
limite_inf = 30
limite_sup = 38

# 'cdf' (Cumulative Distribution Function) calcula el área desde la izquierda hasta el punto dado
area_hasta_38 = stats.norm.cdf(limite_sup, loc=MEDIA, scale=DESV_ESTANDAR)
area_hasta_30 = stats.norm.cdf(limite_inf, loc=MEDIA, scale=DESV_ESTANDAR)

# La probabilidad en el rango es la resta del área mayor menos el área menor
prob_b = area_hasta_38 - area_hasta_30

print(f"b) Porcentaje de tiempo en rango óptimo (30°C <= X <= 38°C):")
print(f"   Valor decimal: {prob_b:.4f}")
print(f"   Porcentaje:    {prob_b * 100:.2f}%\n")



# =============================================================================
# INCISO C: Umbral de alerta temprana (Percentil 90) -> P(X <= x) = 0.90
# =============================================================================
percentil_objetivo = 0.90

# 'ppf' recibe el área acumulada (izquierda) y devuelve el valor de la variable X
temperatura_umbral = stats.norm.ppf(percentil_objetivo, loc=MEDIA, scale=DESV_ESTANDAR)

print(f"c) Umbral de alerta temprana (Percentil 90 / 10% superior):")
print(f"   Temperatura exacta: {temperatura_umbral:.2f}°C\n")



# =============================================================================
# INCISO D: Más de 25 servidores de 1000 con T > 41°C
# =============================================================================
n_servidores = 1000
limite_alerta = 41
servidores_atípicos_requeridos = 25

# Paso 1: Probabilidad de que UN servidor supere los 41°C (Distribución Normal)
p_individual = stats.norm.sf(limite_alerta, loc=MEDIA, scale=DESV_ESTANDAR)

# Paso 2: Calcular P(Y > 25) usando la Distribución Binomial exacta con n=1000 y p_individual
# Usamos 'sf' de la binomial, que calcula P(Y > 25)
prob_d = stats.binom.sf(servidores_atípicos_requeridos, n=n_servidores, p=p_individual)

print(f"d) Probabilidad de que más de 25 servidores superen los 41°C:")
print(f"   Probabilidad individual (p): {p_individual:.6f}")
print(f"   Probabilidad grupal exacta:  {prob_d:.4f} ({prob_d * 100:.2f}%)\n")



# =============================================================================
# INCISO E: Cálculo de Cuartiles (Q1, Q2, Q3)
# =============================================================================
# 'ppf' calcula el valor de la variable para el 25%, 50% y 75% de los datos
q1 = stats.norm.ppf(0.25, loc=MEDIA, scale=DESV_ESTANDAR)
q2 = stats.norm.ppf(0.50, loc=MEDIA, scale=DESV_ESTANDAR)
q3 = stats.norm.ppf(0.75, loc=MEDIA, scale=DESV_ESTANDAR)

print(f"e) Puntos de corte para la estrategia de enfriamiento (Cuartiles):")
print(f"   Cuartil 1 (Q1 - Percentil 25): {q1:.2f}°C")
print(f"   Cuartil 2 (Q2 - Mediana/50%):  {q2:.2f}°C")
print(f"   Cuartil 3 (Q3 - Percentil 75): {q3:.2f}°C\n")

print(f"   --- Propuesta de Estrategia de Enfriamiento (Análisis Teórico) ---")
print(f"   1. Nivel BAJA:     Temperaturas menores a {q1:.2f}°C (Abajo de Q1). El servidor está frío.")
print(f"   2. Nivel MODERADA: Entre {q1:.2f}°C y {q2:.2f}°C (Entre Q1 y Q2). Operación estándar inicial.")
print(f"   3. Nivel ALTA:     Entre {q2:.2f}°C y {q3:.2f}°C (Entre Q2 y Q3). Operación estándar superior.")
print(f"   4. Nivel CRÍTICA:  Temperaturas superiores a {q3:.2f}°C (Arriba de Q3). Requiere enfriamiento máximo.")

