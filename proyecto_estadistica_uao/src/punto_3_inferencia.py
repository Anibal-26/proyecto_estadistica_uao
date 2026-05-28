

import scipy.stats as stats
import numpy as np

print("--- DESARROLLO PUNTO 3: INFERENCIA ESTADÍSTICA (EMBOTELLADORA) ---")

# Parámetros conocidos del problema
MU_OBJETIVO = 750
SIGMA = 4

# =============================================================================
# INCISO A: Prueba de hipótesis para cada turno (Difiere de 750 ml, alpha = 0.01)
# =============================================================================
print("\na) Prueba de hipótesis para cada turno de manera individual:")

alpha_a = 0.01
n1, n2 = 10, 10
media_diurno = 749.3
media_nocturno = 751.2

# Valor crítico de Z para una prueba de dos colas
z_critico_a = stats.norm.ppf(1 - alpha_a / 2)

# --- TURNO DIURNO ---
z_calc_diurno = (media_diurno - MU_OBJETIVO) / (SIGMA / np.sqrt(n1))
p_val_diurno = 2 * stats.norm.sf(abs(z_calc_diurno))

print(f"\n   -> TURNO DIURNO:")
print(f"      Z calculado: {z_calc_diurno:.4f} (Región de aceptación: [-{z_critico_a:.3f}, {z_critico_a:.3f}])")
print(f"      Valor p:     {p_val_diurno:.4f}")
if abs(z_calc_diurno) > z_critico_a:
    print("      Resultado:   RECHAZAR H0. El volumen promedio difiere significativamente de 750 ml.")
else:
    print("      Resultado:   NO RECHAZAR H0. No hay evidencia suficiente para decir que difiere de 750 ml.")

# --- TURNO NOCTURNO ---
z_calc_nocturno = (media_nocturno - MU_OBJETIVO) / (SIGMA / np.sqrt(n2))
p_val_nocturno = 2 * stats.norm.sf(abs(z_calc_nocturno))

print(f"\n   -> TURNO NOCTURNO:")
print(f"      Z calculado: {z_calc_nocturno:.4f} (Región de aceptación: [-{z_critico_a:.3f}, {z_critico_a:.3f}])")
print(f"      Valor p:     {p_val_nocturno:.4f}")
if abs(z_calc_nocturno) > z_critico_a:
    print("      Resultado:   RECHAZAR H0. El volumen promedio difiere significativamente de 750 ml.")
else:
    print("      Resultado:   NO RECHAZAR H0. No hay evidencia suficiente para decir que difiere de 750 ml.")



    # =============================================================================
# INCISO B: Prueba de hipótesis para comparar dos turnos (alpha = 0.05)
# =============================================================================
print("\nb) Prueba de hipótesis para comparar si ambos turnos difieren entre sí:")

alpha_b = 0.05
n1_b, n2_b = 12, 12
# Las medias muestrales se mantienen igual según el enunciado
media_diurno_b = 749.3
media_nocturno_b = 751.2

# Valor crítico de Z para dos colas con alpha = 0.05
z_critico_b = stats.norm.ppf(1 - alpha_b / 2)

# Calcular el Z calculado para dos muestras independientes con sigma conocida
error_estandar_conjunto = np.sqrt((SIGMA**2 / n1_b) + (SIGMA**2 / n2_b))
z_calc_b = (media_diurno_b - media_nocturno_b) / error_estandar_conjunto

# Valor p (bilateral)
p_val_b = 2 * stats.norm.sf(abs(z_calc_b))

print(f"   Z calculado: {z_calc_b:.4f} (Región de aceptación: [-{z_critico_b:.3f}, {z_critico_b:.3f}])")
print(f"   Valor p:     {p_val_b:.4f}")

if abs(z_calc_b) > z_critico_b:
    print("   Resultado:   RECHAZAR H0. Hay una diferencia significativa entre el turno diurno y nocturno.")
else:
    print("   Resultado:   NO RECHAZAR H0. Los turnos son consistentes entre sí (no hay diferencia estadística).")



    # =============================================================================
# INCISO C: Error Tipo II (beta) y Potencia (1 - beta) para el Turno Diurno
# =============================================================================
print("\nc) Error Tipo II y Potencia de la prueba para el Turno Diurno:")

# Parámetros bajo la hipótesis nula (Punto A)
alpha_c = 0.01
n_c = 10
mu_h0 = 750
error_estandar_c = SIGMA / np.sqrt(n_c)

# Nueva realidad: la media verdadera cambió a 752 ml
mu_verdadera_c = 752

# 1. Encontrar los valores críticos de la media muestral (en ml) bajo H0
z_critico_c = stats.norm.ppf(1 - alpha_c / 2)
limite_inf_ml = mu_h0 - z_critico_c * error_estandar_c
limite_sup_ml = mu_h0 + z_critico_c * error_estandar_c

# 2. Calcular el Error Tipo II (beta): Probabilidad de caer en la región de aceptación bajo la nueva media
z_inf_nueva = (limite_inf_ml - mu_verdadera_c) / error_estandar_c
z_sup_nueva = (limite_sup_ml - mu_verdadera_c) / error_estandar_c

beta = stats.norm.cdf(z_sup_nueva) - stats.norm.cdf(z_inf_nueva)
potencia = 1 - beta

print(f"   - Límites de aceptación del punto (a): [{limite_inf_ml:.2f} ml, {limite_sup_ml:.2f} ml]")
print(f"   - Probabilidad de Error Tipo II (beta): {beta:.4f} ({beta * 100:.2f}%)")
print(f"   - Potencia de la prueba (1 - beta):     {potencia:.4f} ({potencia * 100:.2f}%)")



# =============================================================================
# INCISO D: Potencia de la prueba para la comparación de turnos
# =============================================================================
print("\nd) Potencia de la prueba de comparación de turnos:")

alpha_d = 0.05
n1_d, n2_d = 12, 12
diferencia_verdadera = 1.5  # mu1 - mu2 real

# 1. Error estándar global para la diferencia de medias (usando n=12)
error_estandar_d = np.sqrt((SIGMA**2 / n1_d) + (SIGMA**2 / n2_d))

# 2. Valor crítico Z para alpha = 0.05 (Dos colas)
z_critico_d = stats.norm.ppf(1 - alpha_d / 2)

# 3. Cálculo de la potencia de la prueba bilateral
# Restamos el efecto de la diferencia verdadera estandarizada
z_limite_inf = -z_critico_d - (diferencia_verdadera / error_estandar_d)
z_limite_sup = z_critico_d - (diferencia_verdadera / error_estandar_d)

# La potencia es el área en las regiones de rechazo bajo la nueva realidad
potencia_d = stats.norm.cdf(z_limite_inf) + stats.norm.sf(z_limite_sup)
beta_d = 1 - potencia_d

print(f"   - Para una diferencia real de {diferencia_verdadera} ml entre turnos:")
print(f"   - Probabilidad de Error Tipo II (beta): {beta_d:.4f} ({beta_d * 100:.2f}%)")
print(f"   - Potencia de la prueba (1 - beta):     {potencia_d:.4f} ({potencia_d * 100:.2f}%)")



# =============================================================================
# INCISO E: Tamaño de muestra óptimo para alcanzar el 80% de potencia
# =============================================================================
print("\ne) Cálculo del tamaño de muestra óptimo:")

potencia_deseada = 0.80
beta_deseado = 1 - potencia_deseada
diferencia_mu = abs(mu_verdadera_c - mu_h0) # |752 - 750| = 2 ml

# 1. Encontrar el valor Z_beta correspondiente al error tipo II deseado (0.20)
# Usamos el valor absoluto para la fórmula estándar
z_beta = abs(stats.norm.ppf(beta_deseado))

# 2. Aplicar la fórmula del tamaño de muestra óptimo
n_optimo = ((z_critico_c + z_beta) * SIGMA / diferencia_mu) ** 2

# En estadística, el tamaño de muestra siempre se redondea hacia el entero superior
n_optimo_redondeado = int(np.ceil(n_optimo))

print(f"   - Para detectar una desviación de {diferencia_mu} ml con:")
print(f"     Nivel de significancia (alpha): 1%")
print(f"     Potencia mínima requerida:       {potencia_deseada*100}%")
print(f"   - Valor Z_alpha/2:  {z_critico_c:.3f}")
print(f"   - Valor Z_beta:     {z_beta:.3f}")
print(f"   - Tamaño de muestra calculado (n): {n_optimo:.2f}")
print(f"   - Tamaño de muestra RECOMENDADO:   {n_optimo_redondeado} botellas por turno.")
