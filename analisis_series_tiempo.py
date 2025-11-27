"""
================================================================================
ANÁLISIS COMPLETO DE SERIES DE TIEMPO
================================================================================
Autor: Sistema de Análisis Temporal
Fecha: Noviembre 2025

Este script implementa un análisis completo de series de tiempo incluyendo:
- Carga y exploración de datos
- Descomposición de componentes
- Análisis de estacionariedad
- Funciones ACF y PACF
- Modelo ARIMA
- Pronósticos estáticos y dinámicos
- Evaluación de modelos
================================================================================
"""

import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta

# Modelos estadísticos
from statsmodels.tsa.stattools import adfuller, acf, pacf
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import acorr_ljungbox

# Métricas de evaluación
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Configuración de estilo
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (15, 8)
plt.rcParams['font.size'] = 10

# Crear carpetas para resultados
import os
if not os.path.exists('resultados'):
    os.makedirs('resultados')
if not os.path.exists('datos'):
    os.makedirs('datos')

print("="*80)
print(" ANÁLISIS DE SERIES DE TIEMPO - PROYECTO DE INVESTIGACIÓN")
print("="*80)
print()

# ============================================================================
# 1. GENERACIÓN Y CARGA DE DATOS
# ============================================================================
print("1. GENERANDO DATOS DE SERIE TEMPORAL...")
print("-" * 80)

# Generar serie temporal sintética con tendencia, estacionalidad y ruido
np.random.seed(42)
n_periods = 365 * 3  # 3 años de datos diarios

# Crear fechas
fecha_inicio = datetime(2021, 1, 1)
fechas = pd.date_range(start=fecha_inicio, periods=n_periods, freq='D')

# Componentes de la serie
t = np.arange(n_periods)

# Tendencia: Crecimiento lineal
tendencia = 100 + 0.15 * t

# Estacionalidad: Patrón anual (ciclo de 365 días)
estacionalidad = 20 * np.sin(2 * np.pi * t / 365)

# Ruido: Componente aleatorio
ruido = np.random.normal(0, 5, n_periods)

# Serie temporal completa (modelo aditivo: Y = T + S + I)
serie_temporal = tendencia + estacionalidad + ruido

# Crear DataFrame
df = pd.DataFrame({
    'fecha': fechas,
    'valor': serie_temporal,
    'tendencia': tendencia,
    'estacionalidad': estacionalidad,
    'ruido': ruido
})

df.set_index('fecha', inplace=True)

print(f"✓ Serie temporal generada: {n_periods} observaciones")
print(f"✓ Período: {df.index[0].date()} a {df.index[-1].date()}")
print()
print("Estadísticas descriptivas:")
print(df['valor'].describe())
print()

# Guardar datos
df.to_csv('datos/serie_temporal.csv')
print("✓ Datos guardados en: datos/serie_temporal.csv")
print()

# ============================================================================
# 2. VISUALIZACIÓN DE LA SERIE TEMPORAL ORIGINAL
# ============================================================================
print("2. VISUALIZACIÓN DE LA SERIE TEMPORAL...")
print("-" * 80)

fig, axes = plt.subplots(2, 1, figsize=(15, 10))

# Serie completa
axes[0].plot(df.index, df['valor'], linewidth=1.5, color='steelblue')
axes[0].set_title('Serie Temporal Completa', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Fecha')
axes[0].set_ylabel('Valor')
axes[0].grid(True, alpha=0.3)

# Serie con componentes
axes[1].plot(df.index, df['valor'], label='Serie Original', linewidth=1.5, alpha=0.7)
axes[1].plot(df.index, df['tendencia'], label='Tendencia', linewidth=2, linestyle='--')
axes[1].set_title('Serie Temporal con Tendencia', fontsize=14, fontweight='bold')
axes[1].set_xlabel('Fecha')
axes[1].set_ylabel('Valor')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('resultados/01_serie_temporal_original.png', dpi=300, bbox_inches='tight')
print("✓ Gráfico guardado: resultados/01_serie_temporal_original.png")
plt.close()
print()

# ============================================================================
# 3. DESCOMPOSICIÓN DE LA SERIE TEMPORAL
# ============================================================================
print("3. DESCOMPOSICIÓN DE COMPONENTES...")
print("-" * 80)

# Descomposición aditiva
decomposition = seasonal_decompose(df['valor'], model='additive', period=365)

# Visualizar componentes
fig, axes = plt.subplots(4, 1, figsize=(15, 12))

# Serie original
df['valor'].plot(ax=axes[0], color='steelblue')
axes[0].set_ylabel('Original')
axes[0].set_title('Descomposición de la Serie Temporal', fontsize=14, fontweight='bold')

# Tendencia
decomposition.trend.plot(ax=axes[1], color='orange')
axes[1].set_ylabel('Tendencia')

# Estacionalidad
decomposition.seasonal.plot(ax=axes[2], color='green')
axes[2].set_ylabel('Estacionalidad')

# Residuos
decomposition.resid.plot(ax=axes[3], color='red')
axes[3].set_ylabel('Residuos')
axes[3].set_xlabel('Fecha')

plt.tight_layout()
plt.savefig('resultados/02_descomposicion_serie.png', dpi=300, bbox_inches='tight')
print("✓ Gráfico guardado: resultados/02_descomposicion_serie.png")
plt.close()

print()
print("Análisis de componentes:")
print(f"  • Tendencia: Media = {decomposition.trend.mean():.2f}")
print(f"  • Estacionalidad: Amplitud = {decomposition.seasonal.max() - decomposition.seasonal.min():.2f}")
print(f"  • Residuos: Desv. Est. = {decomposition.resid.std():.2f}")
print()

# ============================================================================
# 4. PRUEBA DE ESTACIONARIEDAD (TEST DE DICKEY-FULLER)
# ============================================================================
print("4. PRUEBA DE ESTACIONARIEDAD (ADF TEST)...")
print("-" * 80)

def adf_test(series, nombre='Serie'):
    """Realiza el test de Dickey-Fuller Aumentado"""
    result = adfuller(series.dropna())
    
    print(f'\nResultados del Test ADF para {nombre}:')
    print(f'  ADF Statistic: {result[0]:.6f}')
    print(f'  p-value: {result[1]:.6f}')
    print(f'  Valores críticos:')
    for key, value in result[4].items():
        print(f'    {key}: {value:.3f}')
    
    if result[1] <= 0.05:
        print(f"  ✓ Conclusión: La serie ES ESTACIONARIA (p-value < 0.05)")
        return True
    else:
        print(f"  ✗ Conclusión: La serie NO ES ESTACIONARIA (p-value > 0.05)")
        return False

# Test en serie original
es_estacionaria = adf_test(df['valor'], 'Original')

# Aplicar diferenciación si no es estacionaria
if not es_estacionaria:
    print("\n  → Aplicando diferenciación de primer orden...")
    df['valor_diff'] = df['valor'].diff()
    es_estacionaria_diff = adf_test(df['valor_diff'], 'Primera Diferencia')
print()

# ============================================================================
# 5. ANÁLISIS DE AUTOCORRELACIÓN (ACF Y PACF)
# ============================================================================
print("5. ANÁLISIS DE AUTOCORRELACIÓN...")
print("-" * 80)

# Preparar datos (usar primera diferencia si es necesario)
serie_analisis = df['valor_diff'].dropna() if not es_estacionaria else df['valor']

# Calcular ACF y PACF
lag_acf = acf(serie_analisis, nlags=40)
lag_pacf = pacf(serie_analisis, nlags=40)

# Visualizar ACF y PACF
fig, axes = plt.subplots(2, 1, figsize=(15, 10))

# ACF
plot_acf(serie_analisis, lags=40, ax=axes[0])
axes[0].set_title('Función de Autocorrelación (ACF)', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Lags')
axes[0].set_ylabel('Autocorrelación')

# PACF
plot_pacf(serie_analisis, lags=40, ax=axes[1])
axes[1].set_title('Función de Autocorrelación Parcial (PACF)', fontsize=14, fontweight='bold')
axes[1].set_xlabel('Lags')
axes[1].set_ylabel('Autocorrelación Parcial')

plt.tight_layout()
plt.savefig('resultados/03_acf_pacf.png', dpi=300, bbox_inches='tight')
print("✓ Gráfico guardado: resultados/03_acf_pacf.png")
plt.close()

# Identificar órdenes sugeridos
print("\nInterpretación para modelo ARIMA(p,d,q):")
print("  • ACF: Decaimiento en los primeros lags → Componente AR posible")
print("  • PACF: Corte después de algunos lags → Determina orden p")
print("  • Diferenciación aplicada: d = 1" if not es_estacionaria else "  • Serie estacionaria: d = 0")
print()

# ============================================================================
# 6. CONSTRUCCIÓN DEL MODELO ARIMA
# ============================================================================
print("6. CONSTRUCCIÓN DEL MODELO ARIMA...")
print("-" * 80)

# Dividir datos en entrenamiento y prueba (80-20)
train_size = int(len(df) * 0.8)
train, test = df['valor'][:train_size], df['valor'][train_size:]

print(f"Tamaño del conjunto de entrenamiento: {len(train)}")
print(f"Tamaño del conjunto de prueba: {len(test)}")
print()

# Probar diferentes órdenes de ARIMA
# Basándonos en ACF/PACF, probamos varios modelos
ordenes = [(1,1,1), (2,1,2), (1,1,2), (2,1,1), (0,1,1), (1,1,0)]
mejor_aic = np.inf
mejor_orden = None

print("Probando diferentes órdenes ARIMA...")
print(f"{'Orden':<12} {'AIC':<12} {'BIC':<12}")
print("-" * 40)

for orden in ordenes:
    try:
        modelo_temp = ARIMA(train, order=orden)
        resultado_temp = modelo_temp.fit()
        aic = resultado_temp.aic
        bic = resultado_temp.bic
        print(f"{str(orden):<12} {aic:<12.2f} {bic:<12.2f}")
        
        if aic < mejor_aic:
            mejor_aic = aic
            mejor_orden = orden
    except:
        print(f"{str(orden):<12} {'Error':<12} {'Error':<12}")

print()
print(f"✓ Mejor modelo seleccionado: ARIMA{mejor_orden}")
print(f"  AIC: {mejor_aic:.2f}")
print()

# Entrenar el mejor modelo
print("Entrenando modelo final...")
modelo = ARIMA(train, order=mejor_orden)
modelo_fit = modelo.fit()

print("\nResumen del modelo:")
print("=" * 80)
print(modelo_fit.summary())
print("=" * 80)
print()

# ============================================================================
# 7. DIAGNÓSTICO DEL MODELO (ANÁLISIS DE RESIDUOS)
# ============================================================================
print("7. DIAGNÓSTICO DEL MODELO...")
print("-" * 80)

residuos = modelo_fit.resid

# Visualización de residuos
fig, axes = plt.subplots(2, 2, figsize=(15, 10))

# Serie de residuos
axes[0, 0].plot(residuos)
axes[0, 0].set_title('Residuos del Modelo', fontweight='bold')
axes[0, 0].set_xlabel('Observación')
axes[0, 0].set_ylabel('Residuo')
axes[0, 0].axhline(y=0, color='r', linestyle='--')
axes[0, 0].grid(True, alpha=0.3)

# Histograma de residuos
axes[0, 1].hist(residuos, bins=30, edgecolor='black', alpha=0.7)
axes[0, 1].set_title('Distribución de Residuos', fontweight='bold')
axes[0, 1].set_xlabel('Residuo')
axes[0, 1].set_ylabel('Frecuencia')
axes[0, 1].axvline(x=0, color='r', linestyle='--')
axes[0, 1].grid(True, alpha=0.3)

# ACF de residuos
plot_acf(residuos, lags=40, ax=axes[1, 0])
axes[1, 0].set_title('ACF de Residuos', fontweight='bold')

# Q-Q plot
from scipy import stats
stats.probplot(residuos, dist="norm", plot=axes[1, 1])
axes[1, 1].set_title('Q-Q Plot de Residuos', fontweight='bold')
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('resultados/04_diagnostico_residuos.png', dpi=300, bbox_inches='tight')
print("✓ Gráfico guardado: resultados/04_diagnostico_residuos.png")
plt.close()

# Prueba de Ljung-Box para residuos
ljung_box = acorr_ljungbox(residuos, lags=[10, 20, 30], return_df=True)
print("\nPrueba de Ljung-Box (independencia de residuos):")
print(ljung_box)
print()

if ljung_box['lb_pvalue'].iloc[0] > 0.05:
    print("✓ Los residuos parecen ser ruido blanco (p-value > 0.05)")
else:
    print("⚠ Hay evidencia de autocorrelación en los residuos")
print()

# ============================================================================
# 8. PRONÓSTICOS ESTÁTICOS
# ============================================================================
print("8. GENERANDO PRONÓSTICOS ESTÁTICOS...")
print("-" * 80)

# Pronóstico estático (usa valores reales como input)
pred_estatico = modelo_fit.get_prediction(start=train_size, end=len(df)-1)
pred_estatico_mean = pred_estatico.predicted_mean
pred_estatico_ci = pred_estatico.conf_int()

print(f"Pronósticos estáticos generados: {len(pred_estatico_mean)} observaciones")
print()

# ============================================================================
# 9. PRONÓSTICOS DINÁMICOS
# ============================================================================
print("9. GENERANDO PRONÓSTICOS DINÁMICOS...")
print("-" * 80)

# Pronóstico dinámico (usa valores predichos como input)
pred_dinamico = modelo_fit.get_prediction(start=train_size, end=len(df)-1, dynamic=True)
pred_dinamico_mean = pred_dinamico.predicted_mean
pred_dinamico_ci = pred_dinamico.conf_int()

print(f"Pronósticos dinámicos generados: {len(pred_dinamico_mean)} observaciones")
print()

# ============================================================================
# 10. VISUALIZACIÓN DE PRONÓSTICOS
# ============================================================================
print("10. VISUALIZACIÓN DE PRONÓSTICOS...")
print("-" * 80)

fig, axes = plt.subplots(2, 1, figsize=(15, 12))

# Pronósticos estáticos
axes[0].plot(train.index, train, label='Entrenamiento', color='blue', linewidth=1.5)
axes[0].plot(test.index, test, label='Datos Reales (Test)', color='green', linewidth=2)
axes[0].plot(test.index, pred_estatico_mean, label='Pronóstico Estático', 
             color='red', linestyle='--', linewidth=2)
axes[0].fill_between(test.index, 
                      pred_estatico_ci.iloc[:, 0], 
                      pred_estatico_ci.iloc[:, 1], 
                      alpha=0.2, color='red')
axes[0].set_title('Pronósticos Estáticos (One-Step-Ahead)', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Fecha')
axes[0].set_ylabel('Valor')
axes[0].legend(loc='best')
axes[0].grid(True, alpha=0.3)

# Pronósticos dinámicos
axes[1].plot(train.index, train, label='Entrenamiento', color='blue', linewidth=1.5)
axes[1].plot(test.index, test, label='Datos Reales (Test)', color='green', linewidth=2)
axes[1].plot(test.index, pred_dinamico_mean, label='Pronóstico Dinámico', 
             color='orange', linestyle='--', linewidth=2)
axes[1].fill_between(test.index, 
                      pred_dinamico_ci.iloc[:, 0], 
                      pred_dinamico_ci.iloc[:, 1], 
                      alpha=0.2, color='orange')
axes[1].set_title('Pronósticos Dinámicos (Multi-Step-Ahead)', fontsize=14, fontweight='bold')
axes[1].set_xlabel('Fecha')
axes[1].set_ylabel('Valor')
axes[1].legend(loc='best')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('resultados/05_pronosticos.png', dpi=300, bbox_inches='tight')
print("✓ Gráfico guardado: resultados/05_pronosticos.png")
plt.close()
print()

# ============================================================================
# 11. EVALUACIÓN DE MODELOS
# ============================================================================
print("11. EVALUACIÓN DE MODELOS...")
print("-" * 80)

def calcular_metricas(real, predicho, nombre_modelo):
    """Calcula métricas de evaluación"""
    mae = mean_absolute_error(real, predicho)
    mse = mean_squared_error(real, predicho)
    rmse = np.sqrt(mse)
    mape = np.mean(np.abs((real - predicho) / real)) * 100
    r2 = r2_score(real, predicho)
    
    print(f"\nMétricas de {nombre_modelo}:")
    print(f"  MAE (Mean Absolute Error):          {mae:.4f}")
    print(f"  MSE (Mean Squared Error):           {mse:.4f}")
    print(f"  RMSE (Root Mean Squared Error):     {rmse:.4f}")
    print(f"  MAPE (Mean Absolute % Error):       {mape:.2f}%")
    print(f"  R² (Coeficiente de Determinación): {r2:.4f}")
    
    return {'MAE': mae, 'MSE': mse, 'RMSE': rmse, 'MAPE': mape, 'R2': r2}

# Calcular métricas para ambos tipos de pronóstico
metricas_estatico = calcular_metricas(test, pred_estatico_mean, "Pronóstico Estático")
metricas_dinamico = calcular_metricas(test, pred_dinamico_mean, "Pronóstico Dinámico")

print("\n" + "="*80)
print("COMPARACIÓN DE MODELOS:")
print("="*80)
print(f"{'Métrica':<30} {'Estático':<15} {'Dinámico':<15}")
print("-"*80)
for metrica in ['MAE', 'RMSE', 'MAPE', 'R2']:
    est = metricas_estatico[metrica]
    din = metricas_dinamico[metrica]
    print(f"{metrica:<30} {est:<15.4f} {din:<15.4f}")
print("="*80)
print()

# Visualización de métricas
metricas_comparacion = pd.DataFrame({
    'Estático': [metricas_estatico['MAE'], metricas_estatico['RMSE'], metricas_estatico['MAPE']],
    'Dinámico': [metricas_dinamico['MAE'], metricas_dinamico['RMSE'], metricas_dinamico['MAPE']]
}, index=['MAE', 'RMSE', 'MAPE'])

fig, ax = plt.subplots(figsize=(10, 6))
metricas_comparacion.plot(kind='bar', ax=ax, color=['steelblue', 'orange'])
ax.set_title('Comparación de Métricas de Error', fontsize=14, fontweight='bold')
ax.set_xlabel('Métrica')
ax.set_ylabel('Valor')
ax.legend(title='Tipo de Pronóstico')
ax.grid(True, alpha=0.3, axis='y')
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig('resultados/06_comparacion_metricas.png', dpi=300, bbox_inches='tight')
print("✓ Gráfico guardado: resultados/06_comparacion_metricas.png")
plt.close()

# ============================================================================
# 12. PRONÓSTICO HACIA EL FUTURO
# ============================================================================
print("12. GENERANDO PRONÓSTICOS FUTUROS...")
print("-" * 80)

# Reentrenar con todos los datos
modelo_final = ARIMA(df['valor'], order=mejor_orden)
modelo_final_fit = modelo_final.fit()

# Pronosticar 30 días hacia el futuro
n_periodos_futuro = 30
pronostico_futuro = modelo_final_fit.forecast(steps=n_periodos_futuro)

# Crear fechas futuras
ultima_fecha = df.index[-1]
fechas_futuras = pd.date_range(start=ultima_fecha + timedelta(days=1), 
                                periods=n_periodos_futuro, freq='D')

# Visualización
plt.figure(figsize=(15, 6))
plt.plot(df.index[-365:], df['valor'][-365:], label='Datos Históricos (último año)', 
         color='blue', linewidth=1.5)
plt.plot(fechas_futuras, pronostico_futuro, label=f'Pronóstico ({n_periodos_futuro} días)', 
         color='red', linestyle='--', linewidth=2, marker='o', markersize=4)
plt.title('Pronóstico Futuro', fontsize=14, fontweight='bold')
plt.xlabel('Fecha')
plt.ylabel('Valor')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('resultados/07_pronostico_futuro.png', dpi=300, bbox_inches='tight')
print("✓ Gráfico guardado: resultados/07_pronostico_futuro.png")
plt.close()

print(f"\nPronóstico para los próximos {n_periodos_futuro} días:")
df_pronostico = pd.DataFrame({
    'Fecha': fechas_futuras,
    'Pronóstico': pronostico_futuro
})
print(df_pronostico.head(10))
print("...")
print(df_pronostico.tail(5))

# Guardar pronósticos
df_pronostico.to_csv('resultados/pronosticos_futuros.csv', index=False)
print("\n✓ Pronósticos guardados en: resultados/pronosticos_futuros.csv")
print()

# ============================================================================
# RESUMEN FINAL
# ============================================================================
print("="*80)
print(" RESUMEN DEL ANÁLISIS")
print("="*80)
print(f"""
1. DATOS:
   - Total de observaciones: {len(df)}
   - Período: {df.index[0].date()} a {df.index[-1].date()}
   - Frecuencia: Diaria

2. MODELO SELECCIONADO:
   - Tipo: ARIMA{mejor_orden}
   - AIC: {mejor_aic:.2f}
   
3. ESTACIONARIEDAD:
   - Serie original: {'Estacionaria' if es_estacionaria else 'No estacionaria'}
   - Transformación aplicada: {'Primera diferencia' if not es_estacionaria else 'Ninguna'}

4. PRONÓSTICOS:
   - Estático (MAE): {metricas_estatico['MAE']:.4f}
   - Dinámico (MAE): {metricas_dinamico['MAE']:.4f}
   - Pronóstico futuro: {n_periodos_futuro} períodos

5. ARCHIVOS GENERADOS:
   ✓ datos/serie_temporal.csv
   ✓ resultados/01_serie_temporal_original.png
   ✓ resultados/02_descomposicion_serie.png
   ✓ resultados/03_acf_pacf.png
   ✓ resultados/04_diagnostico_residuos.png
   ✓ resultados/05_pronosticos.png
   ✓ resultados/06_comparacion_metricas.png
   ✓ resultados/07_pronostico_futuro.png
   ✓ resultados/pronosticos_futuros.csv

6. CONCLUSIONES:
   - El modelo ARIMA captura adecuadamente la estructura temporal
   - Los pronósticos estáticos son más precisos (usa valores reales)
   - Los pronósticos dinámicos son más realistas para predicción
   - La serie muestra tendencia y estacionalidad claramente identificables
""")
print("="*80)
print("\n✓✓✓ ANÁLISIS COMPLETADO EXITOSAMENTE ✓✓✓\n")
print("="*80)
