# INVESTIGACIÓN SOBRE SERIES DE TIEMPO

---

## 1. DEFINICIÓN BÁSICA DE SERIE DE TIEMPO

Una **serie de tiempo** (o serie temporal) es una secuencia de observaciones de una variable ordenadas cronológicamente, tomadas a intervalos regulares o irregulares de tiempo. Matemáticamente, se representa como:

$$Y_t = \{y_1, y_2, y_3, ..., y_T\}$$

Donde $t$ representa el tiempo y $T$ es el número total de observaciones.

### Características principales:
- **Dependencia temporal**: Las observaciones no son independientes entre sí
- **Orden cronológico**: El orden de las observaciones es fundamental
- **Intervalos regulares**: Generalmente se miden en períodos fijos (días, meses, años)

### Ejemplos:
- Temperatura diaria de una ciudad
- Precio de acciones en bolsa
- Ventas mensuales de una empresa
- PIB trimestral de un país
- Tráfico web por hora

---

## 2. COMPONENTES DE UNA SERIE DE TIEMPO

Una serie de tiempo puede descomponerse en cuatro componentes principales:

### 2.1 Tendencia (T)
Movimiento a largo plazo de la serie. Representa el comportamiento general ascendente, descendente o estable a lo largo del tiempo.

**Ejemplo**: El crecimiento poblacional de un país muestra una tendencia ascendente.

### 2.2 Estacionalidad (S)
Patrones que se repiten en intervalos fijos (estaciones del año, meses, días de la semana). Son fluctuaciones regulares y predecibles.

**Ejemplo**: Las ventas de helados aumentan en verano y disminuyen en invierno.

### 2.3 Ciclo (C)
Fluctuaciones a largo plazo que no tienen un período fijo. Generalmente asociadas con ciclos económicos o de negocios.

**Ejemplo**: Los ciclos de expansión y recesión económica.

### 2.4 Componente Irregular o Ruido (I)
Variaciones aleatorias e impredecibles que no siguen ningún patrón. También llamado componente residual.

**Ejemplo**: Un evento inesperado como una pandemia afectando las ventas.

### Modelos de Descomposición:

**Modelo Aditivo:**
$$Y_t = T_t + S_t + C_t + I_t$$

Usado cuando la magnitud de las fluctuaciones estacionales no depende del nivel de la serie.

**Modelo Multiplicativo:**
$$Y_t = T_t \times S_t \times C_t \times I_t$$

Usado cuando las fluctuaciones estacionales varían proporcionalmente con el nivel de la serie.

---

## 3. PRONÓSTICOS DENTRO Y FUERA DE LA MUESTRA

### 3.1 Pronósticos Dentro de la Muestra (In-Sample Forecasting)

Se generan predicciones para el período de tiempo que ya contiene datos observados. Se utilizan para:
- **Validar el modelo**: Comparar predicciones con valores reales conocidos
- **Ajustar parámetros**: Optimizar el modelo antes de hacer predicciones futuras
- **Medir el ajuste**: Evaluar qué tan bien el modelo captura los patrones históricos

**Ventaja**: Permite evaluar la precisión del modelo con datos conocidos.  
**Desventaja**: No garantiza un buen desempeño en datos futuros (puede haber sobreajuste).

### 3.2 Pronósticos Fuera de la Muestra (Out-of-Sample Forecasting)

Se generan predicciones para períodos futuros sin datos observados. Este es el objetivo final de la mayoría de análisis de series de tiempo.

**Proceso típico:**
1. Dividir los datos en conjunto de entrenamiento y prueba
2. Entrenar el modelo con el conjunto de entrenamiento
3. Generar pronósticos para el conjunto de prueba
4. Evaluar la precisión predictiva

**Ventaja**: Evalúa la verdadera capacidad predictiva del modelo.  
**Desventaja**: Requiere suficientes datos históricos para validación.

---

## 4. PRONÓSTICOS ESTÁTICOS Y DINÁMICOS

### 4.1 Pronósticos Estáticos (Static Forecasts)

En cada paso de predicción, se utilizan los **valores reales observados** como entrada para el siguiente pronóstico.

**Proceso:**
- Para predecir $\hat{Y}_{t+1}$, se usa $Y_t$ (valor real)
- Para predecir $\hat{Y}_{t+2}$, se usa $Y_{t+1}$ (valor real)
- Y así sucesivamente...

**Características:**
- Los errores no se acumulan
- Más preciso a corto plazo
- Útil para evaluar el ajuste del modelo
- No refleja el uso práctico del modelo

### 4.2 Pronósticos Dinámicos (Dynamic Forecasts)

Se utilizan los **valores predichos** (no los reales) como entrada para pronósticos subsecuentes.

**Proceso:**
- Para predecir $\hat{Y}_{t+1}$, se usa $Y_t$ (valor real)
- Para predecir $\hat{Y}_{t+2}$, se usa $\hat{Y}_{t+1}$ (valor predicho)
- Para predecir $\hat{Y}_{t+3}$, se usa $\hat{Y}_{t+2}$ (valor predicho)
- Y así sucesivamente...

**Características:**
- Los errores se acumulan
- Más realista para uso práctico
- La precisión disminuye con el horizonte de predicción
- Mejor para evaluar capacidad predictiva real

---

## 5. METODOLOGÍA DE BOX-JENKINS

La metodología de Box-Jenkins es un enfoque sistemático para identificar, estimar y validar modelos ARIMA (AutoRegressive Integrated Moving Average). Fue desarrollada por George Box y Gwilym Jenkins en 1970.

### 5.1 Fases del Proceso

#### **Fase 1: Identificación**

**Objetivo**: Determinar los órdenes p, d, q del modelo ARIMA(p,d,q)

**Pasos:**
1. **Verificar estacionariedad** usando:
   - Gráfica de la serie temporal
   - Prueba de Dickey-Fuller Aumentada (ADF)
   - Prueba KPSS

2. **Diferenciación** si es necesario:
   - Primera diferencia: $\Delta Y_t = Y_t - Y_{t-1}$
   - Segunda diferencia: $\Delta^2 Y_t = \Delta Y_t - \Delta Y_{t-1}$
   - El orden d indica el número de diferenciaciones

3. **Analizar ACF y PACF**:
   - **ACF (Autocorrelation Function)**: Identifica el orden q (MA)
   - **PACF (Partial Autocorrelation Function)**: Identifica el orden p (AR)

**Patrones de identificación:**
| Modelo | ACF | PACF |
|--------|-----|------|
| AR(p) | Decae gradualmente | Corte después del lag p |
| MA(q) | Corte después del lag q | Decae gradualmente |
| ARMA(p,q) | Decae gradualmente | Decae gradualmente |

#### **Fase 2: Estimación**

**Objetivo**: Estimar los parámetros del modelo identificado

Se utilizan métodos como:
- **Máxima Verosimilitud (ML)**
- **Mínimos Cuadrados**
- **Mínimos Cuadrados Condicionales**

El modelo ARIMA(p,d,q) se expresa como:

$$\phi(B)(1-B)^d Y_t = \theta(B)\epsilon_t$$

Donde:
- $\phi(B)$ = operador autoregresivo de orden p
- $(1-B)^d$ = operador de diferenciación de orden d
- $\theta(B)$ = operador de media móvil de orden q
- $\epsilon_t$ = término de error (ruido blanco)

#### **Fase 3: Validación (Diagnóstico)**

**Objetivo**: Verificar que el modelo es adecuado

**Verificaciones:**
1. **Análisis de residuos**:
   - Los residuos deben comportarse como ruido blanco
   - Media cercana a cero
   - Varianza constante
   - No correlacionados

2. **Pruebas estadísticas**:
   - Test de Ljung-Box: Verifica ausencia de autocorrelación en residuos
   - Test de Jarque-Bera: Verifica normalidad de residuos

3. **Criterios de información**:
   - AIC (Akaike Information Criterion)
   - BIC (Bayesian Information Criterion)
   - Menor valor indica mejor modelo

#### **Fase 4: Pronóstico**

Si el modelo pasa la validación, se utiliza para generar pronósticos futuros con intervalos de confianza.

### 5.2 Modelos de la Familia ARIMA

**AR(p) - Autoregresivo:**
$$Y_t = c + \phi_1 Y_{t-1} + \phi_2 Y_{t-2} + ... + \phi_p Y_{t-p} + \epsilon_t$$

**MA(q) - Media Móvil:**
$$Y_t = \mu + \epsilon_t + \theta_1 \epsilon_{t-1} + \theta_2 \epsilon_{t-2} + ... + \theta_q \epsilon_{t-q}$$

**ARMA(p,q):**
$$Y_t = c + \phi_1 Y_{t-1} + ... + \phi_p Y_{t-p} + \epsilon_t + \theta_1 \epsilon_{t-1} + ... + \theta_q \epsilon_{t-q}$$

**ARIMA(p,d,q):**
ARMA aplicado a la serie diferenciada d veces.

---

## 6. EVALUACIÓN DE MODELOS DE SERIES DE TIEMPO

### 6.1 Métricas de Error

#### **MAE (Mean Absolute Error)**
$$MAE = \frac{1}{n}\sum_{i=1}^{n}|Y_i - \hat{Y}_i|$$

- Promedio de los errores absolutos
- Fácil de interpretar (misma unidad que los datos)
- No penaliza errores grandes desproporcionadamente

#### **MSE (Mean Squared Error)**
$$MSE = \frac{1}{n}\sum_{i=1}^{n}(Y_i - \hat{Y}_i)^2$$

- Promedio de los errores al cuadrado
- Penaliza más los errores grandes
- Sensible a outliers

#### **RMSE (Root Mean Squared Error)**
$$RMSE = \sqrt{\frac{1}{n}\sum_{i=1}^{n}(Y_i - \hat{Y}_i)^2}$$

- Raíz cuadrada del MSE
- Misma unidad que los datos originales
- Interpretación más intuitiva que MSE

#### **MAPE (Mean Absolute Percentage Error)**
$$MAPE = \frac{100\%}{n}\sum_{i=1}^{n}\left|\frac{Y_i - \hat{Y}_i}{Y_i}\right|$$

- Error porcentual promedio
- Independiente de la escala
- Útil para comparar series diferentes
- Problema: indefinido cuando $Y_i = 0$

#### **R² (Coeficiente de Determinación)**
$$R^2 = 1 - \frac{\sum(Y_i - \hat{Y}_i)^2}{\sum(Y_i - \bar{Y})^2}$$

- Proporción de varianza explicada por el modelo
- Valor entre 0 y 1 (más cercano a 1 es mejor)

### 6.2 Criterios de Información

**AIC (Akaike Information Criterion):**
$$AIC = 2k - 2\ln(L)$$

**BIC (Bayesian Information Criterion):**
$$BIC = k\ln(n) - 2\ln(L)$$

Donde:
- k = número de parámetros
- L = función de verosimilitud
- n = tamaño de la muestra

**Uso**: Menor valor indica mejor modelo. BIC penaliza más la complejidad.

### 6.3 Validación Cruzada para Series de Tiempo

**Time Series Cross-Validation (Rolling Origin):**
- No se puede usar validación cruzada tradicional (aleatoria)
- Se respeta el orden temporal
- Se expande o mueve la ventana de entrenamiento progresivamente

---

## 7. AUTOCORRELACIÓN

### 7.1 Definición

La **autocorrelación** mide la correlación de una serie de tiempo consigo misma en diferentes rezagos (lags) temporales.

$$\rho_k = \frac{Cov(Y_t, Y_{t-k})}{Var(Y_t)}$$

Donde:
- $\rho_k$ = autocorrelación en el lag k
- $k$ = número de períodos de rezago

### 7.2 Función de Autocorrelación (ACF)

**Definición**: Correlación entre $Y_t$ y $Y_{t-k}$ para diferentes valores de k.

**Interpretación:**
- Valores cercanos a 1: fuerte correlación positiva
- Valores cercanos a -1: fuerte correlación negativa
- Valores cercanos a 0: no hay correlación

**Uso en Box-Jenkins:**
- Identificar componentes MA (Media Móvil)
- Detectar estacionalidad
- Verificar estacionariedad

### 7.3 Función de Autocorrelación Parcial (PACF)

**Definición**: Correlación entre $Y_t$ y $Y_{t-k}$ después de eliminar el efecto de los lags intermedios.

**Diferencia con ACF:**
- ACF: Correlación total (incluye efectos indirectos)
- PACF: Correlación directa (excluye efectos indirectos)

**Uso en Box-Jenkins:**
- Identificar componentes AR (Autoregresivos)
- Determinar el orden p del modelo AR

### 7.4 Prueba de Ljung-Box

Prueba estadística para verificar si las autocorrelaciones son significativamente diferentes de cero.

**Hipótesis:**
- $H_0$: Los datos son independientes (no hay autocorrelación)
- $H_1$: Los datos no son independientes (hay autocorrelación)

**Estadístico:**
$$Q = n(n+2)\sum_{k=1}^{h}\frac{\rho_k^2}{n-k}$$

Si p-value < 0.05, se rechaza $H_0$ (hay autocorrelación significativa).

---

## 8. APLICACIONES DE SERIES DE TIEMPO

### 8.1 Economía y Finanzas
- **Predicción de precios de acciones**: Modelos ARIMA, GARCH
- **Pronóstico de tasas de cambio**: Análisis de volatilidad
- **Proyección del PIB**: Modelos macroeconómicos
- **Análisis de inflación**: Predicción de índices de precios
- **Gestión de riesgos**: VaR (Value at Risk)

### 8.2 Negocios y Marketing
- **Demanda de productos**: Optimización de inventarios
- **Ventas futuras**: Planificación de producción
- **Análisis de tráfico web**: Optimización de recursos
- **Predicción de ingresos**: Planificación financiera
- **Análisis de clientes**: Detección de patrones de comportamiento

### 8.3 Ciencias Naturales y Medio Ambiente
- **Pronóstico del clima**: Temperatura, precipitación
- **Calidad del aire**: Contaminantes atmosféricos
- **Oceanografía**: Nivel del mar, mareas
- **Sismología**: Predicción de terremotos
- **Ecología**: Población de especies

### 8.4 Energía
- **Demanda eléctrica**: Planificación de generación
- **Precios de energía**: Trading energético
- **Energías renovables**: Predicción de generación solar/eólica
- **Consumo de gas**: Planificación de distribución

### 8.5 Salud Pública
- **Epidemiología**: Propagación de enfermedades
- **Uso de recursos hospitalarios**: Planificación de capacidad
- **Tendencias de mortalidad**: Políticas de salud pública
- **Efectividad de tratamientos**: Análisis longitudinal

### 8.6 Manufactura e Industria
- **Control de calidad**: Detección de anomalías
- **Mantenimiento predictivo**: IoT y sensores
- **Optimización de procesos**: Eficiencia productiva
- **Gestión de cadena de suministro**: Logística

### 8.7 Tecnología e Internet
- **Tráfico de red**: Planificación de capacidad
- **Detección de anomalías**: Ciberseguridad
- **Análisis de logs**: Monitoreo de sistemas
- **Uso de aplicaciones**: Experiencia de usuario

### 8.8 Transporte
- **Tráfico vehicular**: Planificación urbana
- **Demanda de transporte público**: Optimización de rutas
- **Predicción de retrasos**: Aviación, ferrocarriles
- **Logística de entrega**: Optimización de flotas

---

## 9. ESTACIONARIEDAD

### 9.1 Concepto

Una serie de tiempo es **estacionaria** si sus propiedades estadísticas no cambian en el tiempo:

1. **Media constante**: $E[Y_t] = \mu$ para todo t
2. **Varianza constante**: $Var(Y_t) = \sigma^2$ para todo t
3. **Autocovarianza dependiente solo del lag**: $Cov(Y_t, Y_{t-k})$ depende solo de k, no de t

### 9.2 Importancia

La mayoría de modelos (ARIMA) requieren estacionariedad porque:
- Simplifica el análisis matemático
- Hace que los patrones sean predecibles
- Permite generalización de resultados

### 9.3 Pruebas de Estacionariedad

**Test de Dickey-Fuller Aumentada (ADF):**
- $H_0$: La serie tiene raíz unitaria (NO estacionaria)
- $H_1$: La serie es estacionaria
- Si p-value < 0.05, rechazamos $H_0$ (es estacionaria)

**Test KPSS:**
- $H_0$: La serie es estacionaria
- $H_1$: La serie NO es estacionaria
- Complementario al ADF

### 9.4 Transformaciones para Lograr Estacionariedad

1. **Diferenciación**: $\Delta Y_t = Y_t - Y_{t-1}$
2. **Transformación logarítmica**: $\ln(Y_t)$ (estabiliza varianza)
3. **Transformación Box-Cox**: Familia de transformaciones potenciales
4. **Detrending**: Eliminar tendencia mediante regresión

---

## CONCLUSIÓN

El análisis de series de tiempo es una herramienta fundamental en múltiples disciplinas. La metodología de Box-Jenkins, junto con las técnicas de evaluación y validación adecuadas, permite construir modelos predictivos robustos que capturan la estructura temporal de los datos y generan pronósticos precisos para la toma de decisiones.

