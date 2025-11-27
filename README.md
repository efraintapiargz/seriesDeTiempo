# Investigación sobre Series de Tiempo

## 📚 Descripción del Proyecto

Este proyecto contiene una investigación completa sobre Series de Tiempo con implementación práctica en Python.

## 📂 Estructura del Proyecto

```
seriesDeTiempo/
├── README.md                          # Este archivo
├── requirements.txt                   # Dependencias del proyecto
├── documento_teorico.md              # Marco teórico completo
├── analisis_series_tiempo.py         # Código principal de análisis
├── datos/                            # Carpeta para datos
└── resultados/                       # Carpeta para gráficos generados
```

## 🚀 Instrucciones de Ejecución

### Paso 1: Instalar Python
Asegúrate de tener Python 3.8 o superior instalado. Verifica con:
```powershell
python --version
```

### Paso 2: Crear entorno virtual (recomendado)
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### Paso 3: Instalar dependencias
```powershell
pip install -r requirements.txt
```

### Paso 4: Ejecutar el análisis
```powershell
python analisis_series_tiempo.py
```

## 📊 Contenido del Análisis

El código incluye:
- Carga y exploración de datos de series temporales
- Análisis de componentes (tendencia, estacionalidad, ruido)
- Pruebas de estacionariedad (ADF)
- Análisis de autocorrelación (ACF y PACF)
- Implementación de modelos ARIMA
- Pronósticos estáticos y dinámicos
- Evaluación de modelos (MAE, RMSE, MAPE)
- Visualizaciones completas

## 📈 Resultados

Los gráficos generados se guardarán en la carpeta `resultados/`:
- Serie temporal original
- Descomposición de componentes
- Funciones ACF y PACF
- Pronósticos del modelo
- Residuos del modelo

## 📖 Documentación Teórica

Consulta el archivo `documento_teorico.md` para la fundamentación teórica completa.

## 🛠️ Tecnologías Utilizadas

- **Python 3.8+**
- **pandas**: Manipulación de datos
- **numpy**: Operaciones numéricas
- **matplotlib & seaborn**: Visualización
- **statsmodels**: Modelos estadísticos y ARIMA
- **scikit-learn**: Métricas de evaluación

## 💡 Notas

- El código genera datos sintéticos para demostración, pero puede adaptarse fácilmente para usar datos reales
- Las gráficas se guardan automáticamente en formato PNG
- Se incluyen comentarios detallados en el código
