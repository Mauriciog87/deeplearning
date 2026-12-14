# RL Roulette · Plan de implementación

Base de trabajo `40f42ae`. Las reproducciones originales y su alcance están en [el diagnóstico](ANALISIS_TECNICO.md).

## Orden y aceptación

| Etapa | Entrega | Verificación |
|---|---|---|
| 1. Proteger el historial | Salidas atómicas, comprobación de rutas, CSV por sesión, esquema recuperable, captura sin clics por defecto | Intentar reemplazar entradas y enlaces con archivos descartables, restaurar el SQL y comparar sesiones tras exportar e importar |
| 2. Registrar el giro correcto | Control de versión, reintentos, lotes OCR reconciliados y selección por ID | Dos escritores, eventos tardíos, dos giros iguales y pantalla repetida. La interfaz guarda las predicciones que muestra |
| 3. Evaluar sobre los mismos datos | Semillas por fase, reserva ordenada, comparador común, cobertura y estado de decisión HH | Comprobar independencia de semillas, orden de IDs, reserva mayor de 100, terminación temprana y clave Q actualizada |
| 4. Corregir los diagnósticos | Distancias descriptivas, pruebas de uniformidad, rachas, vecindad y remuestreo con huecos | Controles uniformes y extremos, sesiones separadas, pesos y saldo cero |
| 5. Medir el aprendizaje temporal | Repetición y Markov, campaña independiente, pruebas automatizadas y documentación | Comparación emparejada, trazas por ensayo y prueba de causalidad. Distinguir dependencias ausentes de errores de ejecución |

## Diseño de la campaña antes de ejecutarla

Se reserva la semilla raíz `20261213`. Serán 50 ensayos por escenario, con 600 giros iniciales y 300 para evaluar. Se incluyen uniformidad, sesgo fijo del 15 % sobre el 7 y mezclas de repetición del 3 %, 10 % y 30 %. La mezcla vuelve a tomar el resultado anterior con la probabilidad indicada y, de otro modo, sortea entre los 37 valores.

Se comparan el pronóstico uniforme, la frecuencia acumulada suavizada, la repetición y una matriz de Markov. Los dos últimos se ajustan con el prefijo y usan el último número observado antes de cada pronóstico. Se registran pérdida logarítmica, Brier, Top-1 y diferencias emparejadas contra uniforme. Las campañas anteriores se conservan intactas. Los datos sintéticos permiten verificar el comportamiento del código bajo hipótesis conocidas.
