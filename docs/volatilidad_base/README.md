# Volatilidad base (análisis preexperimental)

Resumen del estudio de volatilidad de BTCUSDT a 1 s (113.184.000 precios, abr-2023 → oct-2026, 1-dic-2026). La versión completa, con todas las tablas y el entorno fijado, está en [fourier/docs/volatilidad_base](https://github.com/Miguithub/fourier/tree/main/docs/volatilidad_base).

| Hallazgo | Valor |
|---|---|
| Retornos cero a 1 s / 10 s / 15 s | 45,3 % / 18,4 % / 14,0 % |
| Curtosis excedente a 1 s / 10 s / 15 s | 726,8 / 98,6 / 94,7 |
| Firma de volatilidad (RV 1 s / RV 15 s) | 0,72 |
| Persistencia GARCH(1,1) mensual mediana a 10 s | ≈ 1 (58 % de los meses cerca de la raíz unitaria) |
| Rechazos HAC de varianza a 10 s con 7 / 30 / 90 días | 1,1 % / 15,1 % / 37,9 % |
| Regímenes propuestos por segmentación | 27 cortes, 16 robustos a la penalización |
| Mejor variante por QLIKE (8 meses diagnósticos) | GARCH normal frente a t y GJR-t |

**Decisiones que fijó:**
- barras de 10 s como frecuencia base;
- persistencia, EWMA y HAR como baselines obligatorios;
- reporte por régimen y bootstrap por días.
