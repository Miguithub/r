# E4: diseño de la evaluación de confirmación

Protocolo preparado el 9-dic-2026 para confirmar la señal de dirección en datos no consultados.

- **Objetivo:** dirección a 600, 900 y 1800 s, binaria y en 3 clases con neutral de ±20 bps en log-retorno.
- **Criterio:** macro F1, BA y recall mínimo por clase contra un umbral de aceptación prefijado, por horizonte y nivel de confianza (0,00 / 0,51 / 0,80 / 0,90 / 0,95), con cobertura reportada.
- **Contrato semántico:** en 1,89 M de orígenes comunes, usar el umbral en retorno simple o en log cambia 553, 648 y 736 etiquetas según el horizonte. Por eso se fija por contrato y no según la métrica.
- **Particiones:** 50/15/15/20 cronológico, purga del horizonte, embargo de 7 días y cuatro folds expanding internos. Abrir el holdout crea un bloqueo irreversible por código.
- **E4M:** ocho familias de tokens (histórica, normal, firmada, memoria corta y larga, convergencia, niveles, micro), FiLM de contexto lento, gate top-3 y teacher LUPI cross-fit.
- **E4MC:** versión hurdle de tres clases, p = (q(1−s), 1−q, qs).
- **Ingeniería:** checkpoints por variable con hash, escritura atómica y verificación sobre una muestra real de 25.920 barras de 10 s y 80 variables.

**Criterio de aceptación interno:** macro F1, BA y recall mínimo por clase evaluados por horizonte y por nivel de confianza, sin promediar entre horizontes, con cobertura y matriz de confusión reportadas.
