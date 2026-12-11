# Mejora de métricas (scripts 49 a 58)

Experimentos complementarios para mejorar las métricas **sin cambiar el modelo final**.
El modelo final y el de la aplicación web siguen siendo el **CNN-Ensemble de 3 CNN (semilla 42)**,
con los niveles de alerta 0,3039 y 0,4698.

Reglas: todo (umbral, número de segmentos, técnica) se eligió **solo en validación**; CalFree se
evaluó al final. Se reporta CalFree **original** (10,6 % de positivos) y **50/50** (todos los positivos +
la misma cantidad de negativos al azar, 100 repeticiones, semillas 42 a 141).

## Resultado adoptado en la tesis
**Modelo original + umbral 0,431** (sensibilidad 0,70 en validación), por segmento.
En CalFree 50/50 las 7 métricas superan el 60 %:
exactitud 0,641 · precisión 0,646 · sensibilidad 0,623 · especificidad 0,659 · F1 0,634 · ROC-AUC 0,695 · AP 0,690.
Archivo: `tabla_umbrales_56_original.csv` (script 56).

## Técnicas probadas (no superaron al modelo original en CalFree)
| Archivos | Técnica | Script |
|---|---|---|
| seleccion_validacion_51.*, probs_rus50*.npz, logits_val_rus*, historial_rus* | Submuestreo (RUS) 50/50, 60/40, 70/30, con y sin zona gris | 50, 51 |
| datos_53.npz | Rasgos del ECG (FC, SDNN, RMSSD) y logits | 53 |
| combinaciones_54.json, probs_B_*, probs_C_*, probs_BC_* | Ensemble ampliado (B) y rasgos del ECG (C) | 54 |
| agregacion_55.json, tabla_agregacion_55.csv | Agregación de segmentos **sin usar la etiqueta** | 55 |
| ensemble9_58.json, tabla_umbrales_56_ensemble9.csv, logits_val_semilla* | Ensemble de 9 redes (semillas 42, 43 y 44) | 57, 58 |

## Resultado descartado
El **paso 2** de `pasos_1_2_*.json`, `tabla_comparativa_52.csv` y la figura
`fig_mejora_metricas_calfree_5050.png` agrupan segmentos **con la misma etiqueta**: eso usa la
etiqueta para formar las ventanas y sobreestima el desempeño. **No se usa**; la versión correcta es
la del script 55. El **paso 1** de `pasos_1_2_*.json` (umbral de equilibrio por segmento) sí es válido.
