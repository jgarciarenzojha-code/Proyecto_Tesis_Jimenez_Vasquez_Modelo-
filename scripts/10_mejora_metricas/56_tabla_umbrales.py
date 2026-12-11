import os
import sys
import argparse
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import metricas_util as mu  # noqa: E402

# ============================================================
# PUNTO 56 - TABLA DE UMBRALES (SIN REENTRENAR, POR SEGMENTO)
#
# Umbrales calculados SOLO en validación:
#  - los que dan sensibilidad 0,65 · 0,70 · 0,75 · 0,80 en validación
#    (la sensibilidad no depende de la proporción de clases, así que es
#    el mismo umbral en la validación 50/50)
#  - y los ya existentes: 0,3039 (sens. >= 80 %), 0,4592 (equilibrio) y
#    0,4698 (Youden).
# Cada umbral se evalúa en validación, CalFree original y CalFree 50/50
# (100 repeticiones). No se elige nada mirando CalFree: se reporta la
# tabla completa.
#
# Uso: python 56_tabla_umbrales.py [--modelo original|ensemble9]
# Salida: resultados/5_experimentos/mejora_metricas/tabla_umbrales_56_<modelo>.csv
# ============================================================

parser = argparse.ArgumentParser()
parser.add_argument("--modelo", default="original")
args = parser.parse_args()

y_val = np.load(os.path.join(mu.PROC, "etiquetas_val_140_90.npy")).astype(int)
if args.modelo == "original":
    p_val = np.load(os.path.join(mu.RES_ENS, "predicciones_val_ensemble_35.npz"))["prob_ensemble"].astype(np.float64)
    cal = np.load(os.path.join(mu.RES_ENS, "probabilidades_calfree_ensemble_36.npz"))
    p_cal, y_cal = cal["prob_ensemble"].astype(np.float64), cal["etiquetas"].astype(int)
else:
    d = np.load(os.path.join(mu.RES_MEJORA, f"probs_{args.modelo}.npz"))
    p_val, p_cal, y_cal = d["p_val"], d["p_cal"], d["y_cal"].astype(int)

fpr, tpr, thr = roc_curve(y_val, p_val)
umbrales = {}
for s in (0.65, 0.70, 0.75, 0.80):
    i = int(np.argmax(tpr >= s))                   # primer punto con sensibilidad >= s
    umbrales[f"Sensibilidad {s:.2f} en validación"] = float(thr[i])
umbrales["Equilibrio (sens. ≈ espec.)"] = mu.umbral_equilibrio(y_val, p_val)
if args.modelo == "original":
    umbrales["Sensibilidad >= 80 % (tesis)"] = 0.3039
    umbrales["Youden (tesis)"] = 0.4698

filas = []
for nombre, u in sorted(umbrales.items(), key=lambda kv: kv[1]):
    for conjunto, yy, pp, es5050 in (("Validación", y_val, p_val, False), ("CalFree original", y_cal, p_cal, False),
                                     ("CalFree 50/50", y_cal, p_cal, True)):
        m = mu.evaluar_5050(yy, pp, u) if es5050 else mu.metricas(yy, pp, u)
        vals = {n: (m[n]["media"] if es5050 else m[n]) for n in mu.NOMBRES}
        filas.append({"umbral": round(u, 4), "regla": nombre, "conjunto": conjunto, **vals,
                      "todas_>=60": all(v >= 0.60 for v in vals.values()),
                      "todas_>=70": all(v >= 0.70 for v in vals.values())})

df = pd.DataFrame(filas)
ruta = os.path.join(mu.RES_MEJORA, f"tabla_umbrales_56_{args.modelo}.csv")
df.to_csv(ruta, index=False, encoding="utf-8-sig")
pd.set_option("display.width", 250)
print(df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
print(f"\nGuardado: {ruta}")
