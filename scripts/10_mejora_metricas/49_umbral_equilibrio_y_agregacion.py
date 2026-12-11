import os
import sys
import json
import argparse
import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import metricas_util as mu  # noqa: E402

# ============================================================
# PUNTO 49 - PASOS 1 Y 2: UMBRAL DE EQUILIBRIO Y AGREGACIÓN
#
# Paso 1: umbral donde sensibilidad y especificidad son más parecidas,
#         elegido SOLO en validación (la sensibilidad y la especificidad
#         no dependen de la proporción de clases, así que es el mismo
#         umbral que en una validación 50/50). Se evalúa en CalFree
#         original y CalFree 50/50 (100 repeticiones).
# Paso 2: promedio de 3, 5 y 10 segmentos del mismo sujeto y con la misma
#         etiqueta (30, 50 y 100 s; ver metricas_util.ventanas). El número
#         de segmentos y su umbral se eligen SOLO en validación: mayor
#         ROC-AUC entre los k con al menos 100 ventanas positivas en
#         validación (regla fijada antes de evaluar CalFree).
#
# Uso: python 49_umbral_equilibrio_y_agregacion.py --modelo original
#      (o el nombre de una configuración reentrenada del punto 51)
# Salida: resultados/5_experimentos/mejora_metricas/pasos_1_2_<modelo>.json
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

s_val, s_cal = mu.sujetos_validacion(), mu.sujetos_calfree()
assert len(s_val) == len(y_val) == len(p_val) and len(s_cal) == len(y_cal) == len(p_cal)

print("=" * 78)
print(f"PUNTO 49 - PASOS 1 Y 2 | modelo: {args.modelo}")
print("=" * 78)


def mostrar(nombre, m):
    print(f"  {nombre:<22} " + " | ".join(f"{k[:5]} {m[k]:.3f}" for k in mu.NOMBRES))


def mostrar_5050(nombre, m):
    print(f"  {nombre:<22} " + " | ".join(f"{k[:5]} {m[k]['media']:.3f}" for k in mu.NOMBRES))


MIN_POSITIVAS = 100
salida = {"modelo": args.modelo}

# ---------------- Paso 1 ----------------
u1 = mu.umbral_equilibrio(y_val, p_val)
paso1 = {
    "umbral_equilibrio": u1,
    "validacion": mu.metricas(y_val, p_val, u1),
    "validacion_5050": mu.evaluar_5050(y_val, p_val, u1),
    "calfree": mu.metricas(y_cal, p_cal, u1),
    "calfree_5050": mu.evaluar_5050(y_cal, p_cal, u1),
}
salida["paso1"] = paso1
print(f"\nPASO 1 · umbral de equilibrio (elegido en validación) = {u1:.4f}")
mostrar("Validación original", paso1["validacion"])
mostrar_5050("Validación 50/50", paso1["validacion_5050"])
mostrar("CalFree original", paso1["calfree"])
mostrar_5050("CalFree 50/50", paso1["calfree_5050"])

# ---------------- Paso 2 ----------------
print("\nPASO 2 · agregación de segmentos (selección en validación)")
candidatos = {}
for k in (3, 5, 10):
    _, vy, vp = mu.ventanas(s_val, y_val, p_val, k)
    auc = roc_auc_score(vy, vp)
    candidatos[k] = {"auc_val": float(auc), "ventanas_val": int(len(vy)), "positivas_val": int(vy.sum())}
    print(f"  k = {k:>2} ({k * 10} s): AUC validación {auc:.4f} | ventanas {len(vy):,} (positivas {vy.sum():,})")
validos = [c for c in candidatos if candidatos[c]["positivas_val"] >= MIN_POSITIVAS]
k = max(validos, key=lambda c: candidatos[c]["auc_val"])
_, vy_val, vp_val = mu.ventanas(s_val, y_val, p_val, k)
_, vy_cal, vp_cal = mu.ventanas(s_cal, y_cal, p_cal, k)
u2 = mu.umbral_equilibrio(vy_val, vp_val)
paso2 = {
    "candidatos": candidatos, "k_elegido": int(k), "umbral_equilibrio": u2,
    "ventanas_calfree": int(len(vy_cal)), "positivas_calfree": int(vy_cal.sum()),
    "validacion": mu.metricas(vy_val, vp_val, u2),
    "validacion_5050": mu.evaluar_5050(vy_val, vp_val, u2),
    "calfree": mu.metricas(vy_cal, vp_cal, u2),
    "calfree_5050": mu.evaluar_5050(vy_cal, vp_cal, u2),
}
salida["paso2"] = paso2
print(f"  Elegido en validación: k = {k} ({k * 10} s) · umbral de equilibrio = {u2:.4f}")
print(f"  CalFree: {len(vy_cal):,} ventanas ({vy_cal.sum():,} positivas)")
mostrar("Validación original", paso2["validacion"])
mostrar_5050("Validación 50/50", paso2["validacion_5050"])
mostrar("CalFree original", paso2["calfree"])
mostrar_5050("CalFree 50/50", paso2["calfree_5050"])

ruta = os.path.join(mu.RES_MEJORA, f"pasos_1_2_{args.modelo}.json")
json.dump(salida, open(ruta, "w", encoding="utf-8"), indent=2, ensure_ascii=False, default=float)
print(f"\nGuardado: {ruta}")
print("No se modificó ningún modelo ni resultado anterior.")
