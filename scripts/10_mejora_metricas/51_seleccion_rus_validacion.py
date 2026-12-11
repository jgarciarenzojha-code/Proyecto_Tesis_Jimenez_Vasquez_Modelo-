import os
import sys
import json
import time
import h5py
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, average_precision_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import metricas_util as mu  # noqa: E402

# ============================================================
# PUNTO 51 - ELEGIR EN VALIDACIÓN LA MEJOR CONFIGURACIÓN RUS
#
# 1) Para cada configuración del punto 50 arma el ensemble (promedio
#    de logits de las tres CNN, igual que el modelo original) y calcula
#    ROC-AUC y AP en VALIDACIÓN.
# 2) Elige, solo con validación (mayor ROC-AUC):
#      - la mejor del paso 3 (rus50, rus60, rus70)
#      - la mejor del paso 4 (rus50_szg, rus60_szg, rus70_szg)
# 3) Solo para las elegidas, calcula las probabilidades en CalFree
#    (una vez) y las guarda para el punto 49 (pasos 1 y 2).
#
# Salidas (resultados/5_experimentos/mejora_metricas/):
#   seleccion_validacion_51.csv / .json, probs_<config>.npz
# ============================================================

RAIZ = mu.RAIZ
sys.path.insert(0, os.path.join(RAIZ, "app_web"))
from backend.modelo.arquitecturas import CNNV2, CNNV3MultiEscala, CNNMultiTarea  # noqa: E402

REDES = ("v2", "v3", "multitarea")
CARPETA_MODELOS = os.path.join(RAIZ, "modelos", "experimento_mejora_metricas")
y_val = np.load(os.path.join(mu.PROC, "etiquetas_val_140_90.npy")).astype(int)

# Referencia: modelo original
orig = np.load(os.path.join(mu.RES_ENS, "predicciones_val_ensemble_35.npz"))
filas = [{"config": "original", "paso": "-", "roc_auc_val": roc_auc_score(y_val, orig["prob_ensemble"]),
          "ap_val": average_precision_score(y_val, orig["prob_ensemble"])}]

configs = {"paso3": ["rus50", "rus60", "rus70"], "paso4": ["rus50_szg", "rus60_szg", "rus70_szg"]}
for paso, lista in configs.items():
    for c in lista:
        rutas = [os.path.join(mu.RES_MEJORA, f"logits_val_{c}_{r}.npy") for r in REDES]
        if not all(os.path.exists(r) for r in rutas):
            continue
        z = np.mean([np.load(r) for r in rutas], axis=0)
        p = mu.sigmoide(z)
        fila = {"config": c, "paso": paso, "roc_auc_val": roc_auc_score(y_val, p), "ap_val": average_precision_score(y_val, p)}
        for r, ruta in zip(REDES, rutas):
            fila[f"auc_val_{r}"] = roc_auc_score(y_val, np.load(ruta))
        filas.append(fila)

df = pd.DataFrame(filas)
print("=" * 78 + "\nPUNTO 51 - ENSEMBLE DE CADA CONFIGURACIÓN EN VALIDACIÓN\n" + "=" * 78)
print(df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

elegidas = {}
for paso in configs:
    sub = df[df.paso == paso]
    if len(sub):
        elegidas[paso] = sub.loc[sub.roc_auc_val.idxmax(), "config"]
print("\nElegidas SOLO con validación (mayor ROC-AUC):", elegidas)
df.to_csv(os.path.join(mu.RES_MEJORA, "seleccion_validacion_51.csv"), index=False, encoding="utf-8-sig")
json.dump({"elegidas": elegidas, "tabla": filas}, open(os.path.join(mu.RES_MEJORA, "seleccion_validacion_51.json"), "w",
          encoding="utf-8"), indent=2, ensure_ascii=False, default=float)

# ------------------------------------------------------------
# CalFree solo para las configuraciones elegidas
# ------------------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLASES = {"v2": CNNV2, "v3": CNNV3MultiEscala, "multitarea": CNNMultiTarea}
with h5py.File(os.path.join(RAIZ, "data_calfree", "VitalDB_CalFree_Test_Subset.mat"), "r") as f:
    s = f["Subset"]
    sbp = np.asarray(s["SBP"]).reshape(-1)
    dbp = np.asarray(s["DBP"]).reshape(-1)
    y_cal = ((sbp >= 140) | (dbp >= 90)).astype(int)
    sig = s["Signals"]
    x_cal = np.empty((sig.shape[2], sig.shape[0]), dtype=np.float32)
    for a in range(0, sig.shape[2], 20000):
        b = min(a + 20000, sig.shape[2])
        bloque = np.asarray(sig[:, 0, a:b], dtype=np.float32).T
        std = bloque.std(axis=1, keepdims=True)
        std[std < 1e-6] = 1.0
        x_cal[a:b] = (bloque - bloque.mean(axis=1, keepdims=True)) / std
ref = np.load(os.path.join(mu.RES_ENS, "probabilidades_calfree_ensemble_36.npz"))["etiquetas"]
assert np.array_equal(ref.astype(int), y_cal)

for paso, c in elegidas.items():
    logits = []
    for r in REDES:
        red = CLASES[r]().to(device)
        ck = torch.load(os.path.join(CARPETA_MODELOS, f"{c}_{r}.pt"), map_location=device, weights_only=False)
        # La multitarea se entrenó con cabezas extra de PAS/PAD: se cargan todas, la app usa solo la de clase.
        red.load_state_dict(ck["model_state_dict"])
        red.eval()
        with torch.no_grad():
            logits.append(np.concatenate([red(torch.from_numpy(x_cal[a:a + 512]).unsqueeze(1).to(device)).float().cpu().numpy()
                                          for a in range(0, len(x_cal), 512)]))
    p_cal = mu.sigmoide(np.mean(logits, axis=0))
    z_val = np.mean([np.load(os.path.join(mu.RES_MEJORA, f"logits_val_{c}_{r}.npy")) for r in REDES], axis=0)
    np.savez(os.path.join(mu.RES_MEJORA, f"probs_{c}.npz"), p_val=mu.sigmoide(z_val), p_cal=p_cal, y_cal=y_cal)
    print(f"{paso}: {c} → probabilidades de CalFree guardadas (AUC CalFree {roc_auc_score(y_cal, p_cal):.4f})")
print("\nEl modelo original y sus resultados no se modificaron.")
