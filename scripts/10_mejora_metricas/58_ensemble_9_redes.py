import os
import sys
import json
import h5py
import numpy as np
import torch
from sklearn.metrics import roc_auc_score, average_precision_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import metricas_util as mu  # noqa: E402

# ============================================================
# PUNTO 58 - ENSEMBLE DE 9 REDES (SEMILLAS 42, 43 Y 44)
#
# Promedio de logits de: las 3 CNN originales (semilla 42, las del
# modelo de la web) + las 3 CNN de la semilla 43 + las 3 de la semilla
# 44 (punto 57). Misma regla de combinación que el ensemble original.
# Evaluación por segmento. Las probabilidades se guardan para la tabla
# de umbrales (punto 56 --modelo ensemble9).
#
# Salida: resultados/5_experimentos/mejora_metricas/probs_ensemble9.npz y
#         ensemble9_58.json
# ============================================================

RAIZ = mu.RAIZ
sys.path.insert(0, os.path.join(RAIZ, "app_web"))
from backend.modelo.arquitecturas import CNNV2, CNNV3MultiEscala, CNNMultiTarea  # noqa: E402
REDES = ("v2", "v3", "multitarea")
CLASES = {"v2": CNNV2, "v3": CNNV3MultiEscala, "multitarea": CNNMultiTarea}
SEMILLAS = (43, 44)

y_val = np.load(os.path.join(mu.PROC, "etiquetas_val_140_90.npy")).astype(int)
val35 = np.load(os.path.join(mu.RES_ENS, "predicciones_val_ensemble_35.npz"))
cal36 = np.load(os.path.join(mu.RES_ENS, "probabilidades_calfree_ensemble_36.npz"))
y_cal = cal36["etiquetas"].astype(int)

lv = [val35[f"logit_{r}"].astype(np.float64) for r in REDES]
lc = [cal36[f"logit_{r}"].astype(np.float64) for r in REDES]

with h5py.File(os.path.join(RAIZ, "data_calfree", "VitalDB_CalFree_Test_Subset.mat"), "r") as f:
    sig = f["Subset"]["Signals"]
    x_cal = np.empty((sig.shape[2], 1250), dtype=np.float32)
    for a in range(0, sig.shape[2], 20000):
        b = min(a + 20000, sig.shape[2])
        bloque = np.asarray(sig[:, 0, a:b], dtype=np.float32).T
        d = bloque.std(axis=1, keepdims=True)
        d[d < 1e-6] = 1.0
        x_cal[a:b] = (bloque - bloque.mean(axis=1, keepdims=True)) / d

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
auc_redes = {}
for s in SEMILLAS:
    for r in REDES:
        nombre = f"semilla{s}_{r}"
        z_val = np.load(os.path.join(mu.RES_MEJORA, f"logits_val_{nombre}.npy")).astype(np.float64)
        red = CLASES[r]().to(device)
        ck = torch.load(os.path.join(RAIZ, "modelos", "experimento_mejora_metricas", f"{nombre}.pt"),
                        map_location=device, weights_only=False)
        red.load_state_dict(ck["model_state_dict"])
        red.eval()
        with torch.no_grad():
            z_cal = np.concatenate([red(torch.from_numpy(x_cal[a:a + 512]).unsqueeze(1).to(device)).float().cpu().numpy()
                                    for a in range(0, len(x_cal), 512)]).astype(np.float64)
        lv.append(z_val)
        lc.append(z_cal)
        auc_redes[nombre] = float(roc_auc_score(y_val, z_val))

p_val = mu.sigmoide(np.mean(lv, axis=0))
p_cal = mu.sigmoide(np.mean(lc, axis=0))
p_val3 = mu.sigmoide(np.mean(lv[:3], axis=0))
assert abs(roc_auc_score(y_val, p_val3) - 0.7388) < 5e-4

res = {"auc_val_redes_nuevas": auc_redes,
       "ensemble3_original": {"auc_val": float(roc_auc_score(y_val, p_val3)),
                              "auc_calfree": float(roc_auc_score(y_cal, mu.sigmoide(np.mean(lc[:3], axis=0))))},
       "ensemble9": {"auc_val": float(roc_auc_score(y_val, p_val)), "ap_val": float(average_precision_score(y_val, p_val)),
                     "auc_calfree": float(roc_auc_score(y_cal, p_cal)), "ap_calfree": float(average_precision_score(y_cal, p_cal))}}
np.savez(os.path.join(mu.RES_MEJORA, "probs_ensemble9.npz"), p_val=p_val, p_cal=p_cal, y_cal=y_cal)
json.dump(res, open(os.path.join(mu.RES_MEJORA, "ensemble9_58.json"), "w", encoding="utf-8"), indent=2)
print(json.dumps(res, indent=2))
print("El modelo de la web no se modificó.")
