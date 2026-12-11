import os
import sys
import json
import time
import argparse
import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, average_precision_score

# ============================================================
# PUNTO 57 - ENTRENAR LAS 3 CNN CON OTRAS SEMILLAS (43 Y 44)
#
# Misma configuración que el modelo original (Tabla IV): TODOS los
# segmentos de entrenamiento (1 034 sujetos) y pos_weight = neg/pos de
# entrenamiento (8,50). Solo cambia la semilla (pesos iniciales, orden
# de los datos y dropout). Validación completa para early stopping.
# CalFree NO se usa aquí. El modelo de la web no se modifica.
#
# Salidas:
#   modelos/experimento_mejora_metricas/semilla<S>_<red>.pt
#   resultados/5_experimentos/mejora_metricas/logits_val_semilla<S>_<red>.npy,
#   historial_semilla<S>_<red>.csv, resumen_semillas_57.json
# ============================================================

RAIZ = r"E:\Tesis_PulseDB"
sys.path.insert(0, os.path.join(RAIZ, "app_web"))
from backend.modelo.arquitecturas import CNNV2, CNNV3MultiEscala, CNNMultiTarea  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--semillas", default="43,44")
args = parser.parse_args()
SEMILLAS = [int(x) for x in args.semillas.split(",")]

PROC = os.path.join(RAIZ, "procesado")
CARPETA_MODELOS = os.path.join(RAIZ, "modelos", "experimento_mejora_metricas")
CARPETA_RES = os.path.join(RAIZ, "resultados", "5_experimentos", "mejora_metricas")
os.makedirs(CARPETA_MODELOS, exist_ok=True)
os.makedirs(CARPETA_RES, exist_ok=True)

SEED, BATCH, MAX_EPOCHS, PATIENCE, LR, WD = 42, 128, 15, 4, 1e-3, 1e-4
LAMBDA_SBP, LAMBDA_DBP = 0.15, 0.10
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def zscore(bloque):
    std = bloque.std(axis=1, keepdims=True)
    std[std < 1e-6] = 1.0
    return ((bloque - bloque.mean(axis=1, keepdims=True)) / std).astype(np.float32)


# ------------------------------------------------------------
# Datos (una sola lectura)
# ------------------------------------------------------------
idx_train = np.load(os.path.join(PROC, "indices_train.npy"))
idx_val = np.load(os.path.join(PROC, "indices_val.npy"))
y_tr_all = np.load(os.path.join(PROC, "etiquetas_train_140_90.npy")).astype(np.float32)
y_val = np.load(os.path.join(PROC, "etiquetas_val_140_90.npy")).astype(np.float32)

t0 = time.time()
with h5py.File(os.path.join(RAIZ, "data_train", "VitalDB_Train_Subset.mat"), "r") as f:
    s = f["Subset"]
    sbp_all = np.asarray(s["SBP"]).reshape(-1).astype(np.float32)
    dbp_all = np.asarray(s["DBP"]).reshape(-1).astype(np.float32)
    sig = s["Signals"]
    ecg_all = np.empty((sig.shape[2], sig.shape[0]), dtype=np.float32)
    for a in range(0, sig.shape[2], 20000):
        b = min(a + 20000, sig.shape[2])
        ecg_all[a:b] = zscore(np.asarray(sig[:, 0, a:b], dtype=np.float32).T)
assert np.array_equal(y_tr_all, ((sbp_all[idx_train] >= 140) | (dbp_all[idx_train] >= 90)).astype(np.float32))
x_tr_all, s_tr_all, d_tr_all = ecg_all[idx_train], sbp_all[idx_train], dbp_all[idx_train]
x_va = ecg_all[idx_val]
del ecg_all
print(f"Datos cargados en {time.time() - t0:.0f} s | train {len(y_tr_all):,} | validación {len(y_val):,}", flush=True)


class MultiTareaEntrenamiento(CNNMultiTarea):
    def forward(self, x):
        for capa in (self.entry, self.block1, self.block2, self.block3, self.block4, self.pool):
            x = capa(x)
        h = self.shared(x)
        return self.head_class(h).squeeze(1), self.head_sbp(h).squeeze(1), self.head_dbp(h).squeeze(1)


def entrenar(semilla, red):
    np.random.seed(semilla)
    torch.manual_seed(semilla)
    torch.cuda.manual_seed_all(semilla)
    sel = np.arange(len(y_tr_all))
    x_tr, y_tr = x_tr_all[sel], y_tr_all[sel]
    s_tr, d_tr = s_tr_all[sel], d_tr_all[sel]
    s_n = ((s_tr - s_tr.mean()) / s_tr.std()).astype(np.float32)
    d_n = ((d_tr - d_tr.mean()) / d_tr.std()).astype(np.float32)
    clip = None if red == "v2" else 5.0
    modelo = {"v2": CNNV2, "v3": CNNV3MultiEscala, "multitarea": MultiTareaEntrenamiento}[red]().to(device)
    pw = float((y_tr == 0).sum() / (y_tr == 1).sum())
    criterio = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pw], device=device))
    reg = nn.SmoothL1Loss()
    optim = torch.optim.AdamW(modelo.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(optim, mode="max", factor=0.5, patience=2,
                                                       min_lr=1e-5 if red == "v2" else 0.0)
    salida = lambda o: o[0] if isinstance(o, tuple) else o
    gen = np.random.default_rng(semilla)
    mejor, sin_mejora, hist = -np.inf, 0, []
    nombre = f"semilla{semilla}_{red}"
    config = nombre
    for ep in range(1, MAX_EPOCHS + 1):
        t = time.time()
        modelo.train()
        orden = gen.permutation(len(y_tr))
        perd = []
        for a in range(0, len(orden), BATCH):
            k = np.sort(orden[a:a + BATCH])
            xb = torch.from_numpy(x_tr[k]).unsqueeze(1).to(device, non_blocking=True)
            yb = torch.from_numpy(y_tr[k]).to(device)
            optim.zero_grad(set_to_none=True)
            o = modelo(xb)
            loss = criterio(salida(o), yb)
            if red == "multitarea":
                loss = loss + LAMBDA_SBP * reg(o[1], torch.from_numpy(s_n[k]).to(device)) \
                            + LAMBDA_DBP * reg(o[2], torch.from_numpy(d_n[k]).to(device))
            loss.backward()
            if clip:
                torch.nn.utils.clip_grad_norm_(modelo.parameters(), max_norm=clip)
            optim.step()
            perd.append(loss.item())
        modelo.eval()
        with torch.no_grad():
            z = np.concatenate([salida(modelo(torch.from_numpy(x_va[a:a + 512]).unsqueeze(1).to(device))).float().cpu().numpy()
                                for a in range(0, len(x_va), 512)])
        auc = roc_auc_score(y_val, z)
        sched.step(auc)
        hist.append({"epoch": ep, "train_loss": float(np.mean(perd)), "roc_auc": auc,
                     "pr_auc": average_precision_score(y_val, z), "minutos": (time.time() - t) / 60})
        marca = ""
        if auc > mejor:
            mejor, sin_mejora, marca = auc, 0, " <- mejor"
            torch.save({"epoch": ep, "model_state_dict": modelo.state_dict(), "roc_auc": auc, "config": config},
                       os.path.join(CARPETA_MODELOS, f"{nombre}.pt"))
            np.save(os.path.join(CARPETA_RES, f"logits_val_{nombre}.npy"), z)
        else:
            sin_mejora += 1
        print(f"[{nombre}] época {ep:2d} ({(time.time() - t) / 60:.1f} min) | pérdida {np.mean(perd):.4f} | "
              f"AUC val {auc:.4f}{marca}", flush=True)
        pd.DataFrame(hist).to_csv(os.path.join(CARPETA_RES, f"historial_{nombre}.csv"), index=False)
        if sin_mejora >= PATIENCE:
            break
    print(f"[{nombre}] MEJOR AUC validación {mejor:.4f}", flush=True)
    return mejor


ruta_resumen = os.path.join(CARPETA_RES, "resumen_semillas_57.json")
resumen = json.load(open(ruta_resumen, encoding="utf-8")) if os.path.exists(ruta_resumen) else {}
for semilla in SEMILLAS:
    print(f"\n=== semilla {semilla}: {len(y_tr_all):,} segmentos de entrenamiento (pos_weight) ===", flush=True)
    resumen[str(semilla)] = {}
    for red in ("v2", "v3", "multitarea"):
        resumen[str(semilla)][red] = entrenar(semilla, red)
        json.dump(resumen, open(ruta_resumen, "w", encoding="utf-8"), indent=2)
print("\nFIN. CalFree NO fue utilizado. El modelo actual de la web no se modificó.", flush=True)
