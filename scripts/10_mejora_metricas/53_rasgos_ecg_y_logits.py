import os
import sys
import time
import h5py
import numpy as np
import torch
from scipy.signal import find_peaks

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import metricas_util as mu  # noqa: E402

# ============================================================
# PUNTO 53 - DATOS PARA LAS TÉCNICAS A, B Y C
#
# Para VALIDACIÓN y CALFREE, por segmento:
#  - sujeto, PAS y PAD (para etiquetar las ventanas por presión media)
#  - rasgos del ECG (técnica C), calculados de la MISMA señal ECG:
#    frecuencia cardíaca media (lpm), SDNN (ms), RMSSD (ms) y número de
#    picos R. Detección de picos R con scipy.signal.find_peaks sobre el
#    ECG normalizado (polaridad automática, distancia mínima 0,32 s).
#  - logits de las 3 CNN originales y de las 3 CNN RUS 50/50 (técnica B).
# No entrena nada. No modifica modelos ni resultados anteriores.
#
# Salida: resultados/5_experimentos/mejora_metricas/datos_53.npz
# ============================================================

RAIZ = mu.RAIZ
FS = 125
sys.path.insert(0, os.path.join(RAIZ, "app_web"))
from backend.modelo.arquitecturas import CNNV2, CNNV3MultiEscala, CNNMultiTarea  # noqa: E402
REDES = ("v2", "v3", "multitarea")
CLASES = {"v2": CNNV2, "v3": CNNV3MultiEscala, "multitarea": CNNMultiTarea}


def zscore(b):
    d = b.std(axis=1, keepdims=True)
    d[d < 1e-6] = 1.0
    return ((b - b.mean(axis=1, keepdims=True)) / d).astype(np.float32)


def rasgos(x):
    """HR media, SDNN, RMSSD y n.º de picos de un segmento normalizado."""
    if abs(x.min()) > abs(x.max()):
        x = -x
    alto = np.median(x) + 0.45 * (x.max() - np.median(x))
    picos, _ = find_peaks(x, height=alto, distance=int(0.32 * FS))
    rr = np.diff(picos) / FS
    rr = rr[(rr > 0.3) & (rr < 2.0)]
    if len(rr) < 3:
        return np.nan, np.nan, np.nan, len(picos)
    return 60.0 / rr.mean(), rr.std() * 1000, np.sqrt(np.mean(np.diff(rr) ** 2)) * 1000, len(picos)


def leer(ruta, indices=None):
    with h5py.File(ruta, "r") as f:
        s = f["Subset"]
        sbp = np.asarray(s["SBP"]).reshape(-1)
        dbp = np.asarray(s["DBP"]).reshape(-1)
        sig = s["Signals"]
        n = sig.shape[2]
        x = np.empty((n, 1250), dtype=np.float32)
        for a in range(0, n, 20000):
            b = min(a + 20000, n)
            x[a:b] = zscore(np.asarray(sig[:, 0, a:b], dtype=np.float32).T)
    if indices is not None:
        return x[indices], sbp[indices], dbp[indices]
    return x, sbp, dbp


t0 = time.time()
idx_val = np.load(os.path.join(mu.PROC, "indices_val.npy"))
x_val, sbp_val, dbp_val = leer(os.path.join(RAIZ, "data_train", "VitalDB_Train_Subset.mat"), idx_val)
x_cal, sbp_cal, dbp_cal = leer(os.path.join(RAIZ, "data_calfree", "VitalDB_CalFree_Test_Subset.mat"))
print(f"Señales leídas en {time.time() - t0:.0f} s | validación {len(x_val):,} | CalFree {len(x_cal):,}", flush=True)

y_val = np.load(os.path.join(mu.PROC, "etiquetas_val_140_90.npy")).astype(int)
assert np.array_equal(y_val, ((sbp_val >= 140) | (dbp_val >= 90)).astype(int))
cal36 = np.load(os.path.join(mu.RES_ENS, "probabilidades_calfree_ensemble_36.npz"))
y_cal = cal36["etiquetas"].astype(int)
assert np.array_equal(y_cal, ((sbp_cal >= 140) | (dbp_cal >= 90)).astype(int))

t0 = time.time()
r_val = np.array([rasgos(x) for x in x_val], dtype=np.float64)
r_cal = np.array([rasgos(x) for x in x_cal], dtype=np.float64)
print(f"Rasgos ECG en {time.time() - t0:.0f} s | segmentos sin rasgos: validación {np.isnan(r_val[:, 0]).mean():.1%}, "
      f"CalFree {np.isnan(r_cal[:, 0]).mean():.1%}", flush=True)
print(f"FC media validación: {np.nanmedian(r_val[:, 0]):.1f} lpm (mediana)", flush=True)

# Logits de las CNN originales (ya guardados por 35 y 36)
val35 = np.load(os.path.join(mu.RES_ENS, "predicciones_val_ensemble_35.npz"))
lo_val = np.stack([val35[f"logit_{r}"] for r in REDES], axis=1)
lo_cal = np.stack([cal36[f"logit_{r}"] for r in REDES], axis=1)

# Logits de las CNN RUS 50/50 (validación guardada por 50; CalFree se calcula aquí)
lr_val = np.stack([np.load(os.path.join(mu.RES_MEJORA, f"logits_val_rus50_{r}.npy")) for r in REDES], axis=1)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
lr_cal = []
for r in REDES:
    red = CLASES[r]().to(device)
    ck = torch.load(os.path.join(RAIZ, "modelos", "experimento_mejora_metricas", f"rus50_{r}.pt"),
                    map_location=device, weights_only=False)
    red.load_state_dict(ck["model_state_dict"])
    red.eval()
    with torch.no_grad():
        lr_cal.append(np.concatenate([red(torch.from_numpy(x_cal[a:a + 512]).unsqueeze(1).to(device)).float().cpu().numpy()
                                      for a in range(0, len(x_cal), 512)]))
lr_cal = np.stack(lr_cal, axis=1)

np.savez(os.path.join(mu.RES_MEJORA, "datos_53.npz"),
         s_val=mu.sujetos_validacion(), sbp_val=sbp_val, dbp_val=dbp_val, y_val=y_val,
         rasgos_val=r_val, logits_orig_val=lo_val, logits_rus_val=lr_val,
         s_cal=mu.sujetos_calfree(), sbp_cal=sbp_cal, dbp_cal=dbp_cal, y_cal=y_cal,
         rasgos_cal=r_cal, logits_orig_cal=lo_cal, logits_rus_cal=lr_cal)
print("Guardado datos_53.npz. No se modificó ningún modelo ni resultado anterior.")
