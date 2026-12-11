"""
Funciones comunes de la carpeta 10_mejora_metricas.

- Las 7 métricas: exactitud, precisión, sensibilidad, especificidad, F1,
  ROC-AUC y AP (precisión promedio).
- Umbral de equilibrio: donde sensibilidad y especificidad son más
  parecidas (se elige SOLO en validación).
- Evaluación 50/50: todos los positivos + la misma cantidad de negativos
  al azar, 100 repeticiones (semillas 42 a 141); promedio e intervalo
  2,5–97,5 %.
- Agregación: promedio de la probabilidad de k segmentos del mismo sujeto
  y con la misma etiqueta (ver ventanas()).
"""

import os
import h5py
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, confusion_matrix

RAIZ = r"E:\Tesis_PulseDB"
PROC = os.path.join(RAIZ, "procesado")
RES_ENS = os.path.join(RAIZ, "resultados", "4_cnn_ensemble")
RES_MEJORA = os.path.join(RAIZ, "resultados", "5_experimentos", "mejora_metricas")
os.makedirs(RES_MEJORA, exist_ok=True)

SEMILLAS_5050 = range(42, 142)          # 100 repeticiones
NOMBRES = ["exactitud", "precision", "sensibilidad", "especificidad", "f1", "roc_auc", "ap"]


def metricas(y, p, umbral):
    y = np.asarray(y).astype(int)
    pred = (p >= umbral).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if tp + fn else 0.0
    espe = tn / (tn + fp) if tn + fp else 0.0
    prec = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * prec * sens / (prec + sens) if prec + sens else 0.0
    return {"exactitud": (tp + tn) / len(y), "precision": prec, "sensibilidad": sens, "especificidad": espe,
            "f1": f1, "roc_auc": roc_auc_score(y, p), "ap": average_precision_score(y, p),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def umbral_equilibrio(y, p):
    """Umbral donde |sensibilidad - especificidad| es mínimo (curva ROC)."""
    fpr, tpr, thr = roc_curve(y, p)
    i = int(np.argmin(np.abs(tpr - (1 - fpr))))
    return float(thr[i])


def evaluar_5050(y, p, umbral):
    """Promedio e intervalo 2,5–97,5 % de las 7 métricas en 100 muestras 50/50."""
    y = np.asarray(y).astype(int)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    filas = []
    for s in SEMILLAS_5050:
        rng = np.random.default_rng(s)
        idx = np.concatenate([pos, rng.choice(neg, len(pos), replace=False)])
        filas.append(metricas(y[idx], p[idx], umbral))
    out = {}
    for m in NOMBRES:
        v = np.array([f[m] for f in filas])
        out[m] = {"media": float(v.mean()), "p2_5": float(np.percentile(v, 2.5)), "p97_5": float(np.percentile(v, 97.5))}
    out["n_positivos"] = int(len(pos))
    return out


def ventanas(sujeto, y, p, k):
    """
    Promedia k segmentos del mismo sujeto y con la misma etiqueta.

    En PulseDB los segmentos de cada sujeto NO están guardados en orden
    temporal (están mezclados al azar), así que "consecutivos" en el
    archivo no significa consecutivos en el tiempo. Se agrupan los
    segmentos de cada sujeto por etiqueta, en el orden del archivo, en
    bloques de k sin solapamiento (el sobrante se descarta). Emula k
    segmentos registrados mientras el paciente estaba en el mismo estado
    de presión.
    """
    sujeto = np.asarray(sujeto)
    y = np.asarray(y).astype(int)
    vy, vp, vs = [], [], []
    for s_ in dict.fromkeys(sujeto):              # sujetos en orden de aparición
        idx_s = np.flatnonzero(sujeto == s_)
        for etiqueta in (0, 1):
            idx = idx_s[y[idx_s] == etiqueta]
            for a in range(0, len(idx) - k + 1, k):
                bloque = idx[a:a + k]
                vy.append(etiqueta)
                vp.append(p[bloque].mean())
                vs.append(s_)
    return np.array(vs), np.array(vy), np.array(vp)


def _texto(f, ref):
    v = np.asarray(f[ref]).reshape(-1)
    return "".join(chr(int(x)) for x in v if int(x) != 0).strip()


def sujetos_calfree():
    """Sujeto de cada segmento de CalFree (bloques contiguos; búsqueda binaria + verificación)."""
    with h5py.File(os.path.join(RAIZ, "data_calfree", "VitalDB_CalFree_Test_Subset.mat"), "r") as f:
        refs = np.asarray(f["Subset"]["Subject"]).reshape(-1)
        n = len(refs)
        cache = {}

        def suj(i):
            if i not in cache:
                cache[i] = _texto(f, refs[i])
            return cache[i]

        out = np.empty(n, dtype=object)
        i = 0
        while i < n:
            actual, paso, hi = suj(i), 1, i + 1
            while hi < n and suj(hi) == actual:
                paso *= 2
                hi = i + paso
            hi = min(hi, n)
            lo = i + paso // 2 if paso > 1 else i
            while hi - lo > 1:
                medio = (lo + hi) // 2
                if suj(medio) == actual:
                    lo = medio
                else:
                    hi = medio
            out[i:hi] = actual
            i = hi
        muestra = np.random.default_rng(42).choice(n, 2000, replace=False)
        assert all(_texto(f, refs[k]) == out[k] for k in muestra)
    return out.astype(str)


def sujetos_validacion():
    idx = np.load(os.path.join(PROC, "indices_val.npy"))
    return np.load(os.path.join(PROC, "demografia_32.npz"), allow_pickle=True)["sujeto"][idx].astype(str)


def sigmoide(z):
    return 1 / (1 + np.exp(-np.asarray(z, dtype=np.float64)))
