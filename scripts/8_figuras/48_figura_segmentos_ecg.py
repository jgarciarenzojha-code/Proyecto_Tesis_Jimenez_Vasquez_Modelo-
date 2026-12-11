import os
import h5py
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

# ============================================================
# PUNTO 48 - FIGURA: EJEMPLOS DE SEGMENTOS ECG (ENTRENAMIENTO)
#
# Muestra dos segmentos ECG reales de PulseDB-VitalDB del conjunto
# de ENTRENAMIENTO: uno positivo (PAS >= 140 o PAD >= 90) y uno
# negativo, con la señal original y la normalizada (z-score), su ID
# de sujeto, PAS, PAD y etiqueta.
#
# - Los segmentos se eligen al azar (semilla 42) entre los positivos
#   y los negativos de entrenamiento, de sujetos distintos.
# - Mismo z-score que el modelo (media 0, desviación 1; si la
#   desviación < 1e-6 se usa 1).
# - Solo lectura: no modifica datos, modelos ni resultados.
#
# Salida: figuras/paf/fig_ejemplo_segmentos_ecg.png (300 dpi)
# ============================================================

RAIZ = r"E:\Tesis_PulseDB"
RUTA_MAT = os.path.join(RAIZ, "data_train", "VitalDB_Train_Subset.mat")
SALIDA = os.path.join(RAIZ, "figuras", "paf", "fig_ejemplo_segmentos_ecg.png")
SEED = 42
FS = 125
DPI = 300
plt.rcParams.update({"font.family": "Arial", "font.size": 10})

dec = lambda x, d: f"{x:.{d}f}".replace(".", ",")

idx_train = np.load(os.path.join(RAIZ, "procesado", "indices_train.npy"))
y_train = np.load(os.path.join(RAIZ, "procesado", "etiquetas_train_140_90.npy")).astype(int)

rng = np.random.default_rng(SEED)
pos = idx_train[rng.choice(np.flatnonzero(y_train == 1))]
neg = idx_train[rng.choice(np.flatnonzero(y_train == 0))]


def texto(f, ref):
    v = np.asarray(f[ref]).reshape(-1)
    return "".join(chr(int(x)) for x in v if int(x) != 0).strip()


ejemplos = []
with h5py.File(RUTA_MAT, "r") as f:
    s = f["Subset"]
    refs = s["Subject"]
    for i in (pos, neg):
        i = int(i)
        ecg = np.asarray(s["Signals"][:, 0, i], dtype=np.float64)
        sbp = float(np.asarray(s["SBP"][0, i]))
        dbp = float(np.asarray(s["DBP"][0, i]))
        sujeto = texto(f, refs[0, i])
        etiqueta = int((sbp >= 140) or (dbp >= 90))
        ejemplos.append({"indice": i, "ecg": ecg, "sbp": sbp, "dbp": dbp, "sujeto": sujeto, "etiqueta": etiqueta})

# Controles: etiquetas iguales a las del entrenamiento y sujetos distintos.
assert ejemplos[0]["etiqueta"] == 1 and ejemplos[1]["etiqueta"] == 0
assert ejemplos[0]["sujeto"] != ejemplos[1]["sujeto"]


def zscore(x):
    d = x.std()
    return (x - x.mean()) / (d if d >= 1e-6 else 1.0)


t = np.arange(1250) / FS
fig, ejes = plt.subplots(2, 2, figsize=(12, 6.2), sharex=True)
colores = {1: "#b91c1c", 0: "#1d4ed8"}
for fila, e in enumerate(ejemplos):
    nombre = "Positivo: HTA (≥ 140/90)" if e["etiqueta"] == 1 else "Negativo: no HTA (< 140/90)"
    encabezado = (f"{nombre}  ·  Sujeto {e['sujeto']}  ·  PAS {dec(e['sbp'], 1)} mmHg  ·  "
                  f"PAD {dec(e['dbp'], 1)} mmHg  ·  Etiqueta {e['etiqueta']}")
    for col, (senal, sub) in enumerate([(e["ecg"], "Señal original"), (zscore(e["ecg"]), "Normalizada (z-score)")]):
        ax = ejes[fila, col]
        ax.plot(t, senal, color=colores[e["etiqueta"]], lw=0.8)
        ax.grid(alpha=0.25)
        ax.set_xlim(0, 10)
        ax.set_ylabel("Amplitud (escala PulseDB)" if col == 0 else "Amplitud (z-score)")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: dec(v, 1)))
        ax.set_title(sub, fontsize=9, loc="left")
        if fila == 1:
            ax.set_xlabel("Tiempo (s)")
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)}"))
    ejes[fila, 0].text(0, 1.17, encabezado, transform=ejes[fila, 0].transAxes, fontsize=10, fontweight="bold",
                       color=colores[e["etiqueta"]])
fig.subplots_adjust(left=0.07, right=0.99, top=0.88, bottom=0.09, hspace=0.62, wspace=0.16)
fig.savefig(SALIDA, dpi=DPI, bbox_inches="tight")
plt.close(fig)

for e in ejemplos:
    print(f"Etiqueta {e['etiqueta']} | sujeto {e['sujeto']} | índice {e['indice']} | "
          f"PAS {e['sbp']:.1f} | PAD {e['dbp']:.1f} | media {e['ecg'].mean():.4f} | desv. {e['ecg'].std():.4f}")
print(f"Figura guardada: {SALIDA}")
print("Solo lectura: no se modificó ningún dato, modelo ni resultado.")
