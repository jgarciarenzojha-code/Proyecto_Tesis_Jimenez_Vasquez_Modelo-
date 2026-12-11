import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import metricas_util as mu  # noqa: E402

# ============================================================
# PUNTO 55 - TÉCNICA A CORREGIDA: AGREGACIÓN SIN USAR LA ETIQUETA
#
# Ventanas: k segmentos AL AZAR del mismo sujeto (permutación con
# semilla 42 dentro de cada sujeto, bloques sin solapamiento; el
# sobrante se descarta). "todos" = una ventana con todos los segmentos
# del sujeto. NO se mira la etiqueta para formar la ventana.
# Etiqueta de la ventana: PAS media >= 140 o PAD media >= 90.
# Probabilidad de la ventana: promedio de las probabilidades.
#
# Para cada técnica (original, B, C, B+C):
#  - k ∈ {1 (segmento), 10, 20, 30, todos}; se elige en VALIDACIÓN el k
#    con mayor ROC-AUC entre los que tienen >= 100 ventanas positivas.
#  - Umbral de equilibrio (sensibilidad ≈ especificidad) en validación.
#  - La técnica final se elige por el ROC-AUC de VALIDACIÓN.
#  - CalFree (original y 50/50 con 100 repeticiones) se evalúa al final.
#
# Salidas: resultados/5_experimentos/mejora_metricas/tabla_agregacion_55.csv
#          figuras/paf/fig_agregacion_sin_etiqueta_calfree_5050.png
# ============================================================

d = np.load(os.path.join(mu.RES_MEJORA, "datos_53.npz"), allow_pickle=True)
s_val, sbp_val, dbp_val = d["s_val"], d["sbp_val"], d["dbp_val"]
s_cal, sbp_cal, dbp_cal = d["s_cal"], d["sbp_cal"], d["dbp_cal"]
TECNICAS = {"A_original": "Original (CNN-Ensemble)", "B_ensemble_ampliado": "B · Ensemble ampliado",
            "C_rasgos_ecg_lr": "C · Rasgos ECG (LR)", "C_rasgos_ecg_gb": "C · Rasgos ECG (GB)",
            "BC_logits_y_rasgos_gb": "B+C (GB)"}
KS = [1, 10, 20, 30, "todos"]
MIN_POS = 100


def ventanas(sujeto, sbp, dbp, p, k):
    vy, vp = [], []
    for s_ in dict.fromkeys(sujeto):
        idx = np.flatnonzero(sujeto == s_)
        idx = np.random.default_rng(42).permutation(idx)
        bloques = [idx] if k == "todos" else [idx[a:a + k] for a in range(0, len(idx) - k + 1, k)]
        for b in bloques:
            vy.append(int(sbp[b].mean() >= 140 or dbp[b].mean() >= 90))
            vp.append(p[b].mean())
    return np.array(vy), np.array(vp)


filas, detalle = [], {}
for clave, nombre in TECNICAS.items():
    pr = np.load(os.path.join(mu.RES_MEJORA, f"probs_{clave if clave != 'A_original' else 'A_original'}.npz"))
    p_val, p_cal = pr["p_val"], pr["p_cal"]
    cand = {}
    for k in KS:
        vy, vp = ventanas(s_val, sbp_val, dbp_val, p_val, k)
        cand[str(k)] = {"auc_val": float(roc_auc_score(vy, vp)) if 0 < vy.sum() < len(vy) else float("nan"),
                        "ventanas": int(len(vy)), "positivas": int(vy.sum())}
    validos = [k for k in KS if cand[str(k)]["positivas"] >= MIN_POS]
    k = max(validos, key=lambda c: cand[str(c)]["auc_val"])
    vy_v, vp_v = ventanas(s_val, sbp_val, dbp_val, p_val, k)
    vy_c, vp_c = ventanas(s_cal, sbp_cal, dbp_cal, p_cal, k)
    u = mu.umbral_equilibrio(vy_v, vp_v)
    res = {"candidatos_validacion": cand, "k": k, "umbral": u,
           "ventanas_calfree": int(len(vy_c)), "positivas_calfree": int(vy_c.sum()),
           "validacion": mu.metricas(vy_v, vp_v, u), "calfree": mu.metricas(vy_c, vp_c, u),
           "calfree_5050": mu.evaluar_5050(vy_c, vp_c, u)}
    detalle[clave] = res
    print(f"\n{nombre}")
    for kk in KS:
        c = cand[str(kk)]
        print(f"   k = {str(kk):>5}: AUC val {c['auc_val']:.4f} | ventanas {c['ventanas']:,} (positivas {c['positivas']:,})"
              + ("" if c["positivas"] >= MIN_POS else "  [< 100 positivas: no elegible]"))
    print(f"   Elegido en validación: k = {k} · umbral {u:.4f} · CalFree {len(vy_c):,} ventanas ({vy_c.sum():,} positivas)")
    for conj, m, es5050 in (("Validación", res["validacion"], False), ("CalFree original", res["calfree"], False),
                            ("CalFree 50/50", res["calfree_5050"], True)):
        vals = {n: (m[n]["media"] if es5050 else m[n]) for n in mu.NOMBRES}
        print(f"   {conj:<17} " + " | ".join(f"{n[:5]} {vals[n]:.3f}" for n in mu.NOMBRES))
        filas.append({"tecnica": nombre, "k": k, "umbral": u, "conjunto": conj,
                      "auc_val_elegido": cand[str(k)]["auc_val"], **vals,
                      "todas_>=60": all(v >= 0.60 for v in vals.values()),
                      "todas_>=70": all(v >= 0.70 for v in vals.values())})

df = pd.DataFrame(filas)
mejor = max(detalle, key=lambda c: detalle[c]["candidatos_validacion"][str(detalle[c]["k"])]["auc_val"])
print(f"\nTÉCNICA ELEGIDA SOLO CON VALIDACIÓN (mayor AUC agregado): {TECNICAS[mejor]} con k = {detalle[mejor]['k']}")
df["elegida_en_validacion"] = df.tecnica == TECNICAS[mejor]
df.to_csv(os.path.join(mu.RES_MEJORA, "tabla_agregacion_55.csv"), index=False, encoding="utf-8-sig")
json.dump({"elegida": mejor, "detalle": detalle}, open(os.path.join(mu.RES_MEJORA, "agregacion_55.json"), "w",
          encoding="utf-8"), indent=2, ensure_ascii=False, default=float)

# Figura CalFree 50/50
dec = lambda x, n=1: f"{x:.{n}f}".replace(".", ",")
cal = df[df.conjunto == "CalFree 50/50"].reset_index(drop=True)
et = ["Exactitud", "Precisión", "Sensibilidad", "Especificidad", "F1", "ROC-AUC", "AP"]
fig, ax = plt.subplots(figsize=(12, 5))
w = 0.8 / len(cal)
col = ["#1d4ed8", "#0e7490", "#6d28d9", "#be123c", "#b45309"]
for i, f_ in cal.iterrows():
    ax.bar(np.arange(7) + (i - (len(cal) - 1) / 2) * w, [f_[n] for n in mu.NOMBRES], width=w, color=col[i % 5],
           label=f"{f_['tecnica']} · {'segmento' if f_['k'] == 1 else ('paciente completo' if f_['k'] == 'todos' else str(f_['k'] * 10) + ' s')}")
for y_, est in ((0.6, "--"), (0.7, ":")):
    ax.axhline(y_, color="#111827", ls=est, lw=1.1, label=f"{int(y_ * 100)} %")
ax.set_xticks(range(7), et)
ax.set_ylim(0, 1)
ax.set_ylabel("CalFree 50/50 (media de 100 repeticiones)")
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: dec(v)))
ax.grid(axis="y", alpha=0.3)
ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, frameon=False)
fig.tight_layout()
ruta = os.path.join(mu.RAIZ, "figuras", "paf", "fig_agregacion_sin_etiqueta_calfree_5050.png")
fig.savefig(ruta, dpi=300, bbox_inches="tight")
print(f"Figura: {ruta}")
