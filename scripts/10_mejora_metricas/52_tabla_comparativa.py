import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import metricas_util as mu  # noqa: E402

# ============================================================
# PUNTO 52 - TABLA COMPARATIVA FINAL DE LA MEJORA DE MÉTRICAS
#
# Reúne los resultados de los pasos 1 y 2 (punto 49) del modelo
# original y de las configuraciones RUS elegidas en validación
# (punto 51). Indica cuáles cumplen >= 60 % en las 7 métricas.
#
# Salidas:
#   resultados/5_experimentos/mejora_metricas/tabla_comparativa_52.csv
#   figuras/paf/fig_mejora_metricas_calfree_5050.png (300 dpi)
# ============================================================

dec = lambda x, d=3: f"{x:.{d}f}".replace(".", ",")
sel = json.load(open(os.path.join(mu.RES_MEJORA, "seleccion_validacion_51.json"), encoding="utf-8"))
modelos = [("original", "Modelo original")] + [(c, f"RUS {c.replace('rus', '').replace('_szg', '')}"
                                                   + (" sin zona gris" if c.endswith("_szg") else ""))
                                                  for c in sel["elegidas"].values()]
filas = []
for clave, nombre in modelos:
    ruta = os.path.join(mu.RES_MEJORA, f"pasos_1_2_{clave}.json")
    if not os.path.exists(ruta):
        continue
    r = json.load(open(ruta, encoding="utf-8"))
    for paso, etiqueta in (("paso1", "Segmento (10 s)"), ("paso2", f"Agregado ({r['paso2']['k_elegido'] * 10} s)")):
        bloque = r[paso]
        for conjunto, k5050 in (("validacion", False), ("validacion_5050", True), ("calfree", False), ("calfree_5050", True)):
            m = bloque[conjunto]
            fila = {"modelo": nombre, "analisis": etiqueta, "umbral": bloque["umbral_equilibrio"], "conjunto": conjunto}
            for n in mu.NOMBRES:
                fila[n] = m[n]["media"] if k5050 else m[n]
                if k5050:
                    fila[f"{n}_ic"] = f"{m[n]['p2_5']:.3f}–{m[n]['p97_5']:.3f}"
            fila["cumple_60"] = all(fila[n] >= 0.60 for n in mu.NOMBRES)
            filas.append(fila)

df = pd.DataFrame(filas)
df.to_csv(os.path.join(mu.RES_MEJORA, "tabla_comparativa_52.csv"), index=False, encoding="utf-8-sig")
pd.set_option("display.width", 250)
cols = ["modelo", "analisis", "conjunto"] + mu.NOMBRES + ["cumple_60"]
print(df[cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"))

# Figura: CalFree 50/50
cal = df[df.conjunto == "calfree_5050"].reset_index(drop=True)
etiquetas = ["Exactitud", "Precisión", "Sensibilidad", "Especificidad", "F1", "ROC-AUC", "AP"]
fig, ax = plt.subplots(figsize=(12, 5))
ancho = 0.8 / max(len(cal), 1)
colores = ["#94a3b8", "#1d4ed8", "#0e7490", "#6d28d9", "#be123c", "#b45309"]
for i, fila in cal.iterrows():
    x = np.arange(7) + (i - (len(cal) - 1) / 2) * ancho
    ax.bar(x, [fila[n] for n in mu.NOMBRES], width=ancho, color=colores[i % len(colores)],
           label=f"{fila['modelo']} · {fila['analisis']}")
ax.axhline(0.60, color="#111827", ls="--", lw=1.2, label="60 %")
ax.set_xticks(range(7), etiquetas)
ax.set_ylim(0, 1)
ax.set_ylabel("Valor en CalFree 50/50 (media de 100 repeticiones)")
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: dec(v, 1)))
ax.grid(axis="y", alpha=0.3)
ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, frameon=False)
fig.tight_layout()
ruta_fig = os.path.join(mu.RAIZ, "figuras", "paf", "fig_mejora_metricas_calfree_5050.png")
fig.savefig(ruta_fig, dpi=300, bbox_inches="tight")
print(f"\nFigura: {ruta_fig}")
