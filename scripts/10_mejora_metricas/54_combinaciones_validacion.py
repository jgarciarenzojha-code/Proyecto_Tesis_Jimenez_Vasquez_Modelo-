import os
import sys
import json
import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import metricas_util as mu  # noqa: E402

# ============================================================
# PUNTO 54 - TÉCNICAS B Y C (COMBINACIONES APRENDIDAS EN VALIDACIÓN)
#
# B  · Ensemble ampliado: regresión logística sobre los logits de las
#      3 CNN originales + 3 CNN RUS 50/50.
# C  · Rasgos del ECG: logit del ensemble original + FC media, SDNN,
#      RMSSD y n.º de picos R (regresión logística y gradient boosting).
# B+C· Los 6 logits + los rasgos del ECG (gradient boosting).
#
# Los modelos combinadores se ajustan SOLO con validación:
#  - predicción de validación "fuera de pliegue" con 5 pliegues por
#    sujeto (GroupKFold): cada segmento se predice con un modelo que no
#    vio a su sujeto → sirve para elegir umbral, k y técnica.
#  - para CalFree se ajusta con toda la validación y se aplica una vez.
# Solo datos del ECG (sin edad, sexo ni IMC).
#
# Salida: resultados/5_experimentos/mejora_metricas/probs_<tecnica>.npz
# ============================================================

d = np.load(os.path.join(mu.RES_MEJORA, "datos_53.npz"), allow_pickle=True)
y_val, s_val, y_cal = d["y_val"], d["s_val"], d["y_cal"]
lo_v, lo_c = d["logits_orig_val"], d["logits_orig_cal"]
lr_v, lr_c = d["logits_rus_val"], d["logits_rus_cal"]
ens_v = lo_v.mean(axis=1, keepdims=True)
ens_c = lo_c.mean(axis=1, keepdims=True)
rv, rc = d["rasgos_val"], d["rasgos_cal"]

tecnicas = {
    "B_ensemble_ampliado": (np.hstack([lo_v, lr_v]), np.hstack([lo_c, lr_c]), "lr"),
    "C_rasgos_ecg_lr": (np.hstack([ens_v, rv]), np.hstack([ens_c, rc]), "lr"),
    "C_rasgos_ecg_gb": (np.hstack([ens_v, rv]), np.hstack([ens_c, rc]), "gb"),
    "BC_logits_y_rasgos_gb": (np.hstack([lo_v, lr_v, rv]), np.hstack([lo_c, lr_c, rc]), "gb"),
}


def nuevo(tipo):
    if tipo == "lr":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=2000))
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                          l2_regularization=1.0, random_state=42)


resumen = {"original": float(roc_auc_score(y_val, mu.sigmoide(ens_v.ravel())))}
np.savez(os.path.join(mu.RES_MEJORA, "probs_A_original.npz"),
         p_val=mu.sigmoide(ens_v.ravel()), p_cal=mu.sigmoide(ens_c.ravel()), y_cal=y_cal)
print("=" * 78 + "\nPUNTO 54 - COMBINACIONES (AUC de validación fuera de pliegue)\n" + "=" * 78)
print(f"  Original (referencia): AUC validación {resumen['original']:.4f}")

for nombre, (Xv, Xc, tipo) in tecnicas.items():
    oof = np.zeros(len(y_val))
    for tr, te in GroupKFold(n_splits=5).split(Xv, y_val, groups=s_val):
        m = nuevo(tipo).fit(Xv[tr], y_val[tr])
        oof[te] = m.predict_proba(Xv[te])[:, 1]
    final = nuevo(tipo).fit(Xv, y_val)
    p_cal = final.predict_proba(Xc)[:, 1]
    resumen[nombre] = float(roc_auc_score(y_val, oof))
    np.savez(os.path.join(mu.RES_MEJORA, f"probs_{nombre}.npz"), p_val=oof, p_cal=p_cal, y_cal=y_cal)
    print(f"  {nombre:<24} AUC validación (fuera de pliegue) {resumen[nombre]:.4f}", flush=True)

json.dump(resumen, open(os.path.join(mu.RES_MEJORA, "combinaciones_54.json"), "w", encoding="utf-8"), indent=2)
print("CalFree no se usó para ajustar nada; sus probabilidades quedan guardadas para la evaluación final.")
