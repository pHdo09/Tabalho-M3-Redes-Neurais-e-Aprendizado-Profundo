"""
Diagnóstico do baseline (usa só treino e validação; o teste NÃO é tocado).
  python diagnostico.py
Requer m2_baseline.py na mesma pasta.
"""
import json
import numpy as np
import requests
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, roc_auc_score, log_loss
import m2_baseline as m2

dex = requests.get(f"{m2.STATIC}/pokedex.json", headers=m2.HDR, timeout=60).json()
tc = m2.get_typechart(); types = [t.capitalize() for t in tc]
recs = sorted((json.loads(l) for l in m2.RAW.open()), key=lambda r: r["t"])

X, y, rt = [], [], []
for r in recs:
    A = [m2.lookup(n, dex) for n in r["p1"]]; B = [m2.lookup(n, dex) for n in r["p2"]]
    if None in A or None in B:
        continue
    X.append(m2.feats(A, B, tc, types)); y.append(r["y"]); rt.append(r["rating"] or 0)
X, y, rt = np.array(X), np.array(y), np.array(rt)
n = len(y); i1, i2 = int(.70 * n), int(.85 * n)
print(f"batalhas: {n} | p1 vence: {y.mean():.3f} | com rating: {(rt > 0).mean():.2f} | rating médio: {rt[rt > 0].mean():.0f}")
print(f"treino {i1} | val {i2 - i1} | (teste {n - i2} não usado)\n")

print("Sinal de cada feature no TREINO (correlação com o resultado; acerto se prever pelo sinal):")
for j, nome in enumerate(m2.FEAT_NAMES):
    c = np.corrcoef(X[:i1, j], y[:i1])[0, 1]
    ac = ((X[:i1, j] > 0) == y[:i1]).mean() if nome not in ("soma_BST",) else float("nan")
    print(f"  {nome:15s} corr={c:+.3f}  acerto_pelo_sinal={ac:.3f}")

sc = StandardScaler().fit(X[:i1])
Xtr, Xva = sc.transform(X[:i1]), sc.transform(X[i1:i2])
lr = LogisticRegression(max_iter=1000).fit(Xtr, y[:i1])
p = lr.predict_proba(Xva)[:, 1]
print("\nRegressão logística EXATA (referência, sem SGD):")
print(f"  acc_val={accuracy_score(y[i1:i2], p > .5):.4f}  auc_val={roc_auc_score(y[i1:i2], p):.4f}  "
      f"logloss_val={log_loss(y[i1:i2], p):.4f}  (chute 50/50 = 0.6931)")
print("  coeficientes:", dict(zip(m2.FEAT_NAMES, np.round(lr.coef_[0], 3))))
maj = max(y[i1:i2].mean(), 1 - y[i1:i2].mean())
print(f"  classe majoritária na val: {maj:.4f}")
