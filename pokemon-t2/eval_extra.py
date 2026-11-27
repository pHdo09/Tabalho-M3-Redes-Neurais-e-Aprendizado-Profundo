"""
Avaliação em dados NOVOS (outro formato/geração, ou replays posteriores), sem retreinar.
Usa os pesos já treinados da rede completa (checkpoints/emb1_stats1_att1_FINAL_f1.0_s*.pt)
e refaz o baseline (determinístico) no treino original.

  python m2_baseline.py collect --n 4000 --format gen9ubers --out data/battles_gen9ubers.jsonl
  python eval_extra.py --data data/battles_gen9ubers.jsonl --name gen9ubers

Cada conjunto novo é consultado UMA vez, como o teste. Nunca misture esses replays em data/battles.jsonl.
"""
import argparse, json
import numpy as np, requests, torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, roc_auc_score
import m2_baseline as m2
import m3_deepsets as m3

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--name", required=True)
ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("--ckpt", default="emb1_stats1_att1_FINAL", help="prefixo dos checkpoints (padrão: rede completa do teste final)")
ap.add_argument("--no-emb", action="store_true"); ap.add_argument("--no-att", action="store_true")
a = ap.parse_args()

dex = requests.get(f"{m2.STATIC}/pokedex.json", headers=m2.HDR, timeout=60).json()
tc = m2.get_typechart(); types = [t.capitalize() for t in tc]
vocab = {k: i for i, k in enumerate(sorted(dex))}
z = np.load(m2.DATA / "dataset.npz")
assert len(vocab) == int(z["n_species"]) and len(types) == int(z["n_types"]), \
    "O pokedex mudou desde o 'prep'; os índices de espécie não batem com os checkpoints."

mon_num = lambda e: [float(t in e["types"]) for t in types] + [e["baseStats"][s] / 100 for s in m3.STATS]
IA, IB, NA, NB, XH, Y, skipped = [], [], [], [], [], [], 0
for r in map(json.loads, open(a.data)):
    ka = [m3.key_of(n, dex) for n in r["p1"]]; kb = [m3.key_of(n, dex) for n in r["p2"]]
    if None in ka or None in kb:
        skipped += 1; continue
    A = [dex[k] for k in ka]; B = [dex[k] for k in kb]
    IA.append([vocab[k] for k in ka]); IB.append([vocab[k] for k in kb])
    NA.append([mon_num(e) for e in A]); NB.append([mon_num(e) for e in B])
    XH.append(m2.feats(A, B, tc, types)); Y.append(r["y"])
IA, IB, XH, Y = np.array(IA), np.array(IB), np.array(XH), np.array(Y)
NA, NB = np.array(NA, dtype=np.float32), np.array(NB, dtype=np.float32)
print(f"{a.name}: {len(Y)} batalhas usadas ({skipped} descartadas por espécie desconhecida) | p1 vence {Y.mean():.3f}")

# baseline: mesmo treino original (70% mais antigo do gen9ou)
y0 = z["Y"]; tr = np.arange(int(.70 * len(y0)))
sc = StandardScaler().fit(z["XH"][tr])
lr = LogisticRegression(max_iter=1000).fit(sc.transform(z["XH"][tr]), y0[tr])
pb = lr.predict_proba(sc.transform(XH))[:, 1]

# rede: pesos do FINAL, 5 sementes
D = (torch.as_tensor(IA), torch.as_tensor(NA), torch.as_tensor(IB), torch.as_tensor(NB))
idx = torch.arange(len(Y)); PN = []
for s in range(a.seeds):
    model = m3.Net(int(z["n_species"]), NA.shape[-1], d=64, use_emb=not a.no_emb, use_att=not a.no_att, drop=0.2)
    model.load_state_dict(torch.load(m3.CK / f"{a.ckpt}_f1.0_s{s}.pt", map_location="cpu"))
    PN.append(m3.predict(model, D, idx, "cpu"))
PB = [pb] * a.seeds

accn = np.array([accuracy_score(Y, p > .5) for p in PN]) * 100
aucn = np.array([roc_auc_score(Y, p) for p in PN])
accb, aucb = accuracy_score(Y, pb > .5) * 100, roc_auc_score(Y, pb)
maj = max(Y.mean(), 1 - Y.mean()) * 100
b = m3.boot(Y, PN, PB)
print(f"classe majoritária: {maj:.2f}%")
print(f"baseline: acc {accb:.2f}%  auc {aucb:.4f}")
print(f"rede    : acc {accn.mean():.2f} ± {accn.std(ddof=1):.2f}%  auc {aucn.mean():.4f} ± {aucn.std(ddof=1):.4f}")
print(f"dif acc (rede-baseline) = {b['acc_diff_pp']:+.2f} p.p. IC95% {b['acc_ci95_pp'][0]:+.2f} a {b['acc_ci95_pp'][1]:+.2f} | "
      f"dif AUC = {b['auc_diff']:+.4f} IC95% {b['auc_ci95'][0]:+.4f} a {b['auc_ci95'][1]:+.4f}")
json.dump({"name": a.name, "n": int(len(Y)), "skipped": skipped, "majority_acc": maj, "baseline": [accb, aucb],
           "net_acc": accn.tolist(), "net_auc": aucn.tolist(), "boot": b},
          open(m3.RES / f"extra_{a.name}.json", "w"), indent=2)
