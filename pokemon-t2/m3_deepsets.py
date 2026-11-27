"""
M3 - Rede (embeddings + Deep Sets + atenção cruzada) vs. baseline, nas MESMAS condições.
Requer m2_baseline.py na mesma pasta e: pip install torch

  python m3_deepsets.py prep
  python m3_deepsets.py exp --fracs 0.1 0.25 0.5 1.0 --seeds 5                 # rede completa
  python m3_deepsets.py exp --fracs 1.0 --seeds 5 --no-stats                   # ablação: sem stats-base
  python m3_deepsets.py exp --fracs 1.0 --seeds 5 --no-emb                     # ablação: sem embedding de espécie
  python m3_deepsets.py exp --fracs 1.0 --seeds 5 --no-att                     # ablação: sem atenção cruzada
  python m3_deepsets.py plot
  python m3_deepsets.py exp --fracs 1.0 --seeds 5 --final                      # TESTE: roda UMA vez (cria lock)

Um fator por vez: cada ablação muda apenas uma flag em relação à rede completa.
"""
import argparse, json, time, copy, pathlib
import numpy as np
import torch, torch.nn as nn
import requests
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, roc_auc_score, log_loss
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import m2_baseline as m2

DATA, RES, CK = m2.DATA, pathlib.Path("results"), pathlib.Path("checkpoints")
RES.mkdir(exist_ok=True); CK.mkdir(exist_ok=True)
STATS = ["hp", "atk", "def", "spa", "spd", "spe"]
LOCK = DATA / "TEST_USED.lock"


# ------------------------------------------------------------ dados
def key_of(name, dex):
    return m2.lookup_key(name, dex)


def prep():
    dex = requests.get(f"{m2.STATIC}/pokedex.json", headers=m2.HDR, timeout=60).json()
    tc = m2.get_typechart()
    types = [t.capitalize() for t in tc]
    vocab = {k: i for i, k in enumerate(sorted(dex))}
    recs = sorted((json.loads(l) for l in m2.RAW.open()), key=lambda r: r["t"])  # divisão por data

    def mon_num(e):
        return [float(t in e["types"]) for t in types] + [e["baseStats"][s] / 100 for s in STATS]

    IA, IB, NA, NB, XH, Y = [], [], [], [], [], []
    for r in recs:
        ka = [key_of(n, dex) for n in r["p1"]]; kb = [key_of(n, dex) for n in r["p2"]]
        if None in ka or None in kb:
            continue
        A = [dex[k] for k in ka]; B = [dex[k] for k in kb]
        IA.append([vocab[k] for k in ka]); IB.append([vocab[k] for k in kb])
        NA.append([mon_num(e) for e in A]); NB.append([mon_num(e) for e in B])
        XH.append(m2.feats(A, B, tc, types)); Y.append(r["y"])
    np.savez(DATA / "dataset.npz", IA=np.array(IA), IB=np.array(IB), NA=np.array(NA, dtype=np.float32),
             NB=np.array(NB, dtype=np.float32), XH=np.array(XH), Y=np.array(Y), n_species=len(vocab),
             n_types=len(types))
    print("batalhas no dataset:", len(Y))


# ------------------------------------------------------------ modelo
class Net(nn.Module):
    def __init__(s, n_species, n_num, d=64, use_emb=True, use_att=True, drop=0.2):
        super().__init__()
        s.use_emb, s.use_att = use_emb, use_att
        s.emb = nn.Embedding(n_species, 16)
        s.phi = nn.Sequential(nn.Linear(n_num + (16 if use_emb else 0), d), nn.ReLU(), nn.Linear(d, d), nn.ReLU())
        s.att = nn.MultiheadAttention(d, 4, batch_first=True)
        s.g = nn.Sequential(nn.Linear(4 * d, d), nn.ReLU(), nn.Dropout(drop), nn.Linear(d, 1))

    def enc(s, idx, num):
        return s.phi(torch.cat([s.emb(idx), num], -1) if s.use_emb else num)

    def score(s, hA, hB):
        if s.use_att:
            a, _ = s.att(hA, hB, hB); b, _ = s.att(hB, hA, hA)   # cada time "olha" o adversário
        else:
            a, b = hA, hB
        rA = torch.cat([hA.mean(1), a.mean(1)], -1)               # agregação permutation-invariant
        rB = torch.cat([hB.mean(1), b.mean(1)], -1)
        return s.g(torch.cat([rA, rB], -1)).squeeze(-1)

    def forward(s, iA, nA, iB, nB):
        hA, hB = s.enc(iA, nA), s.enc(iB, nB)
        return s.score(hA, hB) - s.score(hB, hA)                  # antissimétrico: trocar os times inverte o logit


@torch.no_grad()
def predict(model, D, idx, dev):
    model.eval(); out = []
    for k in range(0, len(idx), 2048):
        b = idx[k:k + 2048]
        out.append(torch.sigmoid(model(*[t[b].to(dev) for t in D])).cpu())
    return torch.cat(out).numpy()


def train_net(D, y, n_species, tr, va, te, seed, a, dev, ckpt):
    torch.manual_seed(seed)
    model = Net(n_species, D[1].shape[-1], d=a.d, use_emb=not a.no_emb, use_att=not a.no_att, drop=a.drop).to(dev)
    opt = torch.optim.Adam(model.parameters(), 1e-3, weight_decay=a.wd)
    lossf, yt = nn.BCEWithLogitsLoss(), torch.as_tensor(y, dtype=torch.float32)
    best, best_state, wait, hist = 1e9, None, 0, []
    tr_t, va_t = torch.as_tensor(tr), torch.as_tensor(va)
    for ep in range(a.epochs):
        model.train(); perm = tr_t[torch.randperm(len(tr_t))]; tl = 0
        for k in range(0, len(perm), 256):
            b = perm[k:k + 256]
            opt.zero_grad()
            l = lossf(model(*[t[b].to(dev) for t in D]), yt[b].to(dev)); l.backward(); opt.step()
            tl += l.item() * len(b)
        vl = log_loss(y[va], predict(model, D, va_t, dev))
        hist.append((tl / len(tr), vl))
        if vl < best - 1e-4:                                      # parada antecipada + melhor estado
            best, wait, best_state = vl, 0, copy.deepcopy(model.state_dict())
            torch.save(best_state, ckpt)                          # checkpoint em disco
        else:
            wait += 1
            if wait >= a.patience:
                break
    model.load_state_dict(best_state)
    out = {"hist": hist, "probs": {}}
    for name, idx in [("val", va)] + ([("test", te)] if te is not None else []):
        p = predict(model, D, torch.as_tensor(idx), dev)
        out[name] = (accuracy_score(y[idx], p > .5), roc_auc_score(y[idx], p)); out["probs"][name] = p
    return out


def train_baseline(XH, y, tr, va, te, seed, cols, epochs=50):
    sc = StandardScaler().fit(XH[tr][:, cols])
    f = lambda i: sc.transform(XH[i][:, cols])
    # baseline = regressão logística exata (o método simples bem otimizado; não depende de passo de SGD)
    clf = LogisticRegression(max_iter=1000).fit(f(tr), y[tr])
    out = {"probs": {}}
    for name, idx in [("val", va)] + ([("test", te)] if te is not None else []):
        pr = clf.predict_proba(f(idx))[:, 1]
        out[name] = (accuracy_score(y[idx], pr > .5), roc_auc_score(y[idx], pr)); out["probs"][name] = pr
    return out


# ------------------------------------------------------------ bootstrap pareado
def boot(ys, Pn, Pb, B=2000, seed=0):
    """IC 95% da diferença rede - baseline, reamostrando as BATALHAS (as mesmas para os dois modelos).
    Acurácia: média sobre as sementes. AUC: probabilidades médias entre sementes."""
    Pn, Pb = np.array(Pn), np.array(Pb)                       # (sementes, n)
    n = len(ys); idx = np.random.RandomState(seed).randint(0, n, (B, n))
    d = ((Pn > .5) == ys).mean(0) - ((Pb > .5) == ys).mean(0)
    acc = d[idx].mean(1) * 100
    pn, pb = Pn.mean(0), Pb.mean(0)
    auc = np.array([roc_auc_score(ys[i], pn[i]) - roc_auc_score(ys[i], pb[i]) for i in idx[:500]])
    q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return {"acc_diff_pp": float(d.mean() * 100), "acc_ci95_pp": q(acc),
            "auc_diff": float(roc_auc_score(ys, pn) - roc_auc_score(ys, pb)), "auc_ci95": q(auc)}


# ------------------------------------------------------------ experimento
def exp(a):
    if a.final and LOCK.exists():
        raise SystemExit("O teste já foi consultado (data/TEST_USED.lock). Ele só pode ser usado uma vez.")
    z = np.load(DATA / "dataset.npz")
    y, n = z["Y"], len(z["Y"]); i1, i2 = int(.70 * n), int(.85 * n)
    tr_all, va, te = np.arange(i1), np.arange(i1, i2), np.arange(i2, n)
    te = te if a.final else None                                   # sem --final o teste não é tocado
    NA, NB = torch.tensor(z["NA"]), torch.tensor(z["NB"])
    if a.no_stats:
        NA, NB = NA.clone(), NB.clone(); NA[..., z["n_types"]:] = 0; NB[..., z["n_types"]:] = 0
    D = (torch.as_tensor(z["IA"]), NA, torch.as_tensor(z["IB"]), NB)
    cols = [0, 1] if a.no_stats else [0, 1, 2, 3, 4]               # baseline usa as mesmas informações
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tag = f"emb{int(not a.no_emb)}_stats{int(not a.no_stats)}_att{int(not a.no_att)}" + (f"_d{a.d}_wd{a.wd:g}_dr{a.drop:g}" if (a.d, a.wd, a.drop) != (64, 1e-5, 0.2) else "") + ("_FINAL" if a.final else "")
    res = {"tag": tag, "device": dev, "n": int(n), "fracs": {}}
    for frac in a.fracs:
        R = {"baseline": [], "net": [], "time_net_s": []}
        sp = "test" if a.final else "val"; PB, PN = [], []
        for s in range(a.seeds):
            rng = np.random.RandomState(s)
            tr = np.sort(rng.choice(tr_all, int(frac * len(tr_all)), replace=False))   # mesmo subconjunto p/ os dois
            rb = train_baseline(z["XH"], y, tr, va, te, s, cols); PB.append(rb.pop("probs")[sp]); R["baseline"].append(rb)
            t0 = time.perf_counter()
            rn = train_net(D, y, int(z["n_species"]), tr, va, te, s, a, dev, CK / f"{tag}_f{frac}_s{s}.pt")
            PN.append(rn.pop("probs")[sp]); R["net"].append(rn)
            R["time_net_s"].append(time.perf_counter() - t0)
            print(f"[{tag}] frac={frac} seed={s} base={R['baseline'][-1][sp][0]:.4f} net={R['net'][-1][sp][0]:.4f}")
        ys = y[te] if a.final else y[va]
        R["boot"] = boot(ys, PN, PB)
        np.savez(RES / f"{tag}_f{frac}_probs.npz", y=ys, net=np.array(PN), base=np.array(PB))
        b = R["boot"]
        print(f"[{tag}] frac={frac} dif acc (rede-baseline) = {b['acc_diff_pp']:+.2f} p.p. IC95% {b['acc_ci95_pp'][0]:+.2f} a {b['acc_ci95_pp'][1]:+.2f} | "
              f"dif AUC = {b['auc_diff']:+.4f} IC95% {b['auc_ci95'][0]:+.4f} a {b['auc_ci95'][1]:+.4f}")
        res["fracs"][str(frac)] = R
        json.dump(res, open(RES / f"{tag}.json", "w"), default=float)  # salva a cada fração
    if a.final:
        LOCK.write_text("teste consultado")
    sp = "test" if a.final else "val"
    for fr, R in res["fracs"].items():
        for m in ("baseline", "net"):
            acc = [r[sp][0] for r in R[m]]
            print(f"frac {fr:>5} {m:9} acc {np.mean(acc):.4f} ± {np.std(acc, ddof=1) if len(acc) > 1 else 0:.4f}")


def plot():
    plt.figure(figsize=(5, 3.4))
    for f in sorted(RES.glob("*.json")):
        r = json.load(open(f))
        if r["tag"].endswith("FINAL"):
            continue
        fr = sorted(r["fracs"], key=float)
        for m, ls in (("baseline", "--"), ("net", "-")):
            acc = [[x["val"][0] for x in r["fracs"][k][m]] for k in fr]
            if m == "baseline" and r["tag"] not in ("emb1_stats1_att1", "emb1_stats0_att1"):
                continue
            plt.errorbar([float(k) * 100 for k in fr], [np.mean(a) * 100 for a in acc],
                         yerr=[np.std(a, ddof=1) * 100 for a in acc], ls=ls, marker="o", capsize=3,
                         label=f"{m} ({r['tag']})" if m == "net" else ("baseline" if "stats1" in r["tag"] else "baseline (sem stats)"))
    plt.xlabel("% do treino"); plt.ylabel("acurácia na validação (%)"); plt.legend(fontsize=6)
    plt.tight_layout(); plt.savefig("fig_resultados.png", dpi=200); print("fig_resultados.png salva")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prep"); sub.add_parser("plot")
    e = sub.add_parser("exp")
    e.add_argument("--fracs", type=float, nargs="+", default=[1.0]); e.add_argument("--seeds", type=int, default=5)
    e.add_argument("--epochs", type=int, default=60); e.add_argument("--patience", type=int, default=6)
    e.add_argument("--no-stats", action="store_true"); e.add_argument("--no-emb", action="store_true")
    e.add_argument("--d", type=int, default=64); e.add_argument("--wd", type=float, default=1e-5)
    e.add_argument("--drop", type=float, default=0.2)
    e.add_argument("--no-att", action="store_true"); e.add_argument("--final", action="store_true")
    a = ap.parse_args()
    {"prep": prep, "plot": plot}.get(a.cmd, lambda: exp(a))()
