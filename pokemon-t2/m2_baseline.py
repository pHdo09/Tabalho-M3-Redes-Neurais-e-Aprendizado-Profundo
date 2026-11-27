"""
M2 - Baseline (regressão logística sobre atributos de sinergia de tipos)
Pokémon Showdown, formato gen9ou.

Uso:
  pip install requests numpy scikit-learn matplotlib
  python m2_baseline.py collect --n 5000 --min-rating 1500   # coleta (retomável)
  python m2_baseline.py run --seeds 5 --epochs 50            # treina, mede, gera figura

IMPORTANTE: o conjunto de teste (últimos 15%) NÃO é usado neste arquivo.
Ele só deve ser consultado uma vez, no M3.
"""
import argparse, json, re, time, pathlib
import numpy as np
import requests
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import log_loss, accuracy_score, roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FORMAT = "gen9ou"
DATA = pathlib.Path("data"); DATA.mkdir(exist_ok=True)
RAW = DATA / "battles.jsonl"
BASE = "https://replay.pokemonshowdown.com"
STATIC = "https://play.pokemonshowdown.com/data"
HDR = {"User-Agent": "student-project-EMA9824 (academic use)"}
MULT = {0: 1.0, 1: 2.0, 2: 0.5, 3: 0.0}

# Tabela de tipos (Gen 6+): atacante -> (super efetivo, pouco efetivo, imune)
_CHART = {
    "Normal": ([], ["Rock", "Steel"], ["Ghost"]),
    "Fire": (["Grass", "Ice", "Bug", "Steel"], ["Fire", "Water", "Rock", "Dragon"], []),
    "Water": (["Fire", "Ground", "Rock"], ["Water", "Grass", "Dragon"], []),
    "Electric": (["Water", "Flying"], ["Electric", "Grass", "Dragon"], ["Ground"]),
    "Grass": (["Water", "Ground", "Rock"], ["Fire", "Grass", "Poison", "Flying", "Bug", "Dragon", "Steel"], []),
    "Ice": (["Grass", "Ground", "Flying", "Dragon"], ["Fire", "Water", "Ice", "Steel"], []),
    "Fighting": (["Normal", "Ice", "Rock", "Dark", "Steel"], ["Poison", "Flying", "Psychic", "Bug", "Fairy"], ["Ghost"]),
    "Poison": (["Grass", "Fairy"], ["Poison", "Ground", "Rock", "Ghost"], ["Steel"]),
    "Ground": (["Fire", "Electric", "Poison", "Rock", "Steel"], ["Grass", "Bug"], ["Flying"]),
    "Flying": (["Grass", "Fighting", "Bug"], ["Electric", "Rock", "Steel"], []),
    "Psychic": (["Fighting", "Poison"], ["Psychic", "Steel"], ["Dark"]),
    "Bug": (["Grass", "Psychic", "Dark"], ["Fire", "Fighting", "Poison", "Flying", "Ghost", "Steel", "Fairy"], []),
    "Rock": (["Fire", "Ice", "Flying", "Bug"], ["Fighting", "Ground", "Steel"], []),
    "Ghost": (["Psychic", "Ghost"], ["Dark"], ["Normal"]),
    "Dragon": (["Dragon"], ["Steel"], ["Fairy"]),
    "Dark": (["Psychic", "Ghost"], ["Fighting", "Dark", "Fairy"], []),
    "Steel": (["Ice", "Rock", "Fairy"], ["Fire", "Water", "Electric", "Steel"], []),
    "Fairy": (["Fighting", "Dragon", "Dark"], ["Fire", "Poison", "Steel"], []),
}


def get_typechart():
    """Devolve tc[tipo_defensor_minúsculo]['damageTaken'][tipo_atacante] -> código 0/1/2/3."""
    tc = {d.lower(): {"damageTaken": {a: 0 for a in _CHART}} for d in _CHART}
    for att, (se, nve, imm) in _CHART.items():
        for d in se:
            tc[d.lower()]["damageTaken"][att] = 1
        for d in nve:
            tc[d.lower()]["damageTaken"][att] = 2
        for d in imm:
            tc[d.lower()]["damageTaken"][att] = 3
    return tc


# ---------------------------------------------------------------- coleta
def parse(j):
    teams = {"p1": [], "p2": []}
    winner = None
    for line in j.get("log", "").split("\n"):
        if line.startswith("|poke|"):
            _, _, side, det = line.split("|")[:4]
            teams[side].append(det.split(",")[0])
        elif line.startswith("|win|"):
            winner = line.split("|")[2]
    players = j.get("players") or []
    if len(teams["p1"]) != 6 or len(teams["p2"]) != 6 or winner not in players:
        return None
    return {"id": j["id"], "t": j.get("uploadtime", 0), "rating": j.get("rating"),
            "p1": teams["p1"], "p2": teams["p2"], "y": int(winner == players[0])}


def collect(n_target, min_rating, fmt=None, out=None, exclude=None):
    """fmt: formato (padrão gen9ou); out: arquivo de saída; exclude: arquivo .jsonl cujos ids devem ser ignorados."""
    fmt = fmt or FORMAT
    raw = pathlib.Path(out) if out else RAW
    seen = set()
    if raw.exists():
        seen = {json.loads(l)["id"] for l in raw.open()}
    skip = {json.loads(l)["id"] for l in open(exclude)} if exclude else set()
    got = len(seen)
    with raw.open("a") as f:
        # O servidor pagina por 'page' (50 por página) e devolve vazio após a página 100
        for pg in range(1, 101):
            if got >= n_target:
                break
            r = requests.get(f"{BASE}/search.json", params={"format": fmt, "page": pg},
                             headers=HDR, timeout=30)
            r.raise_for_status()
            items = r.json()
            if not items:
                break
            time.sleep(0.5)
            for it in items:
                if it["id"] in seen or it["id"] in skip or got >= n_target:
                    continue
                if min_rating and (it.get("rating") or 0) < min_rating:
                    continue
                try:
                    j = requests.get(f"{BASE}/{it['id']}.json", headers=HDR, timeout=30).json()
                except Exception as e:
                    print("falha", it["id"], e); continue
                rec = parse(j)
                if rec:
                    f.write(json.dumps(rec) + "\n"); f.flush()
                    seen.add(rec["id"]); got += 1
                    if got % 100 == 0:
                        print(f"{got}/{n_target} batalhas")
                time.sleep(0.15)  # não sobrecarregar o servidor
    print("total em disco:", got)


# ---------------------------------------------------------------- features
def pid(name):
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _ok(e):
    return isinstance(e, dict) and "types" in e and "baseStats" in e


def lookup_key(name, dex):
    """Chave do dex com tipos e stats; tenta a forma, a espécie base e o campo baseSpecies."""
    for k in (pid(name), pid(name.split("-")[0])):
        e = dex.get(k)
        if _ok(e):
            return k
        if isinstance(e, dict):
            kb = pid(e.get("baseSpecies", ""))
            if _ok(dex.get(kb)):
                return kb
    return None


def lookup(name, dex):
    k = lookup_key(name, dex)
    return dex[k] if k else None


def eff(att, mon, tc):
    m = 1.0
    for t in mon["types"]:
        m *= MULT[tc[t.lower()]["damageTaken"][att]]
    return m


def advantage(A, B, tc):
    """Média, sobre os pares (a, d), do melhor multiplicador STAB de a contra d."""
    return float(np.mean([max(eff(t, d, tc) for t in a["types"]) for a in A for d in B]))


def shared_weak(T, tc, types):
    """Para cada tipo de ataque, quantos membros além do primeiro são fracos a ele."""
    return sum(max(0, sum(eff(t, m, tc) > 1 for m in T) - 1) for t in types)


def feats(A, B, tc, types):
    bst = lambda T: sum(sum(m["baseStats"].values()) for m in T)
    spe = lambda T: np.mean([m["baseStats"]["spe"] for m in T])
    return [advantage(A, B, tc) - advantage(B, A, tc),          # vantagem média de tipo (p1 - p2)
            shared_weak(A, tc, types) - shared_weak(B, tc, types),  # fraquezas compartilhadas
            (bst(A) - bst(B)) / 6,                              # diferença de stats-base
            (bst(A) + bst(B)) / 12,                             # soma de stats-base
            spe(A) - spe(B)]                                    # diferença de velocidade média


FEAT_NAMES = ["vantagem_tipo", "fraquezas_comp", "dif_BST", "soma_BST", "dif_veloc"]


# ---------------------------------------------------------------- treino
def run(seeds, epochs, eta0=0.01):
    t_all = time.perf_counter()
    dex = requests.get(f"{STATIC}/pokedex.json", headers=HDR, timeout=60).json()
    tc = get_typechart()
    types = [t.capitalize() for t in tc]

    recs = sorted((json.loads(l) for l in RAW.open()), key=lambda r: r["t"])  # divisão por data
    X, y, skipped, missing = [], [], 0, {}
    for r in recs:
        A = [lookup(n, dex) for n in r["p1"]]; B = [lookup(n, dex) for n in r["p2"]]
        if None in A or None in B:
            skipped += 1
            for n, e in zip(r["p1"] + r["p2"], A + B):
                if e is None:
                    missing[n] = missing.get(n, 0) + 1
            continue
        X.append(feats(A, B, tc, types)); y.append(r["y"])
    if missing:
        print("nomes sem tipos/stats no pokedex (top 10):", sorted(missing.items(), key=lambda kv: -kv[1])[:10])
    if not y:
        k0 = pid(recs[0]["p1"][0]); e0 = dex.get(k0)
        raise SystemExit(f"Nenhuma batalha utilizável. Exemplo '{k0}' -> {type(e0).__name__} "
                         f"com chaves {list(e0)[:15] if isinstance(e0, dict) else e0}")
    X, y = np.array(X), np.array(y)
    n = len(y); i1, i2 = int(.70 * n), int(.85 * n)
    Xtr, ytr, Xva, yva = X[:i1], y[:i1], X[i1:i2], y[i1:i2]   # X[i2:] = teste, NÃO usado
    sc = StandardScaler().fit(Xtr)
    Xtr, Xva = sc.transform(Xtr), sc.transform(Xva)
    print(f"batalhas usadas: {n} (descartadas: {skipped}) | treino {len(ytr)} val {len(yva)}")

    maj = max(ytr.mean(), 1 - ytr.mean())
    print(f"classe majoritária (acc. na val): {max(yva.mean(), 1 - yva.mean()):.4f}")

    L_tr, L_va, accs, aucs, times = [], [], [], [], []
    for s in range(seeds):
        rng = np.random.RandomState(s)
        clf = SGDClassifier(loss="log_loss", alpha=1e-4, learning_rate="constant",
                            eta0=eta0, random_state=s)
        tr, va = [], []
        t0 = time.perf_counter()
        for ep in range(epochs):
            p = rng.permutation(len(ytr))
            clf.partial_fit(Xtr[p], ytr[p], classes=[0, 1])
            tr.append(log_loss(ytr, clf.predict_proba(Xtr)))
            va.append(log_loss(yva, clf.predict_proba(Xva)))
        times.append(time.perf_counter() - t0)
        L_tr.append(tr); L_va.append(va)
        accs.append(accuracy_score(yva, clf.predict(Xva)))
        aucs.append(roc_auc_score(yva, clf.predict_proba(Xva)[:, 1]))
        print(f"semente {s}: acc_val={accs[-1]:.4f} auc_val={aucs[-1]:.4f} tempo={times[-1]:.2f}s")

    summary = {"n_batalhas": n, "acc_val_media": float(np.mean(accs)), "acc_val_std": float(np.std(accs, ddof=1)) if seeds > 1 else 0.0,
               "auc_val_media": float(np.mean(aucs)), "auc_val_std": float(np.std(aucs, ddof=1)) if seeds > 1 else 0.0,
               "tempo_treino_por_semente_s": float(np.mean(times)),
               "tempo_total_s": time.perf_counter() - t_all, "sementes": seeds, "epocas": epochs}
    # referência: solução exata da regressão logística (sem SGD)
    from sklearn.linear_model import LogisticRegression
    pe = LogisticRegression(max_iter=1000).fit(Xtr, ytr).predict_proba(Xva)[:, 1]
    summary.update({"eta0": eta0, "exata_acc_val": float(accuracy_score(yva, pe > .5)),
                    "exata_auc_val": float(roc_auc_score(yva, pe)), "exata_logloss_val": float(log_loss(yva, pe)),
                    "maioritaria_acc_val": float(max(yva.mean(), 1 - yva.mean()))})
    print(json.dumps(summary, indent=2))
    json.dump(summary, open(DATA / "m2_resultado.json", "w"), indent=2)

    # figura: curva de treino e validação (média ± desvio entre sementes)
    L_tr, L_va = np.array(L_tr), np.array(L_va)
    ep = np.arange(1, epochs + 1)
    plt.figure(figsize=(5, 3.4))
    for L, lab in [(L_tr, "treino"), (L_va, "validação")]:
        plt.plot(ep, L.mean(0), label=lab)
        plt.fill_between(ep, L.mean(0) - L.std(0), L.mean(0) + L.std(0), alpha=.25)
    plt.xlabel("época"); plt.ylabel("perda (log-loss)")
    plt.title(f"Baseline: regressão logística ({seeds} sementes)")
    plt.legend(); plt.tight_layout(); plt.savefig("fig_m2_curva.png", dpi=200)
    print("figura salva em fig_m2_curva.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect"); c.add_argument("--n", type=int, default=5000); c.add_argument("--min-rating", type=int, default=0)
    c.add_argument("--format", default=None); c.add_argument("--out", default=None); c.add_argument("--exclude", default=None)
    r = sub.add_parser("run"); r.add_argument("--seeds", type=int, default=5); r.add_argument("--epochs", type=int, default=50); r.add_argument("--eta0", type=float, default=0.01)
    a = ap.parse_args()
    collect(a.n, a.min_rating, a.format, a.out, a.exclude) if a.cmd == "collect" else run(a.seeds, a.epochs, a.eta0)
