"""Gera a figura principal do artigo a partir de results/*.json.  Uso: python make_figure.py"""
import json, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

L = lambda t: json.load(open(f"results/{t}.json"))
def ms(R, m, sp="val"):
    a = np.array([x[sp][0] for x in R[m]]) * 100
    return a.mean(), (a.std(ddof=1) if len(a) > 1 else 0)

full = L("emb1_stats1_att1"); fr = sorted(full["fracs"], key=float)
plt.rcParams.update({"font.size": 9})
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.8), gridspec_kw={"width_ratios": [1, 1.25]})
a = ax[0]
for m, lab, c, ls in (("baseline", "Baseline (reg. logística)", "tab:red", "--"), ("net", "Rede (embeddings + atenção)", "tab:blue", "-")):
    mm = [ms(full["fracs"][k], m) for k in fr]
    a.errorbar([float(k) * 100 for k in fr], [x[0] for x in mm], yerr=[x[1] for x in mm], marker="o", capsize=3, ls=ls, color=c, label=lab)
a.axhline(50.69, color="gray", ls=":", lw=1); a.text(3, 50.78, "classe majoritária (50,7%)", fontsize=7, color="gray")
a.set_ylim(50.4, 56.3); a.set_xlabel("% do conjunto de treino"); a.set_ylabel("acurácia na validação (%)")
a.legend(fontsize=7, loc="lower right", bbox_to_anchor=(1, 0.08)); a.set_title("(a) Efeito do tamanho do treino", fontsize=9)

b = ax[1]
items = [("Baseline", full["fracs"]["1.0"], "baseline", "tab:red"), ("Rede completa", full["fracs"]["1.0"], "net", "tab:blue"),
         ("Rede sem\natenção", L("emb1_stats1_att0")["fracs"]["1.0"], "net", "tab:blue"),
         ("Rede sem\nembedding", L("emb0_stats1_att1")["fracs"]["1.0"], "net", "tab:blue"),
         ("Rede\nregularizada", L("emb1_stats1_att1_d16_wd0.001_dr0.5")["fracs"]["1.0"], "net", "tab:blue"),
         ("Baseline\nsem stats", L("emb1_stats0_att1")["fracs"]["1.0"], "baseline", "tab:red"),
         ("Rede\nsem stats", L("emb1_stats0_att1")["fracs"]["1.0"], "net", "tab:blue")]
import os
if os.path.exists("results/emb0_stats0_att1.json"):   # só tipos (sem embedding e sem stats)
    R = L("emb0_stats0_att1")["fracs"]["1.0"]; items.append(("Rede só\ntipos", R, "net", "tab:green"))
for i, (n, R, m, c) in enumerate(items):
    mu, sd = ms(R, m); b.bar(i, mu, yerr=sd, color=c, alpha=.8, capsize=3); b.text(i, mu + sd + 0.15, f"{mu:.1f}", ha="center", fontsize=7)
b.axhline(50.69, color="gray", ls=":", lw=1)
b.set_xticks(range(len(items))); b.set_xticklabels([x[0].replace("\n", " ") for x in items], fontsize=7, rotation=30, ha="right", rotation_mode="anchor"); b.set_ylim(49, 57)
b.set_ylabel("acurácia na validação (%)"); b.set_title("(b) Ablações com 100% do treino", fontsize=9)
plt.tight_layout(); plt.savefig("fig_resultados_artigo.png", dpi=220); print("fig_resultados_artigo.png salva")
