# Sinergia de tipos em batalhas de Pokémon: uma rede com embeddings supera atributos simples?

Trabalho 2 — Redes Neurais e Aprendizado Profundo (EMA9824).
Autores: Pedro Henrique Ito Rocha e Felipe Tatsuyuki Matsuo.

## O que o projeto faz
Prevê o vencedor de uma batalha competitiva de Pokémon (Gen 9 OU, Pokémon Showdown) olhando só os dois
times de 6 Pokémon revelados antes da luta. Compara:

- **Baseline:** regressão logística sobre 5 atributos calculados à mão (vantagem média de tipo, fraquezas
  compartilhadas, diferença e soma das estatísticas-base, diferença de velocidade).
- **Rede:** embeddings de espécie + tipos + estatísticas, atenção cruzada entre os times e agregação por média
  (Deep Sets), com saída antissimétrica.

**Resposta:** a rede não supera o baseline. A regra de decisão foi fixada antes das medições (`hipotese.md`).

## Resultados principais
| Conjunto | Baseline | Rede (5 sementes) |
|---|---|---|
| Teste Gen 9 OU (1.672 batalhas, consultado uma vez) | 53,3% (AUC 0,551) | 53,1 ± 0,8% (AUC 0,545) |
| gen9ubers (4.004 batalhas, sem retreinar) | 55,7% (AUC 0,596) | 54,0 ± 2,1% (AUC 0,551) |

Dados: 11.141 batalhas de Gen 9 OU, divisão cronológica 70/15/15 (7.798 / 1.671 / 1.672).

## Ambiente
Python 3.13, PyTorch 2.15 (CPU), scikit-learn 1.9.1. Tudo foi executado em CPU
(AMD Ryzen 7 5800X, 32 GB de RAM, Windows 11).

```
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Reproduzir a figura principal (sem retreinar)
Os resultados já estão em `results/`:
```
python make_figure.py           # gera fig_resultados_artigo.png
```

## Reproduzir tudo (do zero)
Sementes 0 a 4 (5 execuções por condição). Os dados não estão no repositório: o script os baixa da fonte
pública (replay.pokemonshowdown.com), com pausas entre as requisições.

```
python m2_baseline.py collect --n 5000      # repetir em dias diferentes: acumula em data/battles.jsonl
python m2_baseline.py run --seeds 5 --epochs 100 --eta0 0.001    # baseline e curva de treino (M2)
python diagnostico.py                       # sinal de cada atributo e regressão logística exata
python m3_deepsets.py prep                  # monta data/dataset.npz

python m3_deepsets.py exp --fracs 0.1 0.25 0.5 1.0 --seeds 5          # (a) tamanho do treino
python m3_deepsets.py exp --fracs 1.0 --seeds 5 --no-stats            # (c) sem estatísticas-base
python m3_deepsets.py exp --fracs 1.0 --seeds 5 --no-stats --no-emb   # só tipos
python m3_deepsets.py exp --fracs 1.0 --seeds 5 --no-emb              # sem embedding
python m3_deepsets.py exp --fracs 1.0 --seeds 5 --no-att              # sem atenção
python m3_deepsets.py exp --fracs 1.0 --seeds 5 --d 16 --wd 1e-3 --drop 0.5   # variante regularizada

python m3_deepsets.py exp --fracs 1.0 --seeds 5 --final    # TESTE: uma única vez (cria data/TEST_USED.lock)

# (b) outro formato, sem retreinar
python m2_baseline.py collect --n 4000 --format gen9ubers --out data/battles_gen9ubers.jsonl
python eval_extra.py --data data/battles_gen9ubers.jsonl --name gen9ubers
python eval_extra.py --data data/battles_gen9ubers.jsonl --name gen9ubers_sememb --ckpt emb0_stats1_att1 --no-emb   # exploratório

python m3_deepsets.py plot
python make_figure.py
```

## Estrutura
```
m2_baseline.py     coleta de replays, baseline e curva de treino
m3_deepsets.py     preparo dos dados, rede, ablações, bootstrap pareado e teste final
eval_extra.py      avaliação em outro formato, sem retreinar
diagnostico.py     diagnóstico do baseline (usa só treino e validação)
make_figure.py     figura principal do artigo
hipotese.md        hipótese e critério de empate (registrados antes das medições)
results/           resultados em JSON
data/              (não versionado) replays e arrays intermediários
checkpoints/       (não versionado) pesos da rede
```

## Dados, licença e ética
- Fonte: replays públicos do Pokémon Showdown (https://replay.pokemonshowdown.com), obtidos pela interface pública,
  com pausas entre as requisições e uso acadêmico e não comercial.
- Não há nomes de usuário nos arquivos gerados, e os replays **não são redistribuídos** neste repositório.
- Licença e termos de uso: [PREENCHER: resultado da leitura dos termos do Showdown].

## Observações importantes
- **A coleta não é exatamente reprodutível:** a busca do site devolve os replays mais recentes (cerca de 5.000 por consulta),
  então uma nova coleta traz outras batalhas. Os resultados do artigo estão em `results/`.
- A divisão é por data; o teste é consultado uma única vez, e o `TEST_USED.lock` impede uma segunda consulta.
- Os valores do baseline no M3 vêm da regressão logística exata (determinística); o SGD foi usado só para desenhar a curva do M2.

## Contribuições
- Pedro Henrique Ito Rocha: [PREENCHER]
- Felipe Tatsuyuki Matsuo: [PREENCHER]
