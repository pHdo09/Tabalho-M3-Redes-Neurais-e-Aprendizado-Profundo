\# Hipótese e critério de empate



Fonte: Proposta M1, entregue em 22/10/2026 (itens 4, 5 e 7). Este arquivo

apenas a reproduz, para ficar junto ao código. Registrado em 15/11/2026.



\## Hipótese (M1, item 4)

A rede, com embeddings de espécie e tipos e agregação por atenção (Deep Sets),

captura sinergias não lineares (cobertura de tipos, fraquezas compensadas,

papéis ofensivos e defensivos) que um número agregado como a "vantagem média"

de tipo não representa.



\## Condições comparadas (M1, item 5)

(a) tamanhos de treino de 10%, 25%, 50% e 100%;

(b) teste em outro formato ou geração;

(c) com e sem as estatísticas-base como entrada.

Cinco sementes por condição, um fator por vez, teste consultado só ao final.



\## Critério de empate (M1, item 7)

Métrica principal: acurácia, com AUC de apoio. Se a rede superar o baseline

por menos que o desvio-padrão entre sementes (e por menos de 1 p.p.), a

resposta é negativa: "a sinergia de tipos já é capturada por atributos simples".



\## Desvios em relação ao M1 (registrados honestamente)

\- Condição (b) não foi executada (falta de tempo).

\- Baseline do M3 = regressão logística exata (determinística), em vez de SGD.

\- Foram acrescentadas ablações (sem embedding, sem atenção) e uma variante

&#x20; regularizada (d=16, wd=1e-3, dropout 0,5).

