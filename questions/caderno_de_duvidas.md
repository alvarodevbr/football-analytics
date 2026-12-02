# Caderno de dúvidas sobre o artigo

Cada entrada traz o **trecho** do `article/artigo.tex` que gerou a dúvida, a **dúvida** e a **explicação**,
com os pontos do código e dos relatórios usados para respondê-la. Uma dúvida repetida é respondida a partir
daqui; código e relatórios só são consultados quando a entrada não basta ou o artigo mudou desde então.

As linhas citadas valem para a versão do `.tex` na data da entrada e podem ter mudado depois.

## Índice

| # | Seção do artigo | Assunto | Data |
|---|---|---|---|
| 1 | 4.1 Variáveis (Metodologia) | Encolhimento empírico-bayesiano das métricas de desempenho | 2026-12-02 |
| 2 | 4.3 Arquitetura do modelo (Metodologia) | Que comparação é essa: referência ingênua e os cinco algoritmos | 2026-12-02 |

---

## 1. Encolhimento empírico-bayesiano das métricas de desempenho

**Data:** 2026-12-02 · **Local:** `article/artigo.tex`, linhas 226–235 (seção Metodologia → Variáveis)

### Trecho

> Como as taxas de quem joga pouco são dominadas pelo acaso, cada métrica foi encolhida para a média do seu
> papel tático na temporada (zagueiro, lateral, volante, meia central, meia ofensivo ou ponta e centroavante),
> e não da posição ampla, por métodos empírico-bayesianos \cite{efron1975}.
> Na prática, a taxa de quem jogou poucos minutos é puxada para perto dessa média, e a de um titular quase
> não se altera.
> Para contagens, a fórmula é a do estimador gama–Poisson de \textcite{clayton1987}, na
> equação~\eqref{eq:shrink}, em que $c_i$ é a contagem do atleta, $e_i$ são seus minutos divididos por 90,
> e $\alpha$ e $\beta$, os parâmetros *a priori*, saem do método dos momentos.
> Nos percentuais, empregou-se o análogo beta–binomial.
> $$\tilde{r}_i = \frac{\alpha + c_i}{\beta + e_i}$$
> Encolhidas, as métricas tornaram-se mais estáveis: a correlação de postos entre $T-1$ e $T$ aumentou em
> 50 das 52 métricas.
> Como o encolhimento aproxima um jovem de poucos minutos e taxa alta de um titular mediano, cinco
> métricas-chave ganharam também a probabilidade *a posteriori* de a taxa verdadeira superar o terceiro
> quartil do papel tático.

### Dúvida

O que é esse encolhimento, por que ele foi feito, como a fórmula funciona e de onde saem $\alpha$ e
$\beta$? E o que é a "probabilidade *a posteriori*" das cinco métricas-chave?

### Explicação

#### 1. O problema: taxa por 90 com poucos minutos é ruído

Um centroavante que fez 1 gol em 100 minutos tem 0,90 gol/90; outro que fez 15 gols em 2.700 minutos tem
0,50 gol/90. Pela taxa crua, o primeiro é quase o dobro do segundo, mas ninguém acredita nisso: com 100
minutos, um gol a mais ou a menos muda a taxa de 0 para 0,9 ou 1,8. A taxa crua mistura duas coisas, a
habilidade verdadeira do atleta e a sorte de poucos jogos. Quanto menos minutos, maior a parte da sorte.

Se essas taxas entrassem cruas no modelo, as árvores (XGBoost, CatBoost, floresta) poderiam aprender
padrões falsos com os jogadores de 90–300 minutos, que são justamente os jovens que interessam ao
*buy-low*.

#### 2. A ideia: média ponderada entre o atleta e o grupo

O encolhimento substitui a taxa crua por uma estimativa que fica entre a taxa do próprio atleta e a média
do grupo dele (mesmo papel tático, mesma temporada). A equação do artigo pode ser reescrita assim:

$$\tilde{r}_i = \frac{\alpha + c_i}{\beta + e_i}
= \underbrace{\frac{e_i}{\beta + e_i}}_{w_i}\cdot\frac{c_i}{e_i}
+ \underbrace{\frac{\beta}{\beta + e_i}}_{1-w_i}\cdot\frac{\alpha}{\beta}$$

- $c_i / e_i$ é a taxa crua do atleta (gols por 90, por exemplo);
- $\alpha / \beta$ é a média do papel tático na temporada;
- $w_i = e_i / (\beta + e_i)$ é o peso dado ao próprio atleta, que cresce com os minutos.

Uma leitura útil: **$\beta$ funciona como um número de "jogos fictícios" jogados com a taxa média do
grupo**, e $\alpha$ como os eventos desses jogos fictícios. O atleta "empresta" $\beta$ jogos médios e os soma
aos seus. Quem tem poucos jogos fica dominado pelos fictícios; quem tem muitos, pelos próprios.

#### 3. Exemplo com os dados reais (centroavantes, 2023/24, gols/90)

Recuperando os parâmetros a partir do painel (`data/processed/train_test_lags.parquet`, colunas
`goals_p90` e `goals_p90_raw`), o ajuste é exato: $\alpha = 7{,}21$ e $\beta = 18{,}13$. A média a priori é
$7{,}21/18{,}13 = 0{,}398$ gol/90, e o grupo "empresta" cerca de 18 jogos (≈ 1.630 minutos).

| Minutos | Gols | Taxa crua | Taxa encolhida | Peso do próprio atleta $w_i$ |
|---:|---:|---:|---:|---:|
| 100 | 0 | 0,000 | 0,375 | 6% |
| 180 | 2 | 1,000 | 0,458 | 10% |
| 900 | 4 | 0,400 | 0,399 | 36% |
| 1.800 | 8 | 0,400 | 0,399 | 52% |
| 2.700 | 15 | 0,500 | 0,461 | 62% |

O jogador de 180 minutos com 2 gols cai de 1,00 para 0,46: o modelo passa a vê-lo como "acima da média,
mas sem certeza". O de 100 minutos sem gol não vira "zero gol por 90"; fica perto da média (0,375).

#### 4. De onde saem $\alpha$ e $\beta$ (método dos momentos)

Em cada grupo temporada × papel tático, usando só os atletas com pelo menos 90 minutos
(`_gamma_prior` em `src/football_analytics/features.py:236`):

1. **Média do grupo:** $\mu = \sum c / \sum e$ (total de gols do grupo dividido pelo total de jogos de 90 min).
2. **Variância observada entre os atletas:** $s^2_w$, a variância das taxas cruas ponderada pelos minutos.
3. **Tirar o ruído:** parte dessa variância é só sorte de Poisson, cerca de $\mu / \bar e$. O que sobra,
   $\tau^2 = s^2_w - \mu/\bar e$, é a variância da **habilidade verdadeira** entre os atletas.
4. **Converter em parâmetros da gama:** uma gama com média $\mu$ e variância $\tau^2$ tem
   $\alpha = \mu^2/\tau^2$ e $\beta = \mu/\tau^2$.

A consequência prática está em $\beta = \mu/\tau^2$: se os atletas do grupo são parecidos de verdade
($\tau^2$ pequeno), $\beta$ é grande e o encolhimento é forte; se diferem muito, $\beta$ é pequeno e cada um
fica perto da própria taxa. Por isso o encolhimento não é igual para todas as métricas:

| Métrica (2023/24) | Papel | $\beta$ (jogos emprestados) |
|---|---|---:|
| Passes /90 | Zagueiro | < 1 (aproximado) |
| Interceptações /90 | Zagueiro | 12,5 |
| Gols /90 | Centroavante | 18,1 |
| Cartões amarelos /90 | Volante | 40,9 |
| Assistências /90 | Ponta/meia ofensivo | 49,3 |

Passes são um evento frequente: em poucos jogos a taxa já é confiável, e quase nada muda. Assistências e
cartões são raros e muito sujeitos à sorte, e até um titular de temporada inteira é puxado para a média.

É "empírico-bayesiano" porque a distribuição *a priori* (a gama) não é escolhida pelo autor: ela é
estimada a partir dos próprios dados do grupo (Efron e Morris, 1975). Nenhum alvo ($V_{T+1}$, $V_{T+2}$)
entra nessa estimativa, então não há vazamento.

#### 5. Por que o papel tático e não a posição ampla

A média para a qual se encolhe precisa ser a de jogadores comparáveis. Na posição ampla "Defensor",
zagueiros e laterais se misturam, e um lateral com poucos minutos seria puxado para uma média de cruzamentos
que inclui zagueiros, que quase não cruzam. Com seis papéis (zagueiro, lateral, volante, meia central, meia
ofensivo/ponta, centroavante), cada atleta é puxado para a média de quem faz a mesma função. O papel vem da
posição detalhada do Transfermarkt (`tactical_role`, `src/football_analytics/sample.py:53`).

#### 6. Percentuais: o análogo beta–binomial

Para taxas de acerto (passes certos, duelos ganhos, dribles), a lógica é a mesma com outra
distribuição (`shrink_proportions`, `features.py:276`):

$$\tilde p_i = \frac{s_i + \kappa \bar p}{n_i + \kappa}$$

$s_i$ são os acertos, $n_i$ as tentativas, $\bar p$ a taxa média do grupo e $\kappa$ o número de "tentativas
fictícias" emprestadas do grupo (o papel do $\beta$). Quem tentou 5 dribles e acertou 5 não fica com 100%.

#### 7. A validação: "aumentou em 50 das 52 métricas"

Se o encolhimento tira ruído, a métrica de um atleta deveria se repetir mais de uma temporada para a
seguinte, porque a habilidade é persistente e a sorte não. O notebook 03 (célula 24, tabela
`reports/tables/03_preprocessing/tab13_estabilidade_encolhimento.csv`) pegou 10.934 pares do mesmo atleta
em $T-1$ e $T$ e comparou a correlação de Spearman (correlação de postos) na versão crua e na encolhida.

- Ganho mediano: +0,15.
- Maiores ganhos em métricas raras: % finalizações no alvo (0,20 → 0,82), % conversão (0,25 → 0,87),
  erros graves (0,19 → 0,78), assistências (0,38 → 0,87).
- Menores ganhos em métricas frequentes: passes certos (0,865 → 0,870), nota Sofascore (0,539 → 0,544).

#### 8. A probabilidade de cauda das cinco métricas-chave

O encolhimento tem um efeito colateral. Um jovem com 180 minutos e taxa alta e um titular mediano podem
terminar com a mesma taxa encolhida, e o modelo perde a informação de que o jovem *talvez* seja muito bom.
A diferença entre os dois está na **incerteza**: a estimativa do jovem é larga, a do titular é estreita.

A probabilidade de cauda guarda essa diferença. A *posteriori* de cada atleta é uma gama
$\text{Gama}(\alpha + c_i,\ \beta + e_i)$, e a variável é

$$P(\lambda_i > \lambda_{q75} \mid c_i, e_i)$$

em que $\lambda_{q75}$ é o terceiro quartil das taxas cruas do papel tático entre quem jogou ao menos
900 minutos (`tail_probability_counts`, `features.py:347`). Em palavras: a chance de a taxa verdadeira do
atleta estar entre os 25% melhores do papel dele.

As cinco métricas são xG + xA, passes para finalização, dribles certos, desarmes + interceptações
(gama–Poisson) e nota Sofascore (normal–normal); colunas `tail_*` no painel.

Exemplo ilustrativo com o mesmo grupo de gols dos centroavantes de 2023/24 ($\lambda_{q75} = 0{,}438$):

| Atleta | Taxa encolhida | Desvio-padrão a posteriori | $P(\lambda > \lambda_{q75})$ |
|---|---:|---:|---:|
| 180 min, 1 gol | 0,408 | 0,142 | 0,37 |
| 2.606 min, 12 gols | 0,408 | 0,093 | 0,35 |
| 180 min, 2 gols | 0,458 | 0,151 | 0,51 |
| 2.700 min, 15 gols | 0,461 | 0,098 | 0,57 |

A probabilidade não é um bônus fixo para jovens. Quando a média encolhida fica **abaixo** do 3º quartil, a
incerteza maior dá ao jovem mais chance de estar na cauda; quando fica **acima**, o titular, mais certo,
tem a probabilidade maior. A variável informa ao modelo o quanto se sabe sobre o atleta, coisa que a média
encolhida sozinha não informa.

#### Onde está no código

| O quê | Onde |
|---|---|
| Gama–Poisson (contagens) | `shrink_counts`, `src/football_analytics/features.py:248` |
| Parâmetros por momentos | `_gamma_prior`, `features.py:236` |
| Beta–binomial (percentuais) | `shrink_proportions`, `features.py:276` |
| Normal–normal (nota e métricas com sinal) | `shrink_means`, `features.py:319` |
| Probabilidades de cauda | `tail_probability_counts` / `tail_probability_means`, `features.py:347` e seguintes |
| Aplicação por temporada × papel | `performance_features(..., group_cols=("season", "role"))`, `features.py:446` |
| Validação de estabilidade | `notebooks/03_preprocessing.ipynb`, seção 5.1 (células 23–24) |
| Testes | `tests/test_shrinkage.py` |

#### Pontos de atenção no texto do artigo

Encontrados ao conferir o trecho com o código; nada foi alterado no artigo.

1. **"50 das 52" pode ser lido como "duas pioraram".** Na tabela, as 52 métricas melhoraram. O critério
   do notebook é ganho maior que 0,005, e as duas que ficaram de fora ganharam +0,0048 (nota Sofascore) e
   +0,0050 (passes certos). Uma redação mais exata seria "aumentou em todas as 52, em 50 delas por mais de
   0,005" ou "aumentou em todas, com ganho mediano de 0,15".
2. **"A de um titular quase não se altera" vale para métricas frequentes, não para as raras.** Com
   $\beta \approx 49$ jogos nas assistências dos pontas, um titular de 33 jogos recebe só 40% de peso na
   própria taxa. Nos gols dos centroavantes, 2.700 minutos com 0,50 gol/90 viram 0,46.
3. **O texto cita gama–Poisson e beta–binomial, mas o código usa um terceiro modelo.** A nota Sofascore, o
   saldo de gols em campo, gols − npxG e xG por finalização passam pelo encolhimento normal–normal
   ($\mu + B(x - \mu)$, com $B = \tau^2/(\tau^2 + \sigma^2/w)$), porque podem ser negativos ou não são
   contagens. O artigo não menciona esse modelo.
4. **O notebook 03 ainda fala em "posição".** O markdown da seção 5.1 e a nota da figura
   `fig07_estabilidade_encolhimento` dizem "média da posição" e "temporada × posição", mas o código
   agrupa por temporada × papel tático, como diz o artigo.
5. **Possível objeção de banca à validação.** Encolher para a média do papel nos dois anos aproxima do
   mesmo valor os atletas de poucos minutos que mantêm o papel, o que por si só já sobe a correlação de postos.
   Parte do ganho pode vir da persistência do papel, e não do sinal individual. Não foi medido quanto.

---

## 2. Que comparação é essa: referência ingênua e os cinco algoritmos

**Data:** 2026-12-02 · **Local:** `article/artigo.tex`, linha 252 (seção Metodologia → Arquitetura do modelo)

### Trecho

> A comparação inclui uma referência ingênua, que prevê para cada atleta a mediana do treino na sua
> categoria, e cinco algoritmos: mínimos quadrados ordinários, Ridge \cite{hoerl1970}, floresta aleatória
> \cite{breiman2001}, XGBoost \cite{chen2016} e CatBoost \cite{prokhorenkova2018}.

### Dúvida

Que comparação é essa? A frase abre a subseção falando de "a comparação" como se ela já tivesse sido
apresentada, e não fica claro o que está sendo comparado com o quê.

### Explicação

#### 1. É a disputa entre os modelos candidatos

"A comparação" é a **seleção de modelo**: vários algoritmos são treinados com as mesmas variáveis, nas mesmas
dobras temporais, para prever o mesmo alvo (o log-retorno $y = \ln(V_{T+k}/V_T)$). Depois mede-se quem erra
menos. Os candidatos são seis:

| Candidato | O que faz |
|---|---|
| Referência ingênua | Não usa nenhuma variável: prevê para cada atleta a mediana do log-retorno do treino na categoria dele |
| Mínimos quadrados (OLS) | Regressão linear comum |
| Ridge | Regressão linear com penalidade nos coeficientes, que segura o sobreajuste com 125 variáveis correlacionadas |
| Floresta aleatória | Média de muitas árvores de decisão independentes |
| XGBoost | Árvores em sequência (*gradient boosting*), cada uma corrigindo o erro das anteriores |
| CatBoost | Outro *gradient boosting*, com tratamento próprio de variáveis categóricas |

O resultado dessa disputa aparece na Tabela `tab:teste` (seção Resultados, linhas 324–347 do `.tex`) e, nas
dobras de desenvolvimento, em `reports/tables/04_model_training/tab04_metricas_validacao.csv`. Há ainda uma
segunda referência na tabela, "Sem variação" ($V_{T+k} = V_T$), que não é citada nesta frase.

#### 2. A referência ingênua

"Ingênua" porque ela não olha para o atleta: ignora desempenho, contrato, clube e mercado. Só pergunta em qual
das 12 categorias (faixa etária × posição) o atleta está e devolve o retorno típico daquela categoria no
treino (`MedianBaseline`, `src/football_analytics/modeling.py:303`; o agrupamento por `category` está em
`modeling.py:737`).

Medianas do log-retorno em $T+1$ no treino do teste final (2018/19 a 2023/24), convertidas em $\Delta V\%$:

| Faixa etária | Defensor | Meio-campista | Atacante |
|---|---:|---:|---:|
| 16–23 | 0,0% | 0,0% | 0,0% |
| 24–28 | −16,7% | −18,8% | −20,0% |
| 29–32 | −33,3% | −36,0% | −36,0% |
| 33+ | −37,5% | −37,5% | −37,5% |

Ou seja, a referência ingênua já "sabe" a regra de bolso do mercado: jovem mantém o valor, veterano perde. Só
com isso ela explica 14% da variância no teste de $T+1$ ($R^2 = 0{,}142$).

#### 3. Por que ela entra na comparação

Ela é a régua mínima. Se um modelo com 125 variáveis não erra menos do que "aplicar a mediana da faixa
etária", todo o aparato (FBref, Sofascore, Understat, lesões, *gap* de avaliação) não acrescenta nada além da
idade. O que os algoritmos ganham **acima** dela é o que as variáveis explicam além da categoria.

No teste final de $T+1$ (2024/25):

| Modelo | RMSE | $R^2$ |
|---|---:|---:|
| Sem variação | 0,673 | −0,028 |
| Mediana por categoria (ingênua) | 0,614 | 0,142 |
| Mínimos quadrados | 0,551 | 0,310 |
| Floresta aleatória | 0,548 | 0,317 |
| XGBoost | 0,545 | 0,324 |
| CatBoost | 0,544 | 0,328 |
| Ridge | 0,541 | 0,335 |
| *Ensemble* com interações restritas (final) | 0,540 | 0,337 |

Todos os algoritmos superam com folga a referência ingênua (o $R^2$ mais que dobra), mas ficam muito próximos
entre si. Daí a conclusão do artigo de que "o poder preditivo depende mais das variáveis do que do algoritmo",
e o empate estatístico entre Ridge e árvores no conjunto de confiança de modelos.

#### 4. Como "melhor" é decidido

Não basta olhar quem tem a menor RMSE. A frase seguinte do artigo explica que o modelo principal (a média de
CatBoost, XGBoost e Ridge) foi **fixado antes** de qualquer teste, e que uma alternativa só o substitui se
reduzir o erro de validação com diferença significativa depois da correção de Holm (teste de Diebold–Mariano
com erro-padrão agrupado por jogador e por clube × temporada). A comparação serve, então, para duas coisas:

1. mostrar que os modelos superam as referências (ingênua e sem variação);
2. verificar se algum algoritmo ou arquitetura alternativa é melhor que o *ensemble* padrão a ponto de
   substituí-lo.

#### Onde está no código

| O quê | Onde |
|---|---|
| Referência ingênua | `MedianBaseline`, `src/football_analytics/modeling.py:303` |
| Registro dos modelos candidatos | dicionário de `ModelSpec`, `modeling.py:440` e arredores |
| Métricas de validação | `reports/tables/04_model_training/tab04_metricas_validacao.csv` |
| Métricas do teste final | `reports/tables/04_model_training/tab05_metricas_teste_final.csv` |
| Conjunto de confiança de modelos | `reports/tables/04_model_training/tab06b_conjunto_confianca_modelos.csv` |
| Treinamento e comparação | `notebooks/04_model_training.ipynb` |

#### Pontos de atenção no texto do artigo

1. **"A comparação" não tem antecedente.** A subseção abre com o artigo definido, como se a comparação já
   tivesse sido anunciada. Uma redação mais clara diria o objeto e o critério logo de início, por exemplo:
   "Para escolher o algoritmo, compararam-se, nas mesmas dobras de validação, uma referência ingênua, que
   prevê para cada atleta a mediana do log-retorno do treino na sua categoria, e cinco algoritmos: ...".
2. **"Mediana do treino" de quê?** Fica implícito que é a mediana do alvo (log-retorno). Vale dizer.
3. **A segunda referência, "Sem variação", aparece na Tabela `tab:teste` e nos Resultados** ("Em relação a
   supor que o valor não muda, a RMSE cai 20% e 27%"), mas não é apresentada na Metodologia.

#### Sugestão de redação (pedida em 2026-12-02; o `.tex` não foi alterado)

Problemas do trecho atual: "a comparação" sem antecedente, "mediana do treino" sem dizer de qual variável,
a referência "Sem variação" ausente da Metodologia e nenhuma menção ao motivo de haver uma referência.

**Versão recomendada** (cerca de uma linha a mais que a atual):

```latex
Cinco algoritmos foram comparados nas mesmas dobras e com o mesmo vetor de variáveis: mínimos quadrados ordinários, Ridge \cite{hoerl1970}, floresta aleatória \cite{breiman2001}, XGBoost \cite{chen2016} e CatBoost \cite{prokhorenkova2018}.
Serviram de régua duas referências que dispensam as variáveis: supor que o valor não muda ($V_{T+k} = V_T$) e prever, para cada atleta, a mediana do log-retorno do treino na sua categoria, que já incorpora a perda típica de valor com a idade.
As variáveis só dizem algo além da idade e da posição se o algoritmo errar menos que essa mediana.
```

**Versão curta** (mesma extensão da atual, para quando a página estiver no limite):

```latex
Para escolher o algoritmo, compararam-se nas mesmas dobras mínimos quadrados ordinários, Ridge \cite{hoerl1970}, floresta aleatória \cite{breiman2001}, XGBoost \cite{chen2016} e CatBoost \cite{prokhorenkova2018}, além de duas referências sem variáveis explicativas: a ausência de variação ($V_{T+k} = V_T$) e a mediana do log-retorno do treino na categoria do atleta.
```

As duas mantêm a frase seguinte do artigo ("O modelo principal, escolhido antes de qualquer teste, é um
*ensemble*...") sem alteração. Com "Sem variação" apresentada aqui, a frase dos Resultados "Em relação a
supor que o valor não muda, a RMSE cai 20% e 27%" passa a ter antecedente na Metodologia.
