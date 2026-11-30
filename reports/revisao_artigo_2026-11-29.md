# Revisão do artigo — modificações sugeridas (29/11/2026)

Revisão de `article/artigo.tex` no estado de 29/11/2026: *commit* `4713181` mais as edições ainda não
versionadas (título, notas dos autores e Resumo reescrito). **Nenhuma modificação foi aplicada.** Cada
item traz a linha do `.tex`, o trecho atual, a proposta em LaTeX, pronta para colar, e o motivo. Os números
das linhas valem para o arquivo nesse estado e mudam à medida que os itens forem aplicados; aplique de
baixo para cima ou localize pelo trecho.

Os números citados como evidência foram conferidos no próprio artigo, em `reports/02`, `04`, `05` e `06`
e no notebook 05. Os itens da seção 4 dependem de fontes que não estão no repositório e precisam ser
conferidos pelos autores.

**Prioridade:** **A**, erro ou contradição que um avaliador aponta; **B**, imprecisão ou termo sem
definição; **C**, estilo, opcional.

| Item | Linha | Assunto | Prioridade |
|---|---|---|---|
| [R1](#r1-resumo-correções-sem-mudar-o-conteúdo) | 23–30 | Resumo: erros de grafia, termo e lógica | A |
| [R2](#r2-resumo-versão-com-até-250-palavras) | 20–31 | Resumo com 280 palavras (limite de 250) | A |
| [R3](#r3-abstract-alinhado-ao-resumo-corrigido) | 36–38 | Abstract: 5.007 atletas antes das exclusões | A |
| [X1](#x1-extensão-do-corpo) | — | Corpo com cerca de 21,3 páginas (limite de 20) | A |
| [C1](#c1-acesso-aos-alvos-do-teste) | 258 | "Sem acesso aos alvos" contradiz o teste semi-independente | A |
| [C2](#c2-h5-e-a-expectativa-sem-autor) | 431 | Resultado apresentado como contrário à expectativa, mas confirma a H5 | A |
| [C3](#c3-ridge-sem-o-primeiro-estágio) | 364 | "O Ridge passa a superá-las" só vale em $T+1$ | A |
| [L1](#l1-erros-de-língua-no-corpo) | 54, 516, 537 | Erros de língua e de termo | A |
| [C4](#c4-escolha-do-alvo-sem-resultado) | 279 | Regra do alvo sem o resultado | B |
| [C5](#c5-valorização-significativa) | 318 | Termo definido e nunca usado | B |
| [C6](#c6-estratégias-da-tabela-3-sem-definição) | 466 | Estratégias da Tabela 3 sem definição | B |
| [C7](#c7-lista-prospectiva) | 524 | "Lista prospectiva" sem definição | B |
| [C8](#c8-r²-típico-dos-modelos-de-nível) | 58 | "0,8 típicos" sem fonte | B |
| [C9](#c9-frases-ambíguas-na-regra-de-compra) | 487, 488, 493 | Frases ambíguas na regra de compra | B |
| [V1–V6](#4-verificações-de-fonte) | vários | Afirmações a conferir na fonte | B |
| [E1–E5](#5-estilo-opcional) | vários | Estilo | C |

---

## 1. Resumo e Abstract

### R1. Resumo: correções sem mudar o conteúdo

Trechos atuais (linhas 23–30) e problemas:

| Trecho atual | Problema | Correção |
|---|---|---|
| "Os dados **são obtidos**" | Tempo verbal: o resto do Resumo está no pretérito | "Os dados **foram obtidos**" |
| "fontes **abertas como** FBref, Sofascore, Understat e Transfermarkt" | Transfermarkt e Sofascore não são dados abertos (têm termos de uso), e a seção "Disponibilidade" já diz "fontes públicas". "Como" indica lista incompleta, mas as fontes são exatamente essas quatro | "**quatro fontes públicas**, FBref, Sofascore, Understat e Transfermarkt" |
| "Ao todo, dados de 5.007 atletas foram obtidos [...]. Ficaram de fora os 10% mais caros" | **Erro de lógica:** 5.007 é a amostra *depois* dos cortes (Tabela 1: 7.188 atletas nos registros brutos). Na ordem atual, o leitor entende que os 10% saíram dos 5.007 | Mover os 5.007 para depois das exclusões |
| "cujo preço é um *outlier* **e exclui** os atletas" | O sujeito de "exclui" vira "preço" | "cujo preço é um *outlier*; **o corte exclui** os atletas" |
| "janela**s** expandida**s**" | O corpo usa "janela expandida" (seções 2.3, 5 e 6.2) | "janela expandida" |
| "para a validação, **mostrando que** o modelo explicou" | O desenho da validação não "mostra" o resultado. Some também a informação de que o número é do teste | Separar: "[...] para a validação. **No teste**, o modelo explicou" |
| "34% da **variação** do log-retorno" | O $R^2$ mede a fração da **variância**, e o próprio corpo diz "variância" (seção 8.1). "Variação" muda o sentido | "34% da **variância** do log-retorno" |
| "a **perfomance** em campo" | Grafia (*performance*). O artigo inteiro usa "desempenho" | "**o desempenho** em campo" |
| "contribuiu com **potencial preditivo** ao Transfermarkt" | O termo da H1, da seção 8.2 e da conclusão é "poder preditivo"; "contribuiu com [...] ao" é regência estranha | "**agregou poder preditivo** ao Transfermarkt" |
| "por **categoriam** não **vencem**" | Grafia e tempo verbal | "por **categoria** não **superaram**" |
| "indica ao clube quem observar, e não **a determinar** quanto pagar" | Paralelismo quebrado ("indica [...] a determinar") | "indica ao clube quem observar, e não quanto pagar" |

Resumo com essas correções (**276 palavras**, ainda acima do limite; ver R2):

```latex
\begin{resumo}
Clubes que adotam o modelo de \textit{player trading} precisam identificar, antes do mercado, os atletas que vão se valorizar.
Este estudo avalia em que medida a variação do valor de mercado de jogadores de linha das cinco principais ligas europeias pode ser prevista uma e duas temporadas à frente ($T+1$ e $T+2$) com informação disponível ao fim da temporada de referência.
Os dados foram obtidos por meio de \textit{web scraping}, consultando e extraindo dados de quatro fontes públicas, FBref, Sofascore, Understat e Transfermarkt, entre as temporadas 2018/19 e 2024/25.
Ficaram de fora os 10\% mais caros, cujo preço é um \textit{outlier}; o corte exclui os atletas que já são superestrelas, já que eles não fazem parte do escopo da pesquisa. Além disso, quem jogou menos de 90 minutos ao longo de toda a temporada também foi excluído. A amostra final reúne 5.007 atletas.
Foram utilizados janela expandida e protocolo pré-registrado para a validação. No teste, o modelo explicou 34\% da variância do log-retorno em $T+1$ e 38\% em $T+2$.
Na decisão de compra, 66\% do decil superior previsto em $T+1$ superou os 22,2\% necessários para cobrir custos de 10\% na compra e na venda, contra 21,7\% dos atletas do teste.
A idade foi o principal determinante.
Mesmo assim, o desempenho em campo agregou poder preditivo ao Transfermarkt em $T+1$, sobretudo no auge da carreira, e modelos divididos por categoria não superaram um modelo único.
Em simulação líquida de custos, as carteiras do modelo superaram o acaso, o \textit{momentum} e a compra dos atletas mais jovens em todas as temporadas.
O aprendizado de máquina explicável indica ao clube quem observar, e não quanto pagar por cada jogador.
\end{resumo}
```

### R2. Resumo: versão com até 250 palavras

A NBR 6028 e o CLAUDE.md limitam o Resumo a 100–250 palavras, e o atual tem 280. A versão abaixo
mantém todas as informações de R1 e só condensa as frases sobre coleta e exclusões. Ficou com
**247 palavras**, contadas pelo mesmo critério do `build_docx.py`:

```latex
\begin{resumo}
Clubes que adotam o modelo de \textit{player trading} precisam identificar, antes do mercado, os atletas que vão se valorizar.
Este estudo avalia em que medida a variação do valor de mercado de jogadores de linha das cinco principais ligas europeias pode ser prevista uma e duas temporadas à frente ($T+1$ e $T+2$) com informação disponível ao fim da temporada de referência.
Os dados foram extraídos por \textit{web scraping} de quatro fontes públicas (FBref, Sofascore, Understat e Transfermarkt), entre as temporadas 2018/19 e 2024/25.
Foram excluídos os 10\% mais caros, superestrelas cujo preço é um \textit{outlier} e que não fazem parte do escopo da pesquisa, e quem jogou menos de 90 minutos na temporada; restaram 5.007 atletas.
A validação usou janela expandida e protocolo pré-registrado. No teste, o modelo explicou 34\% da variância do log-retorno em $T+1$ e 38\% em $T+2$.
Na decisão de compra, 66\% do decil superior previsto em $T+1$ superou os 22,2\% necessários para cobrir custos de 10\% na compra e na venda, contra 21,7\% dos atletas do teste.
A idade foi o principal determinante.
Mesmo assim, o desempenho em campo agregou poder preditivo ao Transfermarkt em $T+1$, sobretudo no auge da carreira, e modelos divididos por categoria não superaram um modelo único.
Em simulação líquida de custos, as carteiras do modelo superaram o acaso, o \textit{momentum} e a compra dos atletas mais jovens em todas as temporadas.
O aprendizado de máquina explicável indica ao clube quem observar, e não quanto pagar por cada jogador.
\end{resumo}
```

### R3. Abstract alinhado ao Resumo corrigido

O Abstract repete o erro de ordem do Resumo: diz que os dados "cover 5,007 players" e só depois
descreve as exclusões. Substituir as linhas 36–38:

```latex
The data were collected through web scraping of four public sources (FBref, Sofascore, Understat and Transfermarkt) between the 2018/19 and 2024/25 seasons.
The 10\% most expensive players were excluded, since their prices are outliers and players who are already superstars fall outside the scope of this research.
Players with fewer than 90 minutes in the season were also excluded, and the final sample comprises 5,007 players.
```

Com isso, o Abstract fica com 249 palavras. O resto dele já corresponde ao Resumo, inclusive "variance"
e "Validation used an expanding window". Se a versão final do Resumo mudar, o Abstract precisa
acompanhar.

---

## 2. Extensão

### X1. Extensão do corpo

A regra adotada em 16/11/2026 limita o corpo, até as referências, a 20 páginas, sem contar o Abstract e
os apêndices. O CLAUDE.md pede de 15 a 20 páginas.

- **No PDF de 29/11:**
  - as referências começam na p. 23 e a "Disponibilidade de dados e código" termina no fim da p. 22;
  - o Abstract ocupa cerca de 2/3 da p. 2.
- **Total:** o corpo tem cerca de **21,3 páginas**, umas 40 linhas acima do limite.
- **Comparação:** na versão de 17/11, as referências começavam na p. 21.

Candidatos a corte, do mais fácil ao mais trabalhoso (estimativas aproximadas em linhas do PDF):

1. **Linha 318** (item C5): apagar a frase sobre "valorização significativa". Economia de cerca de 1 linha.
2. **Linha 168:** a falta das escalações do Understat aparece de novo nas limitações (linha 522) e nos
   trabalhos futuros (linha 525). Substituir por uma frase curta. Economia de cerca de 1 linha.
   ```latex
   As escalações por partida do Understat não puderam ser coletadas, porque o site esteve em manutenção.
   ```
3. **Linhas 118–121:** o roteiro das seções pode virar uma frase só. Economia de cerca de 2 linhas.
   ```latex
   Os objetivos específicos são integrar e verificar os dados dos 5.007 atletas elegíveis (seção~\ref{sec:dados}), comparar seis modelos e quatro arquiteturas sem que informação do teste chegue ao treino (seção~\ref{sec:metodo}) e identificar com o SHAP os determinantes da valorização nas 12 categorias de idade e posição, além de simular uma estratégia \textit{buy-low/sell-high} líquida de custos (seção~\ref{sec:resultados}).
   ```
4. **Linhas 527–530:** a seção "Disponibilidade de dados e código" repete o endereço da nota de rodapé
   da seção 6.2. Uma opção é apagar a seção e acrescentar à nota a frase "Os dados brutos de terceiros não
   são redistribuídos, mas o código os recoleta das fontes públicas." Economia de cerca de 5 linhas,
   contando o título. Antes, confirmar se a instituição exige essa seção.
5. **Linhas 68–74 e 135–137:** as quatro contribuições da Introdução reaparecem no parágrafo da seção 5
   e no Quadro 1. Manter só uma das duas formulações. Economia de cerca de 4 a 5 linhas.
6. **Linhas 512–518:** a conclusão repete os números do Resumo e da seção 8 ($R^2$, AUC, 66%, 38% a
   43%). Manter os números uma vez só. Economia de cerca de 3 a 4 linhas.
7. **Figuras 2 e 3** (linhas 436 e 505, `width=0.86\textwidth`): reduzir para `0.78\textwidth`. A
   economia depende da proporção das imagens e precisa ser medida no PDF. Conferir antes se os rótulos
   continuam legíveis.

Os itens 1 a 6 somam cerca de 17 linhas, menos da metade do excesso. Com as figuras, o corte ainda fica
abaixo de uma página. Atingir as 20 páginas exige cortes adicionais nas seções 6 e 8, ou rever a regra.
Recompilar depois de cada rodada: a posição das figuras e tabelas muda a paginação.

---

## 3. Coerência interna e precisão

### C1. Acesso aos alvos do teste

Linha 258, atual:

```latex
Os autores tomaram as decisões de modelagem nas dobras de desenvolvimento, sem acesso aos alvos dos testes.
```

A linha 261 diz que os autores já conheciam o resultado do primeiro protocolo no teste de $T+1$ e que o
teste de $T+2$ foi consultado em versões anteriores. Por isso o próprio artigo chama os testes de
semi-independentes, o que contradiz "sem acesso aos alvos". Proposta:

```latex
Os autores tomaram as decisões de modelagem apenas com as dobras de desenvolvimento.
```

### C2. H5 e a "expectativa" sem autor

Linha 431, atual:

```latex
Esse contraste na decomposição SHAP contradiz a expectativa de que o rendimento operacional conduziria a avaliação dos veteranos e sugere, nos dados analisados, que o mercado precifica o desempenho sobretudo quando ele ainda indica potencial de trajetória futura.
```

A expectativa não tem autor nem citação. A única expectativa registrada no artigo é a H5 ("o desempenho
pesa mais na valorização no auge da carreira do que entre os veteranos"), e o resultado a **confirma**
(Quadro 2: sustentada). Do jeito que está, o leitor entende que o resultado foi contrário ao previsto.
Proposta:

```latex
Esse contraste sustenta a H5 e sugere, nos dados analisados, que o mercado precifica o desempenho sobretudo quando ele ainda indica potencial de trajetória futura.
```

Para manter o contraste com uma expectativa da literatura, é preciso citar a fonte dela.

### C3. Ridge sem o primeiro estágio

Linha 364, atual: "[...] contra +0,001 no Ridge), e o Ridge passa a superá-las (Apêndice~\ref{ap:robustez})."

Na Tabela 5 (Apêndice B), sem o primeiro estágio, o Ridge só supera as árvores em $T+1$ (0,524 contra 0,525 e 0,528).
Em $T+2$, fica atrás (0,734 contra 0,732 do XGBoost e 0,733 do CatBoost). Proposta:

```latex
[...] contra +0,001 no Ridge), e o Ridge passa a superá-las em $T+1$ (Apêndice~\ref{ap:robustez}).
```

### C4. Escolha do alvo sem resultado

A linha 279 descreve a regra de escolha entre o log-retorno nominal e o excesso ao *drift*, mas não diz
qual dos dois foi escolhido. Segundo `reports/06`, §2, a regra manteve o nominal nos dois horizontes, com o
excesso a 0,0002 de RMSE. Acrescentar ao fim da linha 279:

```latex
A regra manteve o log-retorno nominal nos dois horizontes.
```

### C5. "Valorização significativa"

Linha 318:

```latex
Esse limiar define o que o artigo chama de \enquote{valorização significativa}.
```

O termo não aparece em nenhum outro ponto do artigo. O texto sempre diz "pagar a operação" ou "cobrir os
custos". "Significativa" também pode ser lido como significância estatística. **Proposta:** apagar a frase.

### C6. Estratégias da Tabela 3 sem definição

A nota da Tabela 3 (linha 466) define os cenários e os "Jovens titulares", mas não as demais estratégias.
"Modelo prudente (maior P10)" é o caso mais claro: P10 não é definido em lugar nenhum. As definições
abaixo vêm da seção 9 do notebook 05. Acrescentar ao fim da `\nota`:

```latex
Modelo prudente: maior percentil 10 previsto (limite inferior do intervalo de 80\%); \textit{momentum}: maior log-retorno do valor entre $T-1$ e $T$; jovens de 16 a 23 anos ao acaso e aleatória: médias de 2.000 sorteios.
```

### C7. "Lista prospectiva"

A linha 524 menciona "a lista prospectiva de 2024/25", que não aparece em nenhum outro ponto do artigo.
Segundo `reports/05`, §8, trata-se das previsões de $T+2$ para 2024/25, emitidas com os modelos do
*commit* `8883da8`. Proposta para o fim da frase:

```latex
[...] data em que também se poderá verificar as previsões de $T+2$ para 2024/25, emitidas com os modelos do segundo protocolo.
```

### C8. $R^2$ típico dos modelos de nível

Linha 58, atual: "Um $R^2$ de 0,3 a 0,4 na variação, portanto, não se compara aos 0,8 típicos dos
modelos de nível."

O valor 0,8 aparece sem fonte. O próprio artigo já tem um modelo de nível, o valor justo, com $R^2$ fora da
dobra de 0,77 (linha 244). Proposta, se não houver uma citação melhor:

```latex
Um $R^2$ de 0,3 a 0,4 na variação, portanto, não se compara aos cerca de 0,8 dos modelos de nível, como o de valor justo deste estudo ($R^2$ de 0,77).
```

### C9. Frases ambíguas na regra de compra

- **Linha 487:** "(38% a 43% do decil superior pagaram a operação, contra 19% a 26% dos mais jovens da
  faixa, **ou 37% no teste de $T+2$**)". Não fica claro a que se refere o 37%: ao modelo ou aos mais
  jovens, e a qual faixa. Os relatórios não têm esse número. Reescrever deixando explícito, por exemplo
  com os números a preencher pelos autores:
  ```latex
  (em $T+1$, 38\% a 43\% do decil superior pagaram a operação, contra 19\% a 26\% dos mais jovens da faixa; no teste de $T+2$, [X]\% contra [Y]\%)
  ```
- **Linha 488:** "71% de acerto acima de 60% de probabilidade em $T+1$". Proposta: "71\% de acerto
  entre os atletas com probabilidade prevista acima de 60\% em $T+1$".
- **Linha 493:** "Penalizar os atletas de percentil 10 abaixo do ponto de equilíbrio". Proposta:
  "Penalizar os atletas cujo percentil 10 previsto fica abaixo do ponto de equilíbrio".

---

## 4. Verificações de fonte

As fontes destes pontos não estão no repositório, e a verificação cabe aos autores.

- **V1. Linha 52:** atribui a Müller et al. (2017) os exemplos do FC Midtjylland e do TSG Hoffenheim. A
  frase veio de `specs/problemas_objetivos.md`. Confirmar que o artigo de Müller cita esses clubes; se não
  citar, trocar a fonte ou retirar os exemplos.
- **V2. Linha 93:** "Coates (2022) os compararam com os valores efetivamente pagos nas transferências."
  A frase não diz o que eles encontraram. Completar com o resultado do artigo, por exemplo se os valores do
  Transfermarkt previram bem as taxas e em que grupos erraram mais.
- **V3. Linha 99:** "embora ela caia para 59% entre atacantes acima de 30 anos". Em
  `specs/diferencial.md`, os mesmos 59% aparecem como "$R^2$ de 59%", e não como precisão. Conferir em
  Khalife et al. (2025) qual é a métrica. O Quadro 1 (linha 152) usa "queda de precisão" e precisa
  acompanhar a correção.
- **V4. Linha 167:** "histórico de lesões, coletado para os 5.136 atletas do universo-alvo". Na Tabela 1,
  o filtro de 90 minutos deixa 5.138 atletas. Se o universo-alvo for outro recorte (`reports/01` o define
  como jogador de linha com ao menos 90 minutos numa temporada), a diferença de 2 precisa ser explicada ou
  o número corrigido.
- **V5. Linha 217:** "Entre os 265 atletas sem $V_{T+1}$ observado". Na Tabela 1, 265 é a diferença de
  **observações** (13.748 − 13.483). Conferir se são 265 atletas distintos ou 265 observações
  atleta–temporada.
- **V6. Linha 171:** "99,94% do universo-alvo pareado ao Transfermarkt", enquanto a Tabela 1 mostra
  99,8% de pareamento. As bases são diferentes: atletas do universo-alvo no texto, todas as observações
  jogador–temporada na tabela. Para evitar a pergunta do avaliador, especificar a base: "99,94\% dos
  atletas do universo-alvo".

---

## 5. Estilo (opcional)

- **E1. Frases que começam com "Como" causal.** São nove no corpo, sete delas na seção 6 (linhas 232,
  241, 247, 252, 261, 278 e 292). Em sequência, o molde chama a atenção. Variar três delas basta.
  - Linha 247:
    ```latex
    O valor justo ficou fora do vetor, porque $\ln V_T$, o valor justo e o \textit{gap} são linearmente dependentes.
    ```
  - Linha 252:
    ```latex
    A pergunta é de previsão, e a validação segue o calendário.
    ```
  - Linha 292:
    ```latex
    A variância dos resíduos cresce com a previsão e com o preço, e um fator constante por faixa subestima a cauda direita \cite{manning2001}.
    ```
- **E2. Linha 50:** "causando o endividamento dos clubes e enrijecendo as regras". O endurecimento das
  regras é uma resposta das ligas, e não um efeito direto dos preços. Proposta:
  ```latex
  No futebol europeu, os valores das transferências sobem cada vez mais, o que aumenta o endividamento dos clubes e levou ao endurecimento das regras de sustentabilidade financeira \cite{hill2026}.
  ```
- **E3. Linha 232:** a lista "(zagueiro, lateral, volante, meia central, meia ofensivo ou ponta e
  centroavante)" mistura "ou" e "e", e o leitor não sabe se são cinco ou seis papéis. Proposta:
  "(zagueiro; lateral; volante; meia central; meia ofensivo ou ponta; centroavante)".
- **E4. Linha 363:** "Os hiperparâmetros-padrão também entregam o mesmo erro dos otimizados."
  "Entregam" é decalque do inglês *deliver*. Proposta: "Com os hiperparâmetros-padrão, o erro é
  praticamente o mesmo dos otimizados."
- **E5. Linha 291:** "o que impede $f_g$ e $e^a$ de disputarem o nível". Proposta: "o que evita que
  $f_g$ e $e^a$ se confundam na estimação do nível".

Na tabela do Apêndice B (linha 576), a linha de grupo "\textit{Teste final, variantes do ensemble
global}" está toda em itálico, de modo que *ensemble* não se destaca do resto. Se quiser manter o padrão
dos estrangeirismos, use `\textit{Teste final, variantes do} ensemble \textit{global}`.
