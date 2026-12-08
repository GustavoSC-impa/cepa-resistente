# A Cepa Resistente — TED Modelagem

Projeto em grupo da disciplina TED Modelagem (Prof.ª Nara Bobko): estender o modelo básico de dinâmica viral do HIV para incluir uma variante resistente à droga, a mutação entre as variantes e o efeito da terapia. Enunciado completo em [`enunciado/`](enunciado/).

> **Repositório privado.** O enunciado proíbe trocar modelos, códigos ou resultados com outras equipes (sigilo de pesquisa).

## Modelo básico (ponto de partida)

```
x' = λ − d·x − β·x·v
y' = β·x·v − a·y
v' = k·y − u·v
```

x = células CD4+ não infectadas, y = células infectadas, v = vírus livre (por µL de sangue).
Com os parâmetros de referência, R₀ = 5 e o set point é x* = 200, y* = 16, v* = 320.

## Modelo adotado pelo grupo

Índice 1 = variante normal (selvagem); índice 2 = variante resistente.

```
x'  = λ − d·x − m1·β·x·v1 − m2·β·x·v2
y1' = m1·β·x·v1 − a·y1
y2' = m2·β·x·v2 − a·y2
v1' = n1·k1·y1 − u·v1 − j12·v1 + j21·v2
v2' = n2·k2·y2 − u·v2 + j12·v1 − j21·v2
```

| Símbolo | Significado |
|---|---|
| β | taxa de infecção (a mesma base para as duas variantes) |
| k1, k2 | produção de vírus por célula infectada; **custo de aptidão: k2 < k1** |
| m1, m2 ∈ [0,1] | efeito da droga sobre a infecção (β) da variante 1 / 2 |
| n1, n2 ∈ [0,1] | efeito da droga sobre a produção (k) da variante 1 / 2 |
| j12, j21 | mutação normal → resistente e resistente → normal (no vírus livre) |
| λ, d, a, u | como no modelo básico, iguais para as duas variantes |

Sem droga: m1 = m2 = n1 = n2 = 1.

Números de reprodução (desprezando a perda por mutação):

- R₁ = m1·n1·R₀
- R₂ = m2·n2·(k2/k1)·R₀, com R₀ = β·λ·k1 / (d·a·u)

### Parâmetros de referência (enunciado, variante normal)

| λ | d | β | a | k1 | u | x(0), y(0), v(0) |
|---|---|---|---|---|---|---|
| 10 células/(µL·dia) | 0,01 /dia | 1,25×10⁻⁴ µL/(vírus·dia) | 0,5 /dia | 100 vírus/(célula·dia) | 5 /dia | 1000, 0, 10⁻³ |

Faixas de referência do enunciado: mutação 10⁻⁵ a 10⁻⁴ por evento de infecção; custo de aptidão 0–30%; eficácia da droga 0,5–0,99.

## Conteúdo

| Pasta | Conteúdo |
|---|---|
| `enunciado/` | enunciado do projeto |
| `notas/` | contas à mão: diagrama/equações (`viruuuss.jpg`) e equilíbrios (`Estabilidade*.jpg`) |
| `legado/` | primeira implementação em Python (odeint), **sem alterações** — duas versões com parâmetros diferentes |
| `rascunhos/` | roteiro do artigo (`.docx`) e planilha comparando parâmetros e equilíbrios |
| `src/` | código atual (abaixo) |
| `tests/` | testes de consistência do modelo e da simulação |

### Notas sobre as contas à mão (`notas/`)

As contas usam a notação antiga (m e n na variante resistente; droga como k1 = 0). Conferidas numericamente contra a simulação: estão corretas. Para o modelo atual, trocar m → m2, n → n2, k1 → n1·k1 e, nos termos da variante normal, β → m1·β.

- **Caso I (Estabilidade, Estabilidade2):** droga com k1 = 0; resistente domina.
- **Caso y1 = 0 (Estabilidade5):** só é consistente se a infecção pela variante normal também for zerada (m1 = 0).
- **Caso geral (Estabilidade3, Estabilidade4):** equação de 2º grau em x; a raiz fisicamente válida é a **menor** (sinal "−"); a outra gera populações negativas.

Os notebooks em `legado/` têm erros de transcrição dessas fórmulas na célula 2: x do caso I usa `a` no lugar de `u`, y1 do caso I usa `−` no lugar de `×`, e o "caso geral" é a fórmula do caso y1 = 0.

## Código (`src/`)

| Arquivo | O que faz |
|---|---|
| `notebook_simulacao.ipynb` | **ponto de entrada**: configuração (todos os parâmetros do modelo em `PARAMETROS` e `DROGA`, critério de estabilização, cores, limiares), simulação e relatório |
| `modelo.py` | parâmetros (`BASE` do enunciado, `NOVOS` de exemplo, sem droga), as EDOs (`sistema`), R₁ e R₂, equilíbrio analítico (as contas de `notas/` automatizadas), jacobiana e autovalores |
| `simulacao.py` | `simular()`: parte da infecção, roda sem droga até o critério de estabilização (`CriterioEstabilizacao`) e aplica as fases de tratamento (`Fase`) |
| `variacao.ipynb` | **variação de parâmetros**: define `VARIACOES = {parâmetro: [valores]}` e roda a simulação completa para cada valor (ou combinação), com o relatório de cada rodada e uma tabela de comparação (uma linha por rodada) |
| `variacao.py` | `variar()`: roda `simular()` para cada combinação; parâmetros de droga (`m1`, `m2`, `n1`, `n2`) entram na terapia, os demais mudam o paciente desde a infecção |
| `relatorio.py` | saída padronizada: `relatorio()` mostra o gráfico, uma tabela com todos os parâmetros (sem droga e na terapia) e uma tabela de valores organizada pelas 4 perguntas do enunciado; `comparar()` junta as rodadas da variação numa tabela; `Limiares` define sucesso, rebote e coexistência |
| `figuras.py` | esquema de cores das variáveis (`CORES_VARIAVEIS`, usado por todos os gráficos) e o gráfico `variaveis()` (x, y1, y2, v1, v2 e carga total) |

### Como a simulação funciona

1. **Infecção:** condição inicial do enunciado — x = 1000, y1 = y2 = 0, v1 = 10⁻³, v2 = 0 (a resistente surge só por mutação).
2. **Sem droga até estabilizar:** integra (SciPy `solve_ivp`, LSODA) até a variação relativa |dX/dt|/X de **cada** variável ficar abaixo da sua tolerância (`var_x`, `var_y1`, `var_y2`, `var_v1`, `var_v2`) durante `janela_dias` seguidos. A janela evita parar num instante em que uma derivada passa por zero durante as oscilações.
3. **Tratamento:** cada `Fase(dias, alterações)` roda com os parâmetros alterados (droga em `m1`, `m2`, `n1`, `n2`; `{}` = sem droga), a partir de onde a anterior parou.

No resultado, t = 0 é o início da terapia; a fase sem droga fica em `t_pre`/`y_pre` (tempos negativos).

```python
from simulacao import Fase, simular, CriterioEstabilizacao
import figuras as fig

res = simular([Fase(100, dict(m1=0.1), "terapia"), Fase(200, {}, "interrupção")],
              base=dict(k2=80),                       # paciente: custo de 20%
              criterio=CriterioEstabilizacao(var_x=1e-6, janela_dias=10))
fig.variaveis(res)
```

Com custo de aptidão zero (k2 = k1) a estabilização leva séculos (~120 mil dias com tolerância 1e-6); nesse caso a simulação dá erro ao atingir `dias_max`.

### Relatório (`relatorio.py`)

Gráfico, tabela com todos os parâmetros do modelo (coluna "sem droga" e uma coluna por fase do tratamento) e tabela de valores:

| Pergunta | Grandezas na tabela |
|---|---|
| 1. resistente antes da terapia | dias até estabilizar; y2 e v2 no set point; fração resistente no set point |
| 2. carga viral após a terapia | carga total no set point e mínima; dia da mínima; queda (log10); dia em que a resistente domina; dia do rebote; valores finais de x, y1, y2, v1, v2 e carga total |
| 3. sucesso do tratamento | R1 e R2 sem e com droga; carga final / carga no set point; sucesso |
| 4. coexistência | fração resistente final; coexistem; fração resistente no equilíbrio com droga; estabilidade desse equilíbrio |

Definições (`Limiares`, escolhas do grupo): **sucesso** = carga total final abaixo de `limite_deteccao`; **rebote** = depois do mínimo, a carga volta a ≥ `rebote` × carga do set point; **coexistência** = a variante minoritária é ≥ `coexistencia` da carga total no fim. "Final" é o fim da terapia simulada; R e equilíbrio com droga usam os parâmetros da primeira fase.

**Valores a definir pelo grupo** (exemplos na célula de configuração dos notebooks): `k2`, `j12`, `j21`, o cenário de droga (`m1`, `m2`, `n1`, `n2`), as tolerâncias do critério e os limiares do relatório (célula de configuração dos notebooks).

## Estado e próximos passos

- [x] Modelo definido pelo grupo
- [x] Equilíbrios calculados à mão (e verificados)
- [x] Simulação com o modelo adotado e os parâmetros do enunciado: infecção → set point → terapia
- [x] Estabilidade: jacobiana 5×5 e autovalores no equilíbrio (`modelo.py`)
- [ ] Definir e justificar os valores de exemplo
- [x] Framework de variação de parâmetros (`variacao.ipynb`)
- [ ] Estudar a variação da taxa de mutação, do custo de aptidão e da eficácia da droga
- [ ] Figuras (2 a 3) e mini-artigo
- [ ] Tabela de decisões de modelagem, tabela de parâmetros com fontes e declaração de uso de IA

## Como rodar

```
pip install -r requirements.txt
jupyter notebook src/notebook_simulacao.ipynb   # simulação (ou abra no VS Code)
jupyter notebook src/variacao.ipynb             # variação de parâmetros
python tests/test_modelo.py                     # testes
```

Ao mudar algum `.py` de `src/` com o notebook aberto, reinicie o kernel antes de rodar.

Software: Python 3, NumPy, SciPy (`solve_ivp`, método LSODA, rtol = 1e-10) e Matplotlib.

## Referências

- Nowak, M. A. & May, R. M. (2000). *Virus Dynamics: Mathematical Principles of Immunology and Virology*. Oxford University Press. (não incluído no repositório por direitos autorais e tamanho)
