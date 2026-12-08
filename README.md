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
| `src/` | módulos Python do modelo, da simulação e dos gráficos (abaixo) |
| `notebooks/` | notebooks que rodam as simulações e produzem as figuras (abaixo) |

## Código

### Notebooks (`notebooks/`)

Cada notebook tem uma célula de **configuração** com todos os parâmetros do modelo (`PARAMETROS`), a droga (`DROGA` ou `CASOS`), a duração da terapia, o limiar de eliminação, o critério de estabilização e as cores.

| Notebook | O que faz |
|---|---|
| `simulacao.ipynb` | uma simulação e o seu relatório (gráfico + tabelas) |
| `variacao.ipynb` | roda a simulação para cada combinação de `VARIACOES = {parâmetro: [valores]}`; relatório de cada rodada e tabela de comparação |
| `grade_2d.ipynb` | grades 2D: j12 × j21, j12 × custo de aptidão e eficácia da droga m1 × m2 (só casos com m2 > m1) |
| `grade_3d.ipynb` | grade 3D: j12 × j21 × custo de aptidão |
| `grades_variacao.ipynb` | todas as grades de variação (mutação, custo de aptidão, eficácia da droga) e um resumo com o número de simulações de cada desfecho por grade |
| `simulacoes_drogas.ipynb` | simulação no tempo de cada droga em `CASOS` |
| `pergunta_2.ipynb` | pergunta 2: carga total, v1 e v2 no tempo para o cenário de referência e os casos de droga, e tabela comparando as grandezas da pergunta |
| `respostas.ipynb` | gráficos e tabelas organizados na ordem das 4 perguntas do enunciado |

Nas grades, cada ponto é uma simulação completa. **Forma:** quem domina no fim da terapia (bolinha = normal, quadrado = resistente) ou X se o vírus foi eliminado. **Cor (viridis):** dias desde o início da terapia até a inversão (v2 passa v1), na escala do menor ao maior dia da grade; sem inversão, cor máxima. Os pontos ficam igualmente espaçados, só nos valores simulados.

### Módulos (`src/`)

| Arquivo | O que faz |
|---|---|
| `modelo.py` | parâmetros do enunciado (`BASE`) e sem droga, as EDOs (`sistema`), R₁ e R₂, equilíbrio analítico (as contas de `notas/` automatizadas), jacobiana e autovalores |
| `simulacao.py` | `simular()`: parte da infecção, roda sem droga até o critério de estabilização (`CriterioEstabilizacao`) e então roda a terapia; desfecho da terapia: `LIMIAR_ELIMINACAO`, `desfecho()`, `dia_da_inversao()` |
| `variacao.py` | `variar()`: roda `simular()` para cada combinação; parâmetros de droga (`m1`, `m2`, `n1`, `n2`) entram na terapia, os demais mudam o paciente desde a infecção |
| `relatorio.py` | `relatorio()`: gráfico, tabela com todos os parâmetros (sem droga e na terapia) e tabela de valores pelas 4 perguntas; `tabela()`; `comparar()` junta rodadas numa tabela |
| `figuras.py` | esquema de cores das variáveis (`CORES_VARIAVEIS`), gráfico no tempo `variaveis()` e as grades `grade_2d()` e `grade_3d()` |

### Como a simulação funciona

1. **Infecção:** condição inicial do enunciado — x = 1000, y1 = y2 = 0, v1 = 10⁻³, v2 = 0 (a resistente surge só por mutação).
2. **Sem droga até estabilizar:** integra (SciPy `solve_ivp`, LSODA) até a variação relativa |dX/dt|/X de **cada** variável ficar abaixo da sua tolerância (`var_x`, `var_y1`, `var_y2`, `var_v1`, `var_v2`) durante `janela_dias` seguidos. A janela evita parar num instante em que uma derivada passa por zero durante as oscilações.
3. **Terapia:** a partir do set point, roda `dias` com os parâmetros da droga (`m1`, `m2`, `n1`, `n2`).
4. **Eliminação:** se a carga total (v1 + v2) cair abaixo de `LIMIAR_ELIMINACAO` (10⁻¹⁰ vírus/µL), o vírus é considerado eliminado: as curvas são cortadas no gráfico, a inversão depois disso não conta e os valores finais da tabela valem 0. Abaixo disso o integrador só produz ruído numérico.

No resultado, t = 0 é o início da terapia; a fase sem droga fica em `t_pre`/`y_pre` (tempos negativos).

```python
import sys; sys.path.insert(0, "src")   # a partir da raiz do repositório
from simulacao import simular, CriterioEstabilizacao
from relatorio import relatorio

res = simular(droga=dict(m1=0.1), dias=400,
              base=dict(k2=90, j12=1e-4, j21=1e-4),
              criterio=CriterioEstabilizacao(var_x=1e-6, janela_dias=10))
relatorio(res)
```

Com custo de aptidão zero (k2 = k1) a estabilização leva séculos (~120 mil dias com tolerância 1e-6); nesse caso a simulação dá erro ao atingir `dias_max`.

### Relatório (`relatorio.py`)

Gráfico, tabela com todos os parâmetros do modelo (sem droga e na terapia) e tabela de valores:

| Pergunta | Grandezas na tabela |
|---|---|
| 1. resistente antes da terapia | y2 e v2 no set point; fração resistente no set point |
| 2. carga viral após a terapia | carga total no set point e mínima; dia da mínima; valores finais de x, y1, y2, v1, v2 e carga total |
| 3. número de reprodução | R1 e R2 sem e com droga |
| 4. coexistência | fração resistente final; fração resistente no equilíbrio com droga; estabilidade desse equilíbrio |

"Final" é o fim da terapia simulada (0 se o vírus foi eliminado).

**Valores a definir pelo grupo** (exemplos na célula de configuração dos notebooks): `k2`, `j12`, `j21`, o cenário de droga (`m1`, `m2`, `n1`, `n2`), as tolerâncias do critério, o limiar de eliminação e os valores das grades.

## Como rodar

```
pip install -r requirements.txt
jupyter notebook notebooks/                     # ou abra os notebooks no VS Code
```

Os notebooks importam os módulos de `../src/`. Ao mudar algum `.py` de `src/` com o notebook aberto, reinicie o kernel antes de rodar.

Software: Python 3, NumPy, SciPy (`solve_ivp`, método LSODA, rtol = 1e-10) e Matplotlib.
