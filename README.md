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
| `src/` | código novo: modelo, framework de simulação, varreduras e figuras |
| `tests/` | testes de consistência do modelo e do framework |
| `figuras/` | figuras geradas por `src/experimentos.py` |
| `resultados/` | tabelas (CSV) das varreduras |
| `artigo/` | mini-artigo de até 3 páginas (a fazer) |

### Notas sobre as contas à mão (`notas/`)

As contas usam a notação antiga (m e n na variante resistente; droga como k1 = 0). Conferidas numericamente contra a simulação: estão corretas. Para o modelo atual, trocar m → m2, n → n2, k1 → n1·k1 e, nos termos da variante normal, β → m1·β.

- **Caso I (Estabilidade, Estabilidade2):** droga com k1 = 0; resistente domina.
- **Caso y1 = 0 (Estabilidade5):** só é consistente se a infecção pela variante normal também for zerada (m1 = 0).
- **Caso geral (Estabilidade3, Estabilidade4):** equação de 2º grau em x; a raiz fisicamente válida é a **menor** (sinal "−"); a outra gera populações negativas.

## Framework de simulação (`src/`)

| Módulo | O que faz |
|---|---|
| `modelo.py` | parâmetros (enunciado + novos), EDOs, R₁ e R₂, equilíbrio analítico (generaliza as contas de `notas/`), jacobiana e autovalores |
| `simulacao.py` | protocolo em **fases**: simula sem droga da infecção até estabilizar (`CriterioEstabilizacao`) e aplica as fases em sequência; guarda a fase sem droga (`t_pre`, `y_pre`); `Resultado.metricas()` resume a simulação |
| `varredura.py` | varreduras 1D e grades 2D de qualquer parâmetro; salva CSV |
| `figuras.py` | gráficos padronizados (tratamento, varredura em painéis, mapa de calor) |
| `experimentos.py` | experimentos prontos: `tratamento`, `varreduras`, `mapa`, `tipo_droga` |
| `notebook_simulacao.ipynb` | **notebook para rodar e plotar**: configuração, análise (R, equilíbrios, autovalores), tratamento, fases, tipos de droga, varreduras, mapa e um explorador interativo com controles deslizantes |

Exemplo de uso (de dentro de `src/`):

```python
from simulacao import Fase, simular

# terapia por 100 dias e depois interrupção por 200 dias
res = simular([Fase(100, dict(m1=0.1), "terapia"),
               Fase(200, {}, "interrupção")],
              base=dict(k2=80))        # paciente com custo de aptidão de 20%
print(res.metricas())                  # R1, R2, queda em log, rebote, ...
```

**Critério de estabilização** (`CriterioEstabilizacao`): a fase sem droga termina quando a variação relativa |dX/dt|/X de **cada** variável fica abaixo da sua tolerância (`var_x`, `var_y1`, `var_y2`, `var_v1`, `var_v2`, padrão 1e-6 por dia) durante `janela_dias` seguidos (padrão 10). Com o padrão, o set point é atingido ~563 dias após a infecção, com erro relativo ~1e-5 em relação ao equilíbrio analítico. Com custo de aptidão zero (k2 = k1) a estabilização leva séculos; use `se_nao_estabilizar="aviso"` e um `dias_max` menor nas varreduras.

Regras: a droga vai nas fases (`m1`, `m2`, `n1`, `n2`); o resto (`k2`, `j12`, `j21`, ...) vai em `base` e muda o paciente desde antes da terapia. Nas varreduras, os parâmetros de droga entram na fase de terapia e os demais na `base`.

Métricas de `Resultado.metricas()`: R₁ e R₂ com e sem droga, set point, fração resistente antes da terapia, carga mínima e dia do mínimo, queda em log10, dia do rebote (carga volta a ≥ 10% do set point), dia em que a resistente passa a dominar, carga e fração resistente finais, e se a carga ficou abaixo do limite de detecção.

**Valores a definir pelo grupo** (estão marcados como EXEMPLO no código): `k2`, `j12`, `j21` em `modelo.py`; cenário de droga, constante usada nas varreduras e faixas em `experimentos.py`; limite de detecção e critério de rebote em `simulacao.py`.

## Estado e próximos passos

- [x] Modelo definido pelo grupo
- [x] Equilíbrios calculados à mão (e verificados)
- [x] Código novo em `src/` com o modelo adotado e os parâmetros do enunciado (os notebooks em `legado/` ficaram como estavam; neles, a célula 2 tem erros de transcrição das fórmulas: x do caso I usa `a` no lugar de `u`, y1 do caso I usa `−` no lugar de `×`, e o "caso geral" é a fórmula do caso y1 = 0)
- [x] Protocolo de tratamento: set point sem droga → terapia
- [x] Estabilidade: jacobiana 5×5 e autovalores no equilíbrio (numérico)
- [x] Framework de varredura: taxa de mutação, custo de aptidão (k2/k1) e eficácia da droga
- [ ] Definir e justificar os valores marcados como EXEMPLO
- [ ] Escolher as 2–3 figuras do artigo e escrever o mini-artigo
- [ ] Tabela de decisões de modelagem, tabela de parâmetros com fontes e declaração de uso de IA

## Como rodar

```
pip install -r requirements.txt
jupyter notebook src/notebook_simulacao.ipynb   # notebook (ou abra no VS Code)
python src/experimentos.py              # gera figuras/ e resultados/
python src/experimentos.py tratamento   # só um experimento
python tests/test_modelo.py             # testes
jupyter notebook legado/                # notebooks antigos
```

Software: Python 3, NumPy, SciPy (`solve_ivp`, método LSODA, rtol = 1e-10) e Matplotlib.

## Referências

- Nowak, M. A. & May, R. M. (2000). *Virus Dynamics: Mathematical Principles of Immunology and Virology*. Oxford University Press. (não incluído no repositório por direitos autorais e tamanho)
