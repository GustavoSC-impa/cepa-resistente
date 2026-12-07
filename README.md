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
| `notebooks/` | primeira implementação em Python (odeint) — duas versões com parâmetros diferentes |
| `rascunhos/` | roteiro do artigo (`.docx`) e planilha comparando parâmetros e equilíbrios |
| `src/` | código final (a fazer) |
| `figuras/` | figuras do artigo (a fazer) |
| `artigo/` | mini-artigo de até 3 páginas (a fazer) |

### Notas sobre as contas à mão (`notas/`)

As contas usam a notação antiga (m e n na variante resistente; droga como k1 = 0). Conferidas numericamente contra a simulação: estão corretas. Para o modelo atual, trocar m → m2, n → n2, k1 → n1·k1 e, nos termos da variante normal, β → m1·β.

- **Caso I (Estabilidade, Estabilidade2):** droga com k1 = 0; resistente domina.
- **Caso y1 = 0 (Estabilidade5):** só é consistente se a infecção pela variante normal também for zerada (m1 = 0).
- **Caso geral (Estabilidade3, Estabilidade4):** equação de 2º grau em x; a raiz fisicamente válida é a **menor** (sinal "−"); a outra gera populações negativas.

## Estado e próximos passos

- [x] Modelo definido pelo grupo
- [x] Equilíbrios calculados à mão (e verificados)
- [ ] Atualizar o código para o modelo adotado (o notebook ainda usa m no β das duas variantes e não tem m1, n1)
- [ ] Usar os parâmetros de referência do enunciado (por µL)
- [ ] Corrigir a transcrição das fórmulas no notebook (célula 2): x do caso I (`a` → `u`), y1 do caso I (`−` → `×`), "caso geral" (usar a fórmula de 2º grau)
- [ ] Protocolo de tratamento: simular sem droga até o set point e então iniciar a terapia
- [ ] Estabilidade: Jacobiano 5×5 e autovalores no equilíbrio
- [ ] Variação de parâmetros: taxa de mutação, custo de aptidão (k2/k1) e eficácia da droga
- [ ] Figuras (2 a 3) e mini-artigo
- [ ] Tabela de decisões de modelagem, tabela de parâmetros com fontes e declaração de uso de IA

## Como rodar

```
pip install -r requirements.txt
jupyter notebook notebooks/
```

## Referências

- Nowak, M. A. & May, R. M. (2000). *Virus Dynamics: Mathematical Principles of Immunology and Virology*. Oxford University Press. (não incluído no repositório por direitos autorais e tamanho)
