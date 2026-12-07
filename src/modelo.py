"""Modelo de duas variantes do HIV (normal = 1, resistente = 2).

    x'  = λ − d·x − m1·β·x·v1 − m2·β·x·v2
    y1' = m1·β·x·v1 − a·y1
    y2' = m2·β·x·v2 − a·y2
    v1' = n1·k1·y1 − u·v1 − j12·v1 + j21·v2
    v2' = n2·k2·y2 − u·v2 + j12·v1 − j21·v2

m1, m2: efeito da droga na infecção (β) de cada variante, em [0, 1].
n1, n2: efeito da droga na produção (k) de cada variante, em [0, 1].
Custo de aptidão: k2 < k1.
Sem droga: m1 = m2 = n1 = n2 = 1.
"""

import numpy as np

# Parâmetros de referência do enunciado (por µL de sangue, tempo em dias).
BASE = dict(
    lam=10.0,    # produção de células CD4+           [células/(µL·dia)]
    d=0.01,      # morte de células não infectadas    [1/dia]
    beta=1.25e-4,  # taxa de infecção                 [µL/(vírus·dia)]
    a=0.5,       # morte de células infectadas        [1/dia]
    k1=100.0,    # produção de vírus, variante normal [vírus/(célula·dia)]
    u=5.0,       # eliminação do vírus livre          [1/dia]
)

# Parâmetros novos: VALORES DE EXEMPLO, a definir e justificar pelo grupo.
NOVOS = dict(
    k2=90.0,     # produção de vírus, variante resistente (custo de 10%)
    j12=1.5e-4,  # mutação normal -> resistente, no vírus livre [1/dia]
    j21=1.5e-4,  # mutação resistente -> normal, no vírus livre [1/dia]
)

SEM_DROGA = dict(m1=1.0, m2=1.0, n1=1.0, n2=1.0)

NOMES = ["x", "y1", "y2", "v1", "v2"]


def parametros(**alteracoes):
    """Junta base + novos + sem droga e aplica as alterações pedidas."""
    p = {**BASE, **NOVOS, **SEM_DROGA}
    desconhecidos = set(alteracoes) - set(p)
    if desconhecidos:
        raise KeyError(f"parâmetros desconhecidos: {sorted(desconhecidos)}")
    p.update(alteracoes)
    return p


def sistema(t, s, p):
    """Lado direito das EDOs (assinatura de scipy.integrate.solve_ivp)."""
    x, y1, y2, v1, v2 = s
    inf1 = p["m1"] * p["beta"] * x * v1
    inf2 = p["m2"] * p["beta"] * x * v2
    return [
        p["lam"] - p["d"] * x - inf1 - inf2,
        inf1 - p["a"] * y1,
        inf2 - p["a"] * y2,
        p["n1"] * p["k1"] * y1 - p["u"] * v1 - p["j12"] * v1 + p["j21"] * v2,
        p["n2"] * p["k2"] * y2 - p["u"] * v2 + p["j12"] * v1 - p["j21"] * v2,
    ]


def R0_basico(p):
    """R0 do modelo básico com os parâmetros da variante normal, sem droga."""
    return p["beta"] * p["lam"] * p["k1"] / (p["d"] * p["a"] * p["u"])


def numeros_de_reproducao(p):
    """(R1, R2) de cada variante isolada, desprezando a perda por mutação."""
    x0 = p["lam"] / p["d"]
    fator = p["beta"] * x0 / (p["a"] * p["u"])
    R1 = p["m1"] * p["n1"] * p["k1"] * fator
    R2 = p["m2"] * p["n2"] * p["k2"] * fator
    return R1, R2


def equilibrio(p):
    """Equilíbrio endêmico (generaliza as contas de notas/Estabilidade*.jpg).

    No equilíbrio, y_i = m_i·β·x·v_i / a. Substituindo nas equações de v1 e v2,
    (v1, v2) tem de ser um vetor não nulo do núcleo de

        M(x) = [[p1·x − (u+j12),  j21           ],
                [j12,             p2·x − (u+j21)]],   p_i = n_i·k_i·m_i·β / a,

    ou seja, det M(x) = 0 (equação de 2º grau em x). A raiz válida é a menor
    com vetor (v1, v2) não negativo; a escala vem de y1 + y2 = (λ − d·x)/a.
    Retorna o equilíbrio sem infecção (λ/d, 0, 0, 0, 0) se não houver outro.
    """
    lam, d, a, u, beta = p["lam"], p["d"], p["a"], p["u"], p["beta"]
    j12, j21 = p["j12"], p["j21"]
    p1 = p["n1"] * p["k1"] * p["m1"] * beta / a
    p2 = p["n2"] * p["k2"] * p["m2"] * beta / a

    coef = [p1 * p2,
            -(p1 * (u + j21) + p2 * (u + j12)),
            u * u + u * (j12 + j21)]
    raizes = np.roots(np.trim_zeros(coef, "f")) if any(coef[:2]) else []
    candidatas = sorted(r.real for r in np.atleast_1d(raizes)
                        if abs(r.imag) < 1e-9 and 0 < r.real < lam / d)

    for x in candidatas:
        M = np.array([[p1 * x - (u + j12), j21],
                      [j12, p2 * x - (u + j21)]])
        _, _, vt = np.linalg.svd(M)
        vec = vt[-1]
        vec = vec if vec.sum() >= 0 else -vec
        if np.any(vec < -1e-12):
            continue  # raiz sem significado biológico (população negativa)
        vec = np.clip(vec, 0, None)
        infeccao = beta * x * (p["m1"] * vec[0] + p["m2"] * vec[1])
        if infeccao <= 0:
            continue
        esc = (lam - d * x) / infeccao
        v1, v2 = esc * vec
        y1 = p["m1"] * beta * x * v1 / a
        y2 = p["m2"] * beta * x * v2 / a
        return np.array([x, y1, y2, v1, v2])

    return np.array([lam / d, 0.0, 0.0, 0.0, 0.0])


def jacobiana(s, p):
    """Matriz jacobiana 5×5 do sistema no estado s."""
    x, y1, y2, v1, v2 = s
    b, a, u = p["beta"], p["a"], p["u"]
    m1, m2, j12, j21 = p["m1"], p["m2"], p["j12"], p["j21"]
    return np.array([
        [-p["d"] - m1 * b * v1 - m2 * b * v2, 0, 0, -m1 * b * x, -m2 * b * x],
        [m1 * b * v1, -a, 0, m1 * b * x, 0],
        [m2 * b * v2, 0, -a, 0, m2 * b * x],
        [0, p["n1"] * p["k1"], 0, -u - j12, j21],
        [0, 0, p["n2"] * p["k2"], j12, -u - j21],
    ])


def autovalores(s, p):
    """Autovalores da jacobiana em s; estável se todas as partes reais < 0."""
    return np.linalg.eigvals(jacobiana(s, p))
