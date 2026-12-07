"""Simulação: infecção -> sem droga até estabilizar -> fases de tratamento.

Exemplo:
    from simulacao import Fase, simular
    res = simular([Fase(400, dict(m1=0.1), "terapia")])

Tempo: t = 0 é o início da primeira fase (início da terapia). A fase sem
droga fica em Resultado.t_pre / Resultado.y_pre, com tempos negativos
(começa na infecção).

Critério de estabilização (CriterioEstabilizacao): a variação relativa de cada
variável, |dX/dt| / X (por dia), tem de ficar abaixo da tolerância daquela
variável durante uma janela contínua de dias.
"""

from dataclasses import dataclass, field

import numpy as np
from scipy.integrate import solve_ivp

import modelo as mod

# Condição inicial do enunciado; a variante resistente começa ausente e
# surge só por mutação.
ESTADO_INICIAL = (1000.0, 0.0, 0.0, 1e-3, 0.0)

OPCOES_INTEGRADOR = dict(method="LSODA", rtol=1e-10, atol=1e-14)


@dataclass
class CriterioEstabilizacao:
    """Quando considerar que o sistema sem droga chegou ao set point.

    var_* : tolerância da variação relativa |dX/dt| / X, por dia, de cada
            variável (ex.: 1e-6 = varia menos de 0,0001% por dia).
    janela_dias : o critério tem de valer continuamente por esse tempo.
    passo_dias  : intervalo entre as verificações.
    dias_max    : erro se não estabilizar até aqui.
    piso        : evita divisão por zero quando uma variável vale ~0.
    """
    var_x: float = 1e-6
    var_y1: float = 1e-6
    var_y2: float = 1e-6
    var_v1: float = 1e-6
    var_v2: float = 1e-6
    janela_dias: float = 10.0
    passo_dias: float = 0.5
    dias_max: float = 50000.0
    piso: float = 1e-9

    @property
    def tolerancias(self):
        return np.array([self.var_x, self.var_y1, self.var_y2,
                         self.var_v1, self.var_v2])


@dataclass
class Fase:
    """Trecho do tratamento com parâmetros fixos ({} = sem droga)."""
    dias: float
    alteracoes: dict = field(default_factory=dict)
    nome: str = ""


@dataclass
class Resultado:
    t: np.ndarray            # dias (0 = início da terapia)
    y: np.ndarray            # 5 × len(t): x, y1, y2, v1, v2
    t_pre: np.ndarray        # fase sem droga (dias <= 0, começa na infecção)
    y_pre: np.ndarray
    set_point: np.ndarray    # estado no início da terapia
    dia_estabilizacao: float  # dias da infecção até o critério ser atingido
    fases: list
    parametros: list         # dicionário de parâmetros de cada fase
    base: dict               # parâmetros sem droga (fase até estabilizar)


def integrar(p, estado, dias, pontos=2000):
    """Resolve as EDOs de modelo.sistema por `dias` a partir de `estado`."""
    t = np.linspace(0.0, dias, pontos)
    sol = solve_ivp(mod.sistema, (0.0, dias), estado, t_eval=t, args=(p,),
                    **OPCOES_INTEGRADOR)
    if not sol.success:
        raise RuntimeError(f"integração falhou: {sol.message}")
    return sol.t, sol.y


def variacao_relativa(Y, p, piso=1e-9):
    """|dX/dt| / X (por dia) de cada variável; Y tem forma 5 × N."""
    F = np.abs(np.array(mod.sistema(0.0, Y, p), dtype=float))
    return F / np.maximum(np.abs(Y), piso)


def estabilizar(p, criterio=None, estado=ESTADO_INICIAL, bloco_dias=1000.0):
    """Simula sem droga até o critério de estabilização ser satisfeito.

    Retorna (t, y, dia_estabilizacao): a trajetória da infecção até o fim da
    janela de confirmação, e o dia em que o critério passou a valer.
    """
    c = criterio or CriterioEstabilizacao()
    tol = c.tolerancias[:, None]
    n_janela = max(1, int(round(c.janela_dias / c.passo_dias)))
    ts, ys, t0, estado = [], [], 0.0, np.asarray(estado, dtype=float)

    while t0 < c.dias_max:
        dias = min(bloco_dias, c.dias_max - t0)
        n = int(round(dias / c.passo_dias)) + 1
        t, y = integrar(p, estado, dias, pontos=n)
        if ts:
            t, y = t[1:], y[:, 1:]
        ts.append(t + t0)
        ys.append(y)
        t0 += dias
        estado = y[:, -1]

        T = np.concatenate(ts)
        Y = np.concatenate(ys, axis=1)
        ok = np.all(variacao_relativa(Y, p, c.piso) <= tol, axis=0)
        # primeiro índice a partir do qual o critério vale por n_janela passos
        falhas = np.concatenate([[0], np.cumsum(~ok)])
        validos = np.nonzero(falhas[n_janela:] - falhas[:-n_janela] == 0)[0]
        if len(validos):
            i = validos[0]
            fim = i + n_janela
            return T[:fim], Y[:, :fim], T[i]

    rel = variacao_relativa(Y[:, -1:], p, c.piso)[:, 0]
    acima = [f"{n} ({r:.2g} > {tl:.2g})" for n, r, tl
             in zip(mod.NOMES, rel, c.tolerancias) if r > tl]
    raise RuntimeError(
        f"não estabilizou em {c.dias_max:g} dias; ainda acima da tolerância: "
        f"{', '.join(acima)}. Afrouxe as tolerâncias ou aumente dias_max.")


def simular(fases, base=None, pontos_por_fase=2000, criterio=None):
    """Simula sem droga da infecção até estabilizar e aplica as fases.

    fases    : lista de Fase (ou uma única Fase).
    base     : alterações dos parâmetros sem droga (ex.: dict(k2=80, j12=1e-4)).
               A droga deve vir nas fases, não aqui.
    criterio : CriterioEstabilizacao da fase sem droga.
    """
    if isinstance(fases, Fase):
        fases = [fases]
    base = dict(base or {})
    p_base = mod.parametros(**base)
    t_pre, y_pre, dia_est = estabilizar(p_base, criterio)
    t_pre = t_pre - t_pre[-1]  # termina em 0 = início da terapia
    estado = y_pre[:, -1]
    sp = estado.copy()

    ts, ys, params, t0 = [], [], [], 0.0
    for fase in fases:
        p = mod.parametros(**{**base, **fase.alteracoes})
        t, y = integrar(p, estado, fase.dias, pontos_por_fase)
        if ts:  # evita ponto repetido na emenda entre fases
            t, y = t[1:], y[:, 1:]
        ts.append(t + t0)
        ys.append(y)
        params.append(p)
        estado = y[:, -1]
        t0 += fase.dias

    return Resultado(t=np.concatenate(ts), y=np.concatenate(ys, axis=1),
                     t_pre=t_pre, y_pre=y_pre, set_point=sp,
                     dia_estabilizacao=dia_est, fases=list(fases),
                     parametros=params, base=p_base)
