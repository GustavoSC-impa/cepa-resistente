"""Simulação: infecção -> sem droga até estabilizar -> terapia.

Exemplo:
    from simulacao import simular
    res = simular(droga=dict(m1=0.1), dias=400, base=dict(k2=90, j12=1e-4, j21=1e-4))

Tempo: t = 0 é o início da terapia. A fase sem
droga fica em Resultado.t_pre / Resultado.y_pre, com tempos negativos
(começa na infecção).

Critério de estabilização (CriterioEstabilizacao): a variação relativa de cada
variável, |dX/dt| / X (por dia), tem de ficar abaixo da tolerância daquela
variável durante uma janela contínua de dias.

Desfecho da terapia: vírus eliminado (carga total < LIMIAR_ELIMINACAO), ou
quem domina no fim (desfecho); dia em que v2 passa v1 (dia_da_inversao).
"""

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

import modelo as mod

# Condição inicial do enunciado; a variante resistente começa ausente e
# surge só por mutação.
ESTADO_INICIAL = (1000.0, 0.0, 0.0, 1e-3, 0.0)

OPCOES_INTEGRADOR = dict(method="LSODA", rtol=1e-10, atol=1e-14)

# Carga viral total (v1 + v2, vírus/µL) abaixo da qual o vírus é considerado
# eliminado. Abaixo disso as curvas são cortadas e a inversão não é contada.
# Para mudar em todo lugar: simulacao.LIMIAR_ELIMINACAO = ...
LIMIAR_ELIMINACAO = 1e-10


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
class Resultado:
    t: np.ndarray            # dias (0 = início da terapia)
    y: np.ndarray            # 5 × len(t): x, y1, y2, v1, v2
    t_pre: np.ndarray        # fase sem droga (dias <= 0, começa na infecção)
    y_pre: np.ndarray
    set_point: np.ndarray    # estado no início da terapia
    dia_estabilizacao: float  # dias da infecção até o critério ser atingido
    base: dict               # parâmetros sem droga (até estabilizar)
    terapia: dict            # parâmetros durante a terapia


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


def simular(droga, dias, base=None, pontos=2000, criterio=None):
    """Simula sem droga da infecção até estabilizar e depois a terapia.

    droga    : alterações durante a terapia (ex.: dict(m1=0.1)).
    dias     : duração da terapia.
    base     : parâmetros sem droga (ex.: dict(k2=90, j12=1e-4, j21=1e-4)).
    criterio : CriterioEstabilizacao da fase sem droga.
    """
    base = dict(base or {})
    p_base = mod.parametros(**base)
    p_terapia = mod.parametros(**{**base, **droga})
    t_pre, y_pre, dia_est = estabilizar(p_base, criterio)
    t_pre = t_pre - t_pre[-1]  # termina em 0 = início da terapia
    sp = y_pre[:, -1].copy()
    t, y = integrar(p_terapia, sp, dias, pontos)
    return Resultado(t=t, y=y, t_pre=t_pre, y_pre=y_pre, set_point=sp,
                     dia_estabilizacao=dia_est, base=p_base, terapia=p_terapia)


# ---------------------------------------------- desfecho da terapia


def indice_eliminacao(res):
    """Índice (em res.t) em que a carga total cai abaixo do limiar; None se não cair."""
    i = np.nonzero(res.y[3] + res.y[4] < LIMIAR_ELIMINACAO)[0]
    return int(i[0]) if len(i) else None


def dia_da_inversao(res):
    """Primeiro dia da terapia em que v2 > v1, antes de o vírus ser eliminado;
    None se não houver inversão."""
    i_elim = indice_eliminacao(res)
    fim = len(res.t) if i_elim is None else i_elim
    i = np.nonzero(res.y[4, :fim] > res.y[3, :fim])[0]
    return float(res.t[i[0]]) if len(i) else None


def desfecho(res):
    """Desfecho da terapia: eliminado, resistente ou normal (quem domina no fim)."""
    if indice_eliminacao(res) is not None:
        return "eliminado"
    return "resistente" if res.y[4, -1] > res.y[3, -1] else "normal"
