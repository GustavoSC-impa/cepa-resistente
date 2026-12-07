"""Framework de simulação: protocolos de tratamento em fases e métricas.

Um protocolo é uma sequência de fases; cada fase dura um certo número de dias
e altera parâmetros (por exemplo, liga a droga). Antes da primeira fase o
paciente é levado ao set point (equilíbrio sem droga).

Exemplo:
    from simulacao import Fase, simular
    res = simular([Fase(400, dict(m1=0.1), "terapia")])
    print(res.metricas())

Tempo: t = 0 é o início da primeira fase (início da terapia). A fase sem
droga até o set point fica guardada em Resultado.t_pre / Resultado.y_pre, com
tempos negativos (começa na infecção, em t = -Resultado.dia_estabilizacao).

Critério de estabilização (CriterioEstabilizacao): a variação relativa de cada
variável, |dX/dt| / X (por dia), tem de ficar abaixo da tolerância daquela
variável durante uma janela contínua de dias.
"""

import warnings
from dataclasses import dataclass, field

import numpy as np
from scipy.integrate import solve_ivp

import modelo as mod

# Condição inicial do enunciado; a variante resistente começa ausente e
# surge só por mutação.
ESTADO_INICIAL = (1000.0, 0.0, 0.0, 1e-3, 0.0)

# Limite de detecção clínico típico: 50 cópias de RNA/mL = 0,05 vírus/µL.
# Atenção: 1 vírion carrega 2 cópias de RNA; o grupo deve decidir a conversão.
LIMITE_DETECCAO = 0.05

OPCOES_INTEGRADOR = dict(method="LSODA", rtol=1e-10, atol=1e-14)


@dataclass
class CriterioEstabilizacao:
    """Quando considerar que o sistema sem droga chegou ao set point.

    var_* : tolerância da variação relativa |dX/dt| / X, por dia, de cada
            variável (ex.: 1e-6 = varia menos de 0,0001% por dia).
    janela_dias : o critério tem de valer continuamente por esse tempo.
    passo_dias  : intervalo entre as verificações.
    dias_max    : limite de tempo para estabilizar.
    piso        : evita divisão por zero quando uma variável vale ~0.
    se_nao_estabilizar : "erro" (padrão) ou "aviso" — com "aviso", usa o estado
                  em dias_max e marca dia_estabilizacao = nan (útil em
                  varreduras; ex.: custo de aptidão zero leva séculos).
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
    se_nao_estabilizar: str = "erro"

    @property
    def tolerancias(self):
        return np.array([self.var_x, self.var_y1, self.var_y2,
                         self.var_v1, self.var_v2])


@dataclass
class Fase:
    """Trecho do protocolo com parâmetros fixos."""
    dias: float
    alteracoes: dict = field(default_factory=dict)
    nome: str = ""


@dataclass
class Resultado:
    t: np.ndarray            # dias (0 = início da terapia)
    y: np.ndarray            # 5 × len(t): x, y1, y2, v1, v2
    set_point: np.ndarray    # estado no início da terapia
    fases: list
    parametros: list         # dicionário de parâmetros de cada fase
    base: dict               # parâmetros sem droga (antes da terapia)
    t_pre: np.ndarray = None   # fase sem droga (dias < 0); None se analítico
    y_pre: np.ndarray = None
    dia_estabilizacao: float = np.nan  # dias da infecção até o set point

    # Atalhos -----------------------------------------------------------
    @property
    def x(self):
        return self.y[0]

    @property
    def v1(self):
        return self.y[3]

    @property
    def v2(self):
        return self.y[4]

    @property
    def carga_total(self):
        return self.y[3] + self.y[4]

    @property
    def fracao_resistente(self):
        tot = self.carga_total
        return np.divide(self.v2, tot, out=np.zeros_like(tot), where=tot > 0)

    # Métricas ----------------------------------------------------------
    def metricas(self, limite=LIMITE_DETECCAO, rebote=0.1):
        """Resumo numérico da simulação.

        limite : carga (vírus/µL) abaixo da qual o vírus é "indetectável".
        rebote : o rebote ocorre quando, depois do mínimo, a carga total volta
                 a ser >= rebote × carga do set point.
        """
        V = self.carga_total
        V0 = V[0]
        i_min = int(np.argmin(V))
        depois = np.nonzero((np.arange(len(V)) > i_min) & (V >= rebote * V0))[0]
        domina = np.nonzero(self.v2 > self.v1)[0]
        R1_sem, R2_sem = mod.numeros_de_reproducao(self.base)
        R1_com, R2_com = mod.numeros_de_reproducao(self.parametros[0])
        sp = self.set_point
        return dict(
            dias_ate_estabilizar=self.dia_estabilizacao,
            R1_sem_droga=R1_sem, R2_sem_droga=R2_sem,
            R1_com_droga=R1_com, R2_com_droga=R2_com,
            x_set_point=sp[0], v1_set_point=sp[3], v2_set_point=sp[4],
            fracao_resistente_inicial=sp[4] / (sp[3] + sp[4]),
            carga_minima=V[i_min],
            dia_carga_minima=self.t[i_min],
            queda_log10=np.log10(V0 / V[i_min]),
            indetectavel=bool(V[i_min] < limite),
            dia_rebote=self.t[depois[0]] if len(depois) else np.nan,
            dia_resistente_domina=self.t[domina[0]] if len(domina) else np.nan,
            carga_final=V[-1],
            fracao_resistente_final=self.fracao_resistente[-1],
            x_final=self.x[-1],
            sucesso=bool(V[-1] < limite),
        )


def integrar(p, estado, dias, pontos=2000):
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
    msg = (f"não estabilizou em {c.dias_max:g} dias; ainda acima da tolerância: "
           f"{', '.join(acima)}. Afrouxe as tolerâncias ou aumente dias_max.")
    if c.se_nao_estabilizar == "aviso":
        warnings.warn(msg)
        return T, Y, np.nan
    raise RuntimeError(msg)


def obter_set_point(p, modo="simulado", criterio=None):
    """Estado sem droga no equilíbrio.

    modo="simulado": integra a partir da condição inicial do enunciado até o
                     critério de estabilização (como o enunciado pede);
    modo="analitico": usa modelo.equilibrio (muito mais rápido, útil nas
                      varreduras; os dois coincidem — ver tests/).
    """
    if modo == "analitico":
        return mod.equilibrio(p)
    if modo != "simulado":
        raise ValueError("modo deve ser 'simulado' ou 'analitico'")
    _, y, _ = estabilizar(p, criterio)
    return y[:, -1]


def simular(fases, base=None, set_point="simulado", pontos_por_fase=2000,
            criterio=None):
    """Leva o paciente ao set point e aplica as fases em sequência.

    fases     : lista de Fase (ou uma única Fase).
    base      : alterações dos parâmetros sem droga (ex.: dict(k2=80, j12=1e-4)).
                A droga deve vir nas fases, não aqui.
    set_point : "simulado" (infecção -> estabilização, guardada em t_pre/y_pre)
                ou "analitico" (começa direto no equilíbrio calculado).
    criterio  : CriterioEstabilizacao usado no modo "simulado".
    """
    if isinstance(fases, Fase):
        fases = [fases]
    base = dict(base or {})
    p_base = mod.parametros(**base)
    t_pre = y_pre = None
    dia_est = np.nan
    if set_point == "simulado":
        t_pre, y_pre, dia_est = estabilizar(p_base, criterio)
        t_pre = t_pre - t_pre[-1]  # termina em 0 = início da terapia
        estado = y_pre[:, -1]
    else:
        estado = obter_set_point(p_base, set_point)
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
                     set_point=sp, fases=list(fases), parametros=params,
                     base=p_base, t_pre=t_pre, y_pre=y_pre,
                     dia_estabilizacao=dia_est)
