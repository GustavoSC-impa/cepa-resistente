"""Framework de simulação: protocolos de tratamento em fases e métricas.

Um protocolo é uma sequência de fases; cada fase dura um certo número de dias
e altera parâmetros (por exemplo, liga a droga). Antes da primeira fase o
paciente é levado ao set point (equilíbrio sem droga).

Exemplo:
    from simulacao import Fase, simular
    res = simular([Fase(400, dict(m1=0.1), "terapia")])
    print(res.metricas())

Tempo: t = 0 é o início da primeira fase (início da terapia).
"""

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


def obter_set_point(p, modo="simulado", dias=5000):
    """Estado sem droga no equilíbrio.

    modo="simulado": integra a partir da condição inicial do enunciado
                     (como o enunciado pede);
    modo="analitico": usa modelo.equilibrio (muito mais rápido, útil nas
                      varreduras; os dois coincidem — ver tests/).
    """
    if modo == "analitico":
        return mod.equilibrio(p)
    if modo != "simulado":
        raise ValueError("modo deve ser 'simulado' ou 'analitico'")
    _, y = integrar(p, ESTADO_INICIAL, dias, pontos=2)
    return y[:, -1]


def simular(fases, base=None, set_point="simulado", pontos_por_fase=2000):
    """Leva o paciente ao set point e aplica as fases em sequência.

    fases : lista de Fase (ou uma única Fase).
    base  : alterações dos parâmetros sem droga (ex.: dict(k2=80, j12=1e-4)).
            A droga deve vir nas fases, não aqui.
    """
    if isinstance(fases, Fase):
        fases = [fases]
    base = dict(base or {})
    p_base = mod.parametros(**base)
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
                     base=p_base)
