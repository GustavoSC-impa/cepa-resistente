"""Saída padronizada: gráfico + tabela de valores, organizada pelas perguntas.

    from relatorio import Limiares, relatorio, comparar
    lim = Limiares(limite_deteccao=0.05, rebote=0.1, coexistencia=0.01)
    relatorio(res, lim)                 # gráfico + parâmetros + valores
    comparar(rodadas, lim)              # uma linha por rodada (variacao.py)

Os limiares definem "sucesso", "rebote" e "coexistência"; são escolhas do
grupo e devem ser declarados no artigo.
"""

from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import figuras as fig
import modelo as mod


@dataclass
class Limiares:
    """Definições usadas na tabela.

    limite_deteccao : carga total (vírus/µL) abaixo da qual a terapia é
                      considerada um sucesso no fim do tratamento.
    rebote          : a carga "rebota" quando, depois do mínimo, volta a ser
                      >= rebote × carga do set point.
    coexistencia    : as variantes coexistem se a minoritária for >= essa
                      fração da carga total no fim do tratamento.
    """
    limite_deteccao: float = 0.05
    rebote: float = 0.1
    coexistencia: float = 0.01


# (pergunta, nome na tabela) de cada grandeza, na ordem do relatório
PERGUNTAS = {
    "1. resistente antes da terapia": [
        "dias até estabilizar (sem droga)",
        "y2 no set point",
        "v2 no set point",
        "fração resistente no set point",
    ],
    "2. carga viral após a terapia": [
        "carga total no set point",
        "carga total mínima",
        "dia da carga mínima",
        "queda (log10)",
        "dia em que a resistente domina",
        "dia do rebote",
        "x final",
        "y1 final",
        "y2 final",
        "v1 final",
        "v2 final",
        "carga total final",
    ],
    "3. sucesso do tratamento": [
        "R1 sem droga",
        "R2 sem droga",
        "R1 com droga",
        "R2 com droga",
        "carga final / carga no set point",
        "sucesso (carga final < limite de detecção)",
    ],
    "4. coexistência": [
        "fração resistente final",
        "coexistem (minoritária >= limiar)",
        "fração resistente no equilíbrio com droga",
        "equilíbrio com droga é estável",
    ],
}


def _primeiro(t, condicao):
    i = np.nonzero(condicao)[0]
    return float(t[i[0]]) if len(i) else np.nan


def valores(res, limiares=None):
    """Dicionário {grandeza: valor} de uma simulação (mesmos nomes de PERGUNTAS)."""
    lim = limiares or Limiares()
    sp = res.set_point
    V = res.y[3] + res.y[4]
    V0 = sp[3] + sp[4]
    i_min = int(np.argmin(V))
    apos_min = np.arange(len(V)) > i_min
    fim = res.y[:, -1]
    V_fim = fim[3] + fim[4]
    frac_fim = fim[4] / V_fim

    p_com = res.parametros[0]          # parâmetros da primeira fase (terapia)
    R1_sem, R2_sem = mod.numeros_de_reproducao(res.base)
    R1_com, R2_com = mod.numeros_de_reproducao(p_com)
    eq = mod.equilibrio(p_com)
    eq_total = eq[3] + eq[4]

    return {
        "dias até estabilizar (sem droga)": res.dia_estabilizacao,
        "y2 no set point": sp[2],
        "v2 no set point": sp[4],
        "fração resistente no set point": sp[4] / V0,

        "carga total no set point": V0,
        "carga total mínima": V[i_min],
        "dia da carga mínima": res.t[i_min],
        "queda (log10)": np.log10(V0 / V[i_min]),
        "dia em que a resistente domina": _primeiro(res.t, res.y[4] > res.y[3]),
        "dia do rebote": _primeiro(res.t, apos_min & (V >= lim.rebote * V0)),
        "x final": fim[0],
        "y1 final": fim[1],
        "y2 final": fim[2],
        "v1 final": fim[3],
        "v2 final": fim[4],
        "carga total final": V_fim,

        "R1 sem droga": R1_sem,
        "R2 sem droga": R2_sem,
        "R1 com droga": R1_com,
        "R2 com droga": R2_com,
        "carga final / carga no set point": V_fim / V0,
        "sucesso (carga final < limite de detecção)": bool(V_fim < lim.limite_deteccao),

        "fração resistente final": frac_fim,
        "coexistem (minoritária >= limiar)": bool(min(frac_fim, 1 - frac_fim)
                                                  >= lim.coexistencia),
        "fração resistente no equilíbrio com droga":
            eq[4] / eq_total if eq_total > 0 else np.nan,
        "equilíbrio com droga é estável":
            bool(np.all(mod.autovalores(eq, p_com).real < 0)),
    }


def tabela_parametros(res):
    """Todos os parâmetros do modelo: sem droga e em cada fase do tratamento."""
    colunas = {"sem droga": res.base}
    for i, (fase, p) in enumerate(zip(res.fases, res.parametros)):
        colunas[fase.nome or f"fase {i + 1}"] = p
    df = pd.DataFrame(colunas)
    df.index.name = "parâmetro"
    return df


def tabela(res, limiares=None):
    """Tabela (pergunta, grandeza) -> valor de uma simulação."""
    v = valores(res, limiares)
    linhas = [(p, g, v[g]) for p, gs in PERGUNTAS.items() for g in gs]
    df = pd.DataFrame(linhas, columns=["pergunta", "grandeza", "valor"])
    return df.set_index(["pergunta", "grandeza"])


def _formatar(x):
    if isinstance(x, (bool, np.bool_)):
        return "sim" if x else "não"
    if isinstance(x, (float, np.floating)) and np.isnan(x):
        return "—"
    return f"{x:.4g}"


def _mostrar(df):
    try:
        from IPython.display import display
        display(df.style.format(_formatar))
    except ImportError:
        print(df.map(_formatar).to_string())


def relatorio(res, limiares=None, titulo=None):
    """Mostra o gráfico, a tabela de parâmetros e a de valores; devolve a de valores."""
    fig.variaveis(res, titulo=titulo)
    plt.show()
    _mostrar(tabela_parametros(res))
    df = tabela(res, limiares)
    _mostrar(df)
    return df


def comparar(rodadas, limiares=None):
    """Uma linha por rodada de variacao.variar: parâmetros variados + valores."""
    linhas = []
    for parametros, res in rodadas:
        linhas.append({**parametros, **valores(res, limiares)})
    return pd.DataFrame(linhas)
