"""Saída padronizada: gráfico + parâmetros + tabela de valores pelas perguntas.

    from relatorio import relatorio, comparar
    relatorio(res)          # gráfico + parâmetros + valores de uma simulação
    comparar(rodadas)       # uma linha por rodada (variacao.py)
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import figuras as fig
import modelo as mod
import simulacao as sim

# grandezas de cada pergunta do enunciado, na ordem do relatório
PERGUNTAS = {
    "1. resistente antes da terapia": [
        "y2 no set point",
        "v2 no set point",
        "fração resistente no set point",
    ],
    "2. carga viral após a terapia": [
        "carga total no set point",
        "carga total mínima",
        "dia da carga mínima",
        "x final",
        "y1 final",
        "y2 final",
        "v1 final",
        "v2 final",
        "carga total final",
    ],
    "3. número de reprodução": [
        "R1 sem droga",
        "R2 sem droga",
        "R1 com droga",
        "R2 com droga",
    ],
    "4. coexistência": [
        "fração resistente final",
        "fração resistente no equilíbrio com droga",
        "equilíbrio com droga é estável",
    ],
}


def valores(res):
    """Dicionário {grandeza: valor} de uma simulação (mesmos nomes de PERGUNTAS)."""
    sp = res.set_point
    y = res.y.copy()
    i_elim = sim.indice_eliminacao(res)
    if i_elim is not None:  # vírus eliminado: abaixo do limiar conta como zero
        y[1:, i_elim:] = 0.0
    V = y[3] + y[4]
    V0 = sp[3] + sp[4]
    i_min = int(np.argmin(V))
    fim = y[:, -1]
    V_fim = fim[3] + fim[4]

    R1_sem, R2_sem = mod.numeros_de_reproducao(res.base)
    R1_com, R2_com = mod.numeros_de_reproducao(res.terapia)
    eq = mod.equilibrio(res.terapia)
    eq_total = eq[3] + eq[4]

    return {
        "y2 no set point": sp[2],
        "v2 no set point": sp[4],
        "fração resistente no set point": sp[4] / V0,

        "carga total no set point": V0,
        "carga total mínima": V[i_min],
        "dia da carga mínima": res.t[i_min],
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

        "fração resistente final": fim[4] / V_fim if V_fim > 0 else np.nan,
        "fração resistente no equilíbrio com droga":
            eq[4] / eq_total if eq_total > 0 else np.nan,
        "equilíbrio com droga é estável":
            bool(np.all(mod.autovalores(eq, res.terapia).real < 0)),
    }


def tabela(res):
    """Tabela (pergunta, grandeza) -> valor de uma simulação."""
    v = valores(res)
    linhas = [(p, g, v[g]) for p, gs in PERGUNTAS.items() for g in gs]
    df = pd.DataFrame(linhas, columns=["pergunta", "grandeza", "valor"])
    return df.set_index(["pergunta", "grandeza"])


def tabela_parametros(res):
    """Todos os parâmetros do modelo: sem droga e na terapia."""
    df = pd.DataFrame({"sem droga": res.base, "terapia": res.terapia})
    df.index.name = "parâmetro"
    return df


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


def relatorio(res, titulo=None):
    """Mostra o gráfico, a tabela de parâmetros e a de valores; devolve a de valores."""
    fig.variaveis(res, titulo=titulo)
    plt.show()
    _mostrar(tabela_parametros(res))
    df = tabela(res)
    _mostrar(df)
    return df


def comparar(rodadas):
    """Uma linha por rodada de variacao.variar: parâmetros variados + valores."""
    return pd.DataFrame([{**parametros, **valores(res)} for parametros, res in rodadas])
