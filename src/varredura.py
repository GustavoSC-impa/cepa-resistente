"""Varreduras de parâmetros (1D ou grade 2D) sobre o protocolo de tratamento.

Exemplo:
    from varredura import varrer, salvar_csv
    linhas = varrer({"k2": [100, 90, 80, 70], "m1": [0.5, 0.1, 0.01]},
                    droga=dict(m1=0.1), dias=400)
    salvar_csv(linhas, "resultados/k2_m1.csv")

Regra: parâmetros da droga (m1, m2, n1, n2) varridos entram na fase de
terapia; os demais (k2, j12, j21, ...) mudam o paciente desde antes da
terapia (e portanto o set point).
"""

import csv
import itertools
from pathlib import Path

import numpy as np

from simulacao import Fase, simular

PARAMETROS_DROGA = {"m1", "m2", "n1", "n2"}


def varrer(eixos, droga, dias=400, base=None, set_point="analitico",
           pontos=1500, metricas_kw=None, criterio=None):
    """Roda o protocolo "set point -> terapia" para cada combinação.

    eixos   : {nome_do_parametro: lista_de_valores}; com 2+ eixos faz a grade.
    droga   : alterações da fase de terapia (ex.: dict(m1=0.1)).
    base    : alterações do paciente sem droga.
    set_point : "analitico" (rápido) ou "simulado" (infecção -> estabilização
                pelo `criterio`, como o enunciado pede).
    Retorna uma lista de dicionários (valores varridos + métricas).
    """
    nomes = list(eixos)
    linhas = []
    for valores in itertools.product(*(eixos[n] for n in nomes)):
        b = dict(base or {})
        d = dict(droga)
        for n, v in zip(nomes, valores):
            (d if n in PARAMETROS_DROGA else b)[n] = v
        res = simular([Fase(dias, d, "terapia")], base=b, set_point=set_point,
                      pontos_por_fase=pontos, criterio=criterio)
        linha = dict(zip(nomes, valores))
        linha.update(res.metricas(**(metricas_kw or {})))
        linhas.append(linha)
    return linhas


def coluna(linhas, nome):
    return np.array([l[nome] for l in linhas], dtype=float)


def grade(linhas, eixo_x, eixo_y, metrica):
    """Reorganiza uma varredura 2D em matriz (linhas = eixo_y, colunas = eixo_x)."""
    xs = sorted({l[eixo_x] for l in linhas})
    ys = sorted({l[eixo_y] for l in linhas})
    Z = np.full((len(ys), len(xs)), np.nan)
    for l in linhas:
        Z[ys.index(l[eixo_y]), xs.index(l[eixo_x])] = float(l[metrica])
    return np.array(xs), np.array(ys), Z


def salvar_csv(linhas, caminho):
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    with open(caminho, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)
    return caminho
