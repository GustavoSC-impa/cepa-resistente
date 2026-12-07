"""Variação de parâmetros: roda a simulação completa para cada combinação.

Exemplo:
    from variacao import variar
    rodadas = variar({"k2": [90, 80, 70]}, droga=dict(m1=0.1), dias=400)
    for valores, res in rodadas:
        print(valores, res.y[:, -1])

Parâmetros de droga (m1, m2, n1, n2) variados entram na fase de terapia; os
demais (k2, j12, j21, ...) mudam o paciente desde a infecção.
Com mais de um parâmetro, roda todas as combinações.
"""

import itertools

from simulacao import Fase, simular

PARAMETROS_DROGA = {"m1", "m2", "n1", "n2"}


def variar(variacoes, droga, dias, base=None, criterio=None, pontos=2000):
    """Retorna uma lista de (valores, Resultado), uma por combinação.

    variacoes : {nome_do_parametro: lista_de_valores}
    droga     : alterações da fase de terapia (ex.: dict(m1=0.1))
    dias      : duração da terapia
    base      : alterações do paciente (valem desde a infecção)
    criterio  : CriterioEstabilizacao da fase sem droga
    """
    nomes = list(variacoes)
    rodadas = []
    for combinacao in itertools.product(*(variacoes[n] for n in nomes)):
        valores = dict(zip(nomes, combinacao))
        b, d = dict(base or {}), dict(droga)
        for nome, valor in valores.items():
            (d if nome in PARAMETROS_DROGA else b)[nome] = valor
        res = simular([Fase(dias, d, "terapia")], base=b, criterio=criterio,
                      pontos_por_fase=pontos)
        rodadas.append((valores, res))
    return rodadas
