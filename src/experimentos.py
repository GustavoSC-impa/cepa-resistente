"""Experimentos do projeto: gera figuras/ e resultados/.

Uso:
    python src/experimentos.py            # tudo
    python src/experimentos.py tratamento # só um experimento
Experimentos: tratamento, varreduras, mapa, tipo_droga

Os valores em CONFIGURAÇÃO são EXEMPLOS: o grupo deve definir e justificar
(cenário de droga, faixas e conversão da taxa de mutação).
"""

import sys
import time
from pathlib import Path

import numpy as np

import figuras as fig
import modelo as mod
from simulacao import Fase, simular
from varredura import salvar_csv, varrer

RAIZ = Path(__file__).resolve().parent.parent
FIG = RAIZ / "figuras"
RES = RAIZ / "resultados"

# ---------------------------------------------------------------- CONFIGURAÇÃO
DIAS_TERAPIA = 400
DROGA = dict(m1=0.1)             # droga na infecção da normal, eficácia 90%
PARAM_EFICACIA = "m1"            # constante da droga usada nas varreduras
EFICACIAS = np.linspace(0.5, 0.99, 15)          # faixa do enunciado
EFICACIAS_MAPA = np.linspace(0.0, 0.99, 34)     # inclui ε < custo (fronteira)
PONTOS = 4000                                   # resolução temporal das varreduras
K2 = np.linspace(100, 70, 13)                   # custo de 0% a 30%
J12 = np.logspace(np.log10(5e-5), np.log10(5e-4), 10)  # mutação [1/dia]
# -----------------------------------------------------------------------------


def salvar(figura, nome):
    FIG.mkdir(exist_ok=True)
    caminho = FIG / nome
    figura.savefig(caminho)
    print(f"  figura: {caminho.relative_to(RAIZ)}")


def exp_tratamento():
    """Set point -> terapia: carga total e por variante."""
    res = simular([Fase(DIAS_TERAPIA, DROGA, "terapia")])
    for k, v in res.metricas().items():
        print(f"  {k:28s} {v:.4g}" if isinstance(v, float) else f"  {k:28s} {v}")
    salvar(fig.tratamento(res, titulo=f"Terapia iniciada no set point — {DROGA}"),
           "tratamento.png")


def exp_varreduras():
    """Efeito de eficácia, custo de aptidão e taxa de mutação (1D)."""
    metricas = ["fracao_resistente_inicial", "queda_log10", "dia_rebote",
                "carga_final"]
    rotulos = ["fração resistente antes", "queda da carga (log10)",
               "dia do rebote", "carga final (por µL)"]

    # a eficácia não muda o set point; no lugar da fração inicial, mostra
    # quando a resistente passa a dominar
    linhas = varrer({PARAM_EFICACIA: 1 - EFICACIAS}, DROGA, DIAS_TERAPIA,
                    pontos=PONTOS)
    for l in linhas:
        l["eficacia"] = 1 - l[PARAM_EFICACIA]
    salvar_csv(linhas, RES / "varredura_eficacia.csv")
    salvar(fig.varredura_1d(linhas, "eficacia",
                            ["dia_resistente_domina"] + metricas[1:],
                            "eficácia ε",
                            ["dia em que a resistente domina"] + rotulos[1:]),
           "varredura_eficacia.png")

    linhas = varrer({"k2": K2}, DROGA, DIAS_TERAPIA, pontos=PONTOS)
    for l in linhas:
        l["custo"] = 1 - l["k2"] / mod.BASE["k1"]
    salvar_csv(linhas, RES / "varredura_custo.csv")
    salvar(fig.varredura_1d(linhas, "custo", metricas, "custo de aptidão (1 − k2/k1)",
                            rotulos, log_y={"fracao_resistente_inicial",
                                            "carga_final"}),
           "varredura_custo.png")

    linhas = varrer({"j12": J12}, DROGA, DIAS_TERAPIA, pontos=PONTOS)
    salvar_csv(linhas, RES / "varredura_mutacao.csv")
    salvar(fig.varredura_1d(linhas, "j12", metricas, "j12 (1/dia)", rotulos,
                            log_x=True, log_y={"fracao_resistente_inicial"}),
           "varredura_mutacao.png")


def exp_mapa():
    """Grade eficácia × custo: quem domina no fim da terapia."""
    linhas = varrer({PARAM_EFICACIA: 1 - EFICACIAS_MAPA, "k2": K2}, DROGA,
                    DIAS_TERAPIA)
    for l in linhas:
        l["eficacia"] = 1 - l[PARAM_EFICACIA]
        l["custo"] = 1 - l["k2"] / mod.BASE["k1"]
    salvar_csv(linhas, RES / "mapa_eficacia_custo.csv")
    # fronteira R1 = R2 (droga só na normal): 1 − ε = 1 − custo  ->  ε = custo
    c = np.linspace(0, 0.3, 50)
    salvar(fig.mapa(linhas, "eficacia", "custo", "fracao_resistente_final",
                    "eficácia ε", "custo de aptidão",
                    "fração resistente ao fim da terapia", curva=(c, c)),
           "mapa_eficacia_custo.png")


def exp_tipo_droga():
    """Mesma eficácia agindo na infecção (m1) ou na produção (n1)."""
    ef = 1 - DROGA.get(PARAM_EFICACIA, 0.1)
    for nome, d in [("infeccao_m1", dict(m1=1 - ef)),
                    ("producao_n1", dict(n1=1 - ef)),
                    ("ambas_m1_n1", dict(m1=1 - ef, n1=1 - ef))]:
        res = simular([Fase(DIAS_TERAPIA, d, "terapia")])
        m = res.metricas()
        print(f"  {nome:12s} queda={m['queda_log10']:.2f} log  "
              f"mínimo no dia {m['dia_carga_minima']:.1f}  "
              f"rebote no dia {m['dia_rebote']:.1f}")
        salvar(fig.tratamento(res, titulo=f"Droga: {d}"), f"tipo_droga_{nome}.png")


EXPERIMENTOS = dict(tratamento=exp_tratamento, varreduras=exp_varreduras,
                    mapa=exp_mapa, tipo_droga=exp_tipo_droga)

if __name__ == "__main__":
    escolhidos = sys.argv[1:] or list(EXPERIMENTOS)
    for nome in escolhidos:
        print(f"== {nome}")
        t0 = time.time()
        EXPERIMENTOS[nome]()
        print(f"  ({time.time() - t0:.1f} s)")
