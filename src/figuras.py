"""Gráficos (matplotlib)."""

import matplotlib.pyplot as plt
import numpy as np

import simulacao as sim

# Esquema de cores das variáveis, usado por TODAS as visualizações.
# Para mudar em todo lugar: figuras.CORES_VARIAVEIS.update(x="#...", ...)
CORES_VARIAVEIS = dict(
    x="#008a17",    # verde   — células CD4+ não infectadas
    y1="#257de0",   # azul    — células infectadas pela normal
    y2="#f47230",   # laranja — células infectadas pela resistente
    v1="#6a4ce2",   # violeta — vírus normal
    v2="#ec4647",   # vermelho — vírus resistente
    total="#191919",  # preto — carga viral total (v1 + v2)
)
ROTULOS_VARIAVEIS = dict(x="$x$", y1="$y_1$", y2="$y_2$", v1="$v_1$", v2="$v_2$",
                         total="total ($v_1+v_2$)")
COR_REFERENCIA = "#666666"  # linhas de marcação (infecção, terapia)

def variaveis(res, cores=None, log=True, dias_sem_infeccao=30, titulo=None):
    """x, y1, y2, v1, v2 e a carga viral total (v1 + v2) no tempo, num único gráfico.

    cores : dicionário {variável: cor}; por padrão, CORES_VARIAVEIS.
    log   : eixo y em escala log (as variáveis vão de ~1e-5 a ~1e4).
    dias_sem_infeccao : trecho de referência antes da infecção (paciente
            saudável: x no valor inicial, sem células infectadas nem vírus).
    Linhas tracejadas: infecção e início da terapia (t = 0).
    """
    cores = {**CORES_VARIAVEIS, **(cores or {})}
    y_terapia = res.y.copy()
    i_elim = sim.indice_eliminacao(res)
    if i_elim is not None:  # vírus eliminado: corta y1, y2, v1, v2 a partir daí
        y_terapia[1:, i_elim:] = np.nan
    t = np.concatenate([res.t_pre, res.t[1:]])
    y = np.concatenate([res.y_pre, y_terapia[:, 1:]], axis=1)
    t_infeccao = res.t_pre[0]
    if dias_sem_infeccao > 0:
        saudavel = np.array([res.y_pre[0, 0], 0, 0, 0, 0])
        t = np.concatenate([[t_infeccao - dias_sem_infeccao, t_infeccao], t])
        y = np.concatenate([np.column_stack([saudavel, saudavel]), y], axis=1)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    # total por baixo e mais grossa: aparece onde difere de v1 e de v2
    ax.plot(t, y[3] + y[4], color=cores["total"], lw=4,
            label=ROTULOS_VARIAVEIS["total"], zorder=1)
    for nome, serie in zip(["x", "y1", "y2", "v1", "v2"], y):
        ax.plot(t, serie, color=cores[nome], lw=1.6, label=ROTULOS_VARIAVEIS[nome],
                zorder=2)
    if log:
        ax.set_yscale("log")
        if i_elim is not None:  # mostra a queda até o limiar
            ax.set_ylim(bottom=0.3 * sim.LIMIAR_ELIMINACAO)
        else:  # garante que o valor final de todas apareça
            finais = y[:, -1][y[:, -1] > 0]
            ax.set_ylim(bottom=min(1e-4, 0.3 * finais.min()) if len(finais) else 1e-4)
    ax.axvline(0, color=COR_REFERENCIA, ls="--", lw=1)
    ax.axvline(t_infeccao, color=COR_REFERENCIA, ls="--", lw=1)
    ax.text(t_infeccao, ax.get_ylim()[1], " infecção", ha="left", va="top",
            fontsize=9, color=COR_REFERENCIA)
    ax.set_xlabel("dias desde o início da terapia")
    ax.set_ylabel("por µL")
    ax.legend(frameon=False, ncol=6, loc="upper center", bbox_to_anchor=(0.5, 1.12))
    if titulo:
        ax.set_title(titulo, pad=28)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- grades
# Cada ponto de uma grade é uma simulação completa (variacao.variar).
# Forma: desfecho da terapia; cor (viridis): dias até a inversão (v2 > v1), na
# escala do menor ao maior dia da grade; sem inversão, cor máxima.

MARCADORES = (("o", "normal", "normal domina"),
              ("s", "resistente", "resistente domina"),
              ("X", "eliminado", "vírus eliminado"))

ROTULOS_GRADE = dict(
    j12="$j_{12}$ (1/dia)",
    j21="$j_{21}$ (1/dia)",
    custo="custo de aptidão (%)",
    m1="eficácia da droga na infecção da normal ($1 - m_1$)",
    m2="eficácia da droga na infecção da resistente ($1 - m_2$)",
    n1="eficácia da droga na produção da normal ($1 - n_1$)",
    n2="eficácia da droga na produção da resistente ($1 - n_2$)",
)
FORMATO_GRADE = dict(j12="{:.0e}", j21="{:.0e}", custo="{:.0f}",
                     m1="{:g}", m2="{:g}", n1="{:g}", n2="{:g}")

COR_GRADE = "#777777"  # linhas da grade
LARGURA_GRADE = 1.2


def _valor_grade(res, nome):
    """Valor de um eixo: custo em % (1 − k2/k1), droga como eficácia (1 − m, 1 − n)."""
    if nome == "custo":
        return 100 * (1 - res.base["k2"] / res.base["k1"])
    if nome in ("m1", "m2", "n1", "n2"):
        return round(1 - res.terapia[nome], 10)
    return res.base[nome]


def _dados_grade(rodadas, eixos, manter):
    """Posições (índice do valor em cada eixo), rótulos, cores, desfechos e escala."""
    valores = [np.array([_valor_grade(res, e) for _, res in rodadas]) for e in eixos]
    unicos = [np.unique(v) for v in valores]  # eixos completos, mesmo com `manter`
    if manter is not None:
        ok = np.array([bool(manter(v)) for v, _ in rodadas])
        rodadas = [r for r, k in zip(rodadas, ok) if k]
        valores = [v[ok] for v in valores]
    posicoes = [np.searchsorted(u, v) for u, v in zip(unicos, valores)]
    rotulos = [[FORMATO_GRADE[e].format(x) for x in u] for e, u in zip(eixos, unicos)]

    dia = np.array([np.nan if (d := sim.dia_da_inversao(res)) is None else d
                    for _, res in rodadas])
    fim = np.array([sim.desfecho(res) for _, res in rodadas])
    if np.all(np.isnan(dia)):
        escala, cor = plt.Normalize(0, 1), np.ones_like(dia)
    else:
        escala = plt.Normalize(np.nanmin(dia), np.nanmax(dia))
        cor = np.where(np.isnan(dia), np.nanmax(dia), dia)
    return posicoes, rotulos, cor, fim, escala


def _pontos(ax, posicoes, cor, fim, escala, tamanho, **extra):
    """Desenha os pontos com a forma de cada desfecho; devolve a legenda."""
    legenda = []
    for marcador, categoria, nome in MARCADORES:
        filtro = fim == categoria
        if filtro.any():
            ax.scatter(*(p[filtro] for p in posicoes), c=cor[filtro], cmap="viridis",
                       norm=escala, marker=marcador, s=tamanho, **extra)
        legenda.append(plt.Line2D([], [], ls="", marker=marcador, ms=10,
                                  color="gray", label=nome))
    return legenda


def grade_2d(rodadas, eixo_x, eixo_y, titulo=None, manter=None):
    """Grade 2D de dois parâmetros: "j12", "j21", "custo" ou "m1", "m2", "n1", "n2".

    manter: função (valores variados) -> bool; os pontos em que ela dá False
    não são desenhados, mas os eixos continuam com todos os valores da grade.
    """
    posicoes, rotulos, cor, fim, escala = _dados_grade(rodadas, (eixo_x, eixo_y), manter)

    fig, ax = plt.subplots(figsize=(8, 6.5))
    for eixo, r in zip((ax.xaxis, ax.yaxis), rotulos):
        eixo.set_ticks(range(len(r)), labels=r)
    ax.grid(True, color=COR_GRADE, lw=LARGURA_GRADE, zorder=0)
    ax.set_axisbelow(True)
    legenda = _pontos(ax, posicoes, cor, fim, escala, tamanho=250, zorder=2)
    ax.set_xlim(-0.5, len(rotulos[0]) - 0.5)
    ax.set_ylim(-0.5, len(rotulos[1]) - 0.5)
    ax.set_xlabel(ROTULOS_GRADE[eixo_x])
    ax.set_ylabel(ROTULOS_GRADE[eixo_y])
    ax.legend(handles=legenda, loc="lower left", bbox_to_anchor=(0, 1.01), ncol=3,
              frameon=False)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=escala, cmap="viridis"), ax=ax)
    cb.set_label("dias até a inversão")
    if titulo:
        ax.set_title(titulo, pad=32)
    return fig


def grade_3d(rodadas, eixo_x="j12", eixo_y="j21", eixo_z="custo", titulo=None):
    """Grade 3D de três parâmetros (mesmos nomes de grade_2d), com linhas
    ligando os pontos da grade."""
    eixos = (eixo_x, eixo_y, eixo_z)
    posicoes, rotulos, cor, fim, escala = _dados_grade(rodadas, eixos, None)

    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(projection="3d")
    n = [len(r) for r in rotulos]
    linha = dict(color=COR_GRADE, lw=LARGURA_GRADE, zorder=0)
    for i in range(n[0]):
        for j in range(n[1]):
            ax.plot([i, i], [j, j], [0, n[2] - 1], **linha)
        for k in range(n[2]):
            ax.plot([i, i], [0, n[1] - 1], [k, k], **linha)
    for j in range(n[1]):
        for k in range(n[2]):
            ax.plot([0, n[0] - 1], [j, j], [k, k], **linha)

    legenda = _pontos(ax, posicoes, cor, fim, escala, tamanho=120, depthshade=False)
    for eixo, r in zip((ax.xaxis, ax.yaxis, ax.zaxis), rotulos):
        eixo.set_ticks(range(len(r)), labels=r)
    ax.set_xlabel(ROTULOS_GRADE[eixo_x], labelpad=10)
    ax.set_ylabel(ROTULOS_GRADE[eixo_y], labelpad=10)
    ax.set_zlabel(ROTULOS_GRADE[eixo_z])
    ax.legend(handles=legenda, loc="upper left")
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=escala, cmap="viridis"), ax=ax,
                      shrink=0.6, pad=0.1)
    cb.set_label("dias até a inversão")
    if titulo:
        ax.set_title(titulo)
    return fig
