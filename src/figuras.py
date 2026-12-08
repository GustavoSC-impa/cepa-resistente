"""Gráficos (matplotlib)."""

import matplotlib.pyplot as plt
import numpy as np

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

# Carga viral total (v1 + v2, vírus/µL) abaixo da qual o vírus é considerado
# eliminado. Abaixo disso as curvas são cortadas e a inversão não é contada.
# Para mudar em todo lugar: figuras.LIMIAR_ELIMINACAO = ...
LIMIAR_ELIMINACAO = 1e-10


def indice_eliminacao(res):
    """Índice (em res.t) em que a carga total cai abaixo do limiar; None se não cair."""
    i = np.nonzero(res.y[3] + res.y[4] < LIMIAR_ELIMINACAO)[0]
    return int(i[0]) if len(i) else None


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
    i_elim = indice_eliminacao(res)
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
            ax.set_ylim(bottom=0.3 * LIMIAR_ELIMINACAO)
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


# forma de cada desfecho nas grades
MARCADORES = (("o", "normal", "normal domina"),
              ("s", "resistente", "resistente domina"),
              ("X", "eliminado", "vírus eliminado"))


def grade_3d(rodadas, titulo=None):
    """Grade 3D: x = j12, y = j21, z = custo de aptidão (1 − k2/k1).

    Os pontos ficam igualmente espaçados, só nos valores simulados; as marcas
    dos eixos mostram esses valores.
    Forma: quem domina no fim da terapia (bolinha = normal, quadrado =
    resistente) ou X se o vírus foi eliminado (carga < LIMIAR_ELIMINACAO).
    Cor (viridis): dias desde o início da terapia até a inversão (v2 > v1), na
    escala do menor ao maior dia de inversão da grade. Sem inversão: cor máxima.
    """
    J12, J21, CUSTO, DIA, FIM = [], [], [], [], []
    for _, res in rodadas:
        p = res.base
        J12.append(p["j12"])
        J21.append(p["j21"])
        CUSTO.append(100 * (1 - p["k2"] / p["k1"]))
        dia = dia_da_inversao(res)
        DIA.append(np.nan if dia is None else dia)
        FIM.append(desfecho(res))
    DIA, FIM = np.array(DIA), np.array(FIM)
    if np.all(np.isnan(DIA)):
        escala = plt.Normalize(0, 1)
        C = np.ones_like(DIA)
    else:
        escala = plt.Normalize(np.nanmin(DIA), np.nanmax(DIA))
        C = np.where(np.isnan(DIA), np.nanmax(DIA), DIA)

    # posição = índice do valor na grade (pontos igualmente espaçados)
    posicoes, rotulos = [], []
    for valores, formato in ((J12, "{:.0e}"), (J21, "{:.0e}"), (CUSTO, "{:.0f}")):
        unicos = np.unique(valores)
        posicoes.append(np.searchsorted(unicos, valores))
        rotulos.append([formato.format(v) for v in unicos])
    X, Y, Z = posicoes

    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(projection="3d")
    # linhas finas ligando os pontos da grade
    n = [len(r) for r in rotulos]
    for i in range(n[0]):
        for j in range(n[1]):
            ax.plot([i, i], [j, j], [0, n[2] - 1], color="#777777", lw=1.2, zorder=0)
    for i in range(n[0]):
        for k in range(n[2]):
            ax.plot([i, i], [0, n[1] - 1], [k, k], color="#777777", lw=1.2, zorder=0)
    for j in range(n[1]):
        for k in range(n[2]):
            ax.plot([0, n[0] - 1], [j, j], [k, k], color="#777777", lw=1.2, zorder=0)

    legenda = []
    for marcador, categoria, nome in MARCADORES:
        filtro = FIM == categoria
        if filtro.any():
            ax.scatter(X[filtro], Y[filtro], Z[filtro], c=C[filtro],
                       cmap="viridis", norm=escala, marker=marcador, s=120,
                       depthshade=False)
        legenda.append(plt.Line2D([], [], ls="", marker=marcador, ms=10,
                                  color="gray", label=nome))
    for eixo, r in zip((ax.xaxis, ax.yaxis, ax.zaxis), rotulos):
        eixo.set_ticks(range(len(r)), labels=r)
    ax.set_xlabel("$j_{12}$ (1/dia)", labelpad=10)
    ax.set_ylabel("$j_{21}$ (1/dia)", labelpad=10)
    ax.set_zlabel("custo de aptidão (%)")
    ax.legend(handles=legenda, loc="upper left")
    sc = plt.cm.ScalarMappable(norm=escala, cmap="viridis")
    cb = fig.colorbar(sc, ax=ax, shrink=0.6, pad=0.1)
    cb.set_label("dias até a inversão")
    if titulo:
        ax.set_title(titulo)
    return fig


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


def _valor_grade(res, nome):
    """Valor de um eixo da grade: custo em %, droga como eficácia (1 − m, 1 − n)."""
    if nome == "custo":
        return 100 * (1 - res.base["k2"] / res.base["k1"])
    if nome in ("m1", "m2", "n1", "n2"):
        return round(1 - res.terapia[nome], 10)
    return res.base[nome]


def grade_2d(rodadas, eixo_x, eixo_y, titulo=None, manter=None):
    """Grade 2D de dois parâmetros: "j12", "j21", "custo" (1 − k2/k1, em %) ou
    a droga "m1", "m2", "n1", "n2" (mostrada como eficácia, 1 − m e 1 − n).

    Os pontos ficam igualmente espaçados, só nos valores simulados.
    Forma: quem domina no fim da terapia (bolinha = normal, quadrado =
    resistente) ou X se o vírus foi eliminado (carga < LIMIAR_ELIMINACAO).
    Cor (viridis): dias desde o início da terapia até a inversão (v2 > v1), na
    escala do menor ao maior dia de inversão da grade. Sem inversão: cor máxima.
    manter: função (valores variados) -> bool; os pontos em que ela dá False
    não são desenhados, mas os eixos continuam com todos os valores da grade.
    """
    VX = np.array([_valor_grade(res, eixo_x) for _, res in rodadas])
    VY = np.array([_valor_grade(res, eixo_y) for _, res in rodadas])
    eixos = [np.unique(VX), np.unique(VY)]
    if manter is not None:
        ok = np.array([bool(manter(v)) for v, _ in rodadas])
        rodadas = [r for r, k in zip(rodadas, ok) if k]
        VX, VY = VX[ok], VY[ok]
    DIA = np.array([np.nan if (d := dia_da_inversao(res)) is None else d
                    for _, res in rodadas])
    FIM = np.array([desfecho(res) for _, res in rodadas])
    if np.all(np.isnan(DIA)):
        escala, C = plt.Normalize(0, 1), np.ones_like(DIA)
    else:
        escala = plt.Normalize(np.nanmin(DIA), np.nanmax(DIA))
        C = np.where(np.isnan(DIA), np.nanmax(DIA), DIA)

    fig, ax = plt.subplots(figsize=(8, 6.5))
    posicoes = []
    for eixo, valores, nome, unicos in ((ax.xaxis, VX, eixo_x, eixos[0]),
                                        (ax.yaxis, VY, eixo_y, eixos[1])):
        posicoes.append(np.searchsorted(unicos, valores))
        eixo.set_ticks(range(len(unicos)),
                       labels=[FORMATO_GRADE[nome].format(v) for v in unicos])
    X, Y = posicoes
    ax.grid(True, color="#777777", lw=1.2, zorder=0)
    ax.set_axisbelow(True)

    legenda = []
    for marcador, categoria, nome in MARCADORES:
        filtro = FIM == categoria
        if filtro.any():
            ax.scatter(X[filtro], Y[filtro], c=C[filtro], cmap="viridis",
                       norm=escala, marker=marcador, s=250, zorder=2)
        legenda.append(plt.Line2D([], [], ls="", marker=marcador, ms=10,
                                  color="gray", label=nome))
    ax.set_xlim(-0.5, len(eixos[0]) - 0.5)
    ax.set_ylim(-0.5, len(eixos[1]) - 0.5)
    ax.set_xlabel(ROTULOS_GRADE[eixo_x])
    ax.set_ylabel(ROTULOS_GRADE[eixo_y])
    ax.legend(handles=legenda, loc="lower left", bbox_to_anchor=(0, 1.01), ncol=3,
              frameon=False)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=escala, cmap="viridis"), ax=ax)
    cb.set_label("dias até a inversão")
    if titulo:
        ax.set_title(titulo, pad=32)
    return fig
