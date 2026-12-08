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

def variaveis(res, cores=None, log=True, dias_sem_infeccao=30, titulo=None):
    """x, y1, y2, v1, v2 e a carga viral total (v1 + v2) no tempo, num único gráfico.

    cores : dicionário {variável: cor}; por padrão, CORES_VARIAVEIS.
    log   : eixo y em escala log (as variáveis vão de ~1e-5 a ~1e4).
    dias_sem_infeccao : trecho de referência antes da infecção (paciente
            saudável: x no valor inicial, sem células infectadas nem vírus).
    Linhas tracejadas: infecção e início da terapia (t = 0).
    """
    cores = {**CORES_VARIAVEIS, **(cores or {})}
    t = np.concatenate([res.t_pre, res.t[1:]])
    y = np.concatenate([res.y_pre, res.y[:, 1:]], axis=1)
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
        finais = y[:, -1][y[:, -1] > 0]  # garante que o valor final de todas apareça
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
    """Primeiro dia da terapia em que v2 > v1; None se não houver inversão."""
    i = np.nonzero(res.y[4] > res.y[3])[0]
    return float(res.t[i[0]]) if len(i) else None


def grade_3d(rodadas, dias_terapia, titulo=None):
    """Grade 3D: x = j12, y = j21 (escala log), z = custo de aptidão (1 − k2/k1).

    Forma: quem domina no fim da terapia (bolinha = normal, quadrado = resistente).
    Cor (viridis): dias desde o início da terapia até a inversão (v2 > v1).
    Sem inversão: cor máxima, fixada em `dias_terapia` (a duração da terapia).
    """
    pontos = []
    for _, res in rodadas:
        p = res.base
        dia = dia_da_inversao(res)
        pontos.append((np.log10(p["j12"]), np.log10(p["j21"]),
                       100 * (1 - p["k2"] / p["k1"]),
                       dias_terapia if dia is None else dia,
                       res.y[4, -1] > res.y[3, -1]))
    X, Y, Z, C, resistente = (np.array(c) for c in zip(*pontos))

    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(projection="3d")
    escala = plt.Normalize(0, dias_terapia)
    legenda = []
    for marcador, filtro, nome in (("o", ~resistente, "normal domina"),
                                   ("s", resistente, "resistente domina")):
        if filtro.any():
            ax.scatter(X[filtro], Y[filtro], Z[filtro], c=C[filtro],
                       cmap="viridis", norm=escala, marker=marcador, s=60,
                       depthshade=False)
        legenda.append(plt.Line2D([], [], ls="", marker=marcador, ms=8,
                                  color="gray", label=nome))
    for eixo, valores in ((ax.xaxis, X), (ax.yaxis, Y)):
        marcas = np.unique(valores)
        eixo.set_ticks(marcas, labels=[f"{10 ** m:.0e}" for m in marcas])
    ax.set_zticks(np.unique(Z))
    ax.set_xlabel("$j_{12}$ (1/dia, escala log)", labelpad=10)
    ax.set_ylabel("$j_{21}$ (1/dia, escala log)", labelpad=10)
    ax.set_zlabel("custo de aptidão (%)")
    ax.legend(handles=legenda, loc="upper left")
    sc = plt.cm.ScalarMappable(norm=escala, cmap="viridis")
    cb = fig.colorbar(sc, ax=ax, shrink=0.6, pad=0.1)
    cb.set_label(f"dias até a inversão (sem inversão = {dias_terapia:g})")
    if titulo:
        ax.set_title(titulo)
    return fig
