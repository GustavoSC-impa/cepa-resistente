"""Funções de gráfico padronizadas para o artigo (matplotlib, figuras estáticas)."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

from simulacao import LIMITE_DETECCAO
from varredura import coluna, grade

# Cores fixas por entidade (a mesma variante tem sempre a mesma cor).
COR = dict(
    normal="#257de0",      # azul
    resistente="#f47230",  # laranja
    total="#191919",       # quase preto
    celulas="#008a17",     # verde
    neutro="#666666",
)

plt.rcParams.update({
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "lines.linewidth": 2,
    "font.size": 10,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})


def _marcar_fases(ax, res):
    t0 = 0.0
    for fase in res.fases:
        ax.axvline(t0, color=COR["neutro"], ls="--", lw=1)
        t0 += fase.dias


def tratamento(res, mostrar_pre=True, dias_antes=30, titulo=None, ylim=None):
    """Carga viral (total e por variante, escala log) e células CD4+ no tempo.

    mostrar_pre : se a simulação tem a fase sem droga (set_point="simulado"),
                  mostra desde a infecção até a estabilização (t < 0). Caso
                  contrário, desenha `dias_antes` dias constantes no set point.
    """
    if mostrar_pre and res.t_pre is not None:
        t = np.concatenate([res.t_pre, res.t[1:]])
        y = np.concatenate([res.y_pre, res.y[:, 1:]], axis=1)
    else:
        t = np.concatenate([[-dias_antes, 0.0], res.t])
        pre = np.column_stack([res.set_point, res.set_point])
        y = np.concatenate([pre, res.y], axis=1)
    if ylim is None:
        ylim = (1e-4, max(1e4, 3 * np.nanmax(y[3] + y[4])))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.5, 5.5), sharex=True,
                                   gridspec_kw=dict(height_ratios=[2, 1]))
    if t[0] < -dias_antes:
        for ax in (ax1, ax2):
            ax.axvspan(t[0], 0, color="#efefef", zorder=0, lw=0)
        ax1.text(t[0], ylim[1], "  sem droga (infecção → set point)",
                 ha="left", va="top", fontsize=8, color=COR["neutro"])
        ax1.text(0, ylim[1], "  início da terapia", ha="left", va="top", fontsize=8,
                 color=COR["neutro"])
    ax1.semilogy(t, y[3] + y[4], color=COR["total"], label="total")
    ax1.semilogy(t, y[3], color=COR["normal"], lw=1.6, label="normal ($v_1$)")
    ax1.semilogy(t, y[4], color=COR["resistente"], lw=1.6,
                 label="resistente ($v_2$)")
    ax1.axhline(LIMITE_DETECCAO, color=COR["neutro"], lw=1, ls=":")
    ax1.text(t[-1], LIMITE_DETECCAO, "limite de detecção", ha="right",
             va="bottom", fontsize=8, color=COR["neutro"])
    ax1.set_ylim(*ylim)
    ax1.set_ylabel("vírus livre (por µL)")
    ax1.legend(loc="center right", frameon=False)

    ax2.plot(t, y[0], color=COR["celulas"])
    ax2.set_ylabel("CD4+ não infectadas\n(por µL)")
    ax2.set_xlabel("dias desde o início da terapia")
    for ax in (ax1, ax2):
        _marcar_fases(ax, res)
    if titulo:
        fig.suptitle(titulo)
    fig.tight_layout()
    return fig


def varredura_1d(linhas, eixo, metricas, rotulo_eixo=None, rotulos=None,
                 log_x=False, log_y=None):
    """Uma métrica por painel (small multiples), com o mesmo eixo x."""
    x = coluna(linhas, eixo)
    n = len(metricas)
    fig, axs = plt.subplots(1, n, figsize=(3.2 * n, 3), squeeze=False)
    for i, (ax, m) in enumerate(zip(axs[0], metricas)):
        ax.plot(x, coluna(linhas, m), color=COR["total"], marker="o", ms=4)
        ax.set_title((rotulos or metricas)[i], fontsize=10)
        ax.set_xlabel(rotulo_eixo or eixo)
        if log_x:
            ax.set_xscale("log")
        if log_y and m in log_y:
            ax.set_yscale("log")
        else:
            ax.ticklabel_format(axis="y", useOffset=False, style="plain")
            y = coluna(linhas, m)
            y = y[np.isfinite(y)]
            # variação < 1%: eixo a partir de zero, para não exagerar a mudança
            if len(y) and y.max() > 0 and np.ptp(y) < 0.01 * y.max():
                ax.set_ylim(0, 1.1 * y.max())
    fig.tight_layout()
    return fig


def mapa(linhas, eixo_x, eixo_y, metrica, rotulo_x=None, rotulo_y=None,
         rotulo_cor=None, log_cor=False, curva=None):
    """Mapa de calor de uma métrica numa grade 2D (escala sequencial, um matiz).

    curva : (xs, ys) opcional, desenhada por cima (ex.: fronteira R1 = R2).
    """
    xs, ys, Z = grade(linhas, eixo_x, eixo_y, metrica)
    fig, ax = plt.subplots(figsize=(5, 4))
    norm = LogNorm(vmin=np.nanmin(Z[Z > 0]), vmax=np.nanmax(Z)) if log_cor else None
    im = ax.pcolormesh(xs, ys, Z, cmap="Blues", norm=norm, shading="nearest")
    fig.colorbar(im, ax=ax, label=rotulo_cor or metrica)
    if curva is not None:
        ax.plot(*curva, color=COR["resistente"], lw=2)
    ax.set_xlabel(rotulo_x or eixo_x)
    ax.set_ylabel(rotulo_y or eixo_y)
    ax.grid(False)
    fig.tight_layout()
    return fig


def variaveis(res):
    """x, y1, y2, v1 e v2 no tempo, um painel por variável.

    Inclui a fase sem droga (t < 0) quando a simulação a tiver; t = 0 é o
    início da terapia (linha tracejada).
    """
    if res.t_pre is not None:
        t = np.concatenate([res.t_pre, res.t[1:]])
        y = np.concatenate([res.y_pre, res.y[:, 1:]], axis=1)
    else:
        t, y = res.t, res.y
    nomes = ["$x$", "$y_1$", "$y_2$", "$v_1$", "$v_2$"]
    fig, axs = plt.subplots(5, 1, figsize=(7, 9), sharex=True)
    for ax, nome, serie in zip(axs, nomes, y):
        ax.plot(t, serie, color=COR["total"], lw=1.5)
        ax.set_ylabel(nome + " (por µL)")
        ax.axvline(0, color=COR["neutro"], ls="--", lw=1)
    axs[-1].set_xlabel("dias desde o início da terapia")
    fig.tight_layout()
    return fig
