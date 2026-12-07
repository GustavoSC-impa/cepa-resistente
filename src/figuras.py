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

plt.rcParams.update({
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "font.size": 10,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})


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
    ax.plot(t, y[3] + y[4], color=cores["total"], lw=3, alpha=0.5,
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
