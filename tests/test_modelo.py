"""Testes de consistência do modelo e do framework.

Rodar:  python tests/test_modelo.py      (ou: pytest tests/)
"""

import sys
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import modelo as mod  # noqa: E402
from simulacao import Fase, obter_set_point, simular  # noqa: E402

CENARIOS = [
    dict(),                         # sem droga
    dict(m1=0.1),                   # droga na infecção da normal
    dict(n1=0.1),                   # droga na produção da normal
    dict(m1=0.0),                   # eficácia 100%
    dict(m1=0.1, m2=0.5),           # resistência parcial
    dict(m1=0.1, m2=0.1),           # droga elimina as duas (R1, R2 < 1)
    dict(j21=0.0, m1=0.1),          # sem mutação de volta
    dict(k2=70.0),                  # custo de 30%
]


def _longo(p, dias=20000):
    s = solve_ivp(mod.sistema, (0, dias), [200, 16, 0.005, 320, 0.1], args=(p,),
                  method="LSODA", rtol=1e-11, atol=1e-14)
    return s.y[:, -1]


def test_modelo_basico_do_enunciado():
    p = mod.parametros()
    assert np.isclose(mod.R0_basico(p), 5.0)
    # sem mutação e sem variante resistente, recupera o set point do enunciado
    p0 = mod.parametros(j12=0.0, j21=0.0)
    s = solve_ivp(mod.sistema, (0, 5000), [1000, 0, 0, 1e-3, 0], args=(p0,),
                  method="LSODA", rtol=1e-10, atol=1e-14).y[:, -1]
    assert np.allclose(s, [200, 16, 0, 320, 0], atol=1e-6)


def test_numeros_de_reproducao():
    p = mod.parametros(m1=0.2, n1=0.5, m2=0.9, n2=0.8, k2=80)
    R1, R2 = mod.numeros_de_reproducao(p)
    assert np.isclose(R1, 0.2 * 0.5 * 5)
    assert np.isclose(R2, 0.9 * 0.8 * 0.8 * 5)


def test_equilibrio_analitico_igual_a_simulacao():
    for c in CENARIOS:
        p = mod.parametros(**c)
        assert np.allclose(mod.equilibrio(p), _longo(p), rtol=1e-6, atol=1e-9), c


def test_equilibrio_e_estavel():
    for c in CENARIOS:
        p = mod.parametros(**c)
        assert np.all(mod.autovalores(mod.equilibrio(p), p).real < 0), c


def test_jacobiana_por_diferencas_finitas():
    p = mod.parametros(m1=0.3, n1=0.7, m2=0.9, n2=0.6)
    s = np.array([250.0, 10.0, 3.0, 150.0, 40.0])
    J = mod.jacobiana(s, p)
    h = 1e-6
    Jn = np.column_stack([
        (np.array(mod.sistema(0, s + h * e, p)) -
         np.array(mod.sistema(0, s - h * e, p))) / (2 * h)
        for e in np.eye(5)])
    assert np.allclose(J, Jn, rtol=1e-5, atol=1e-8)


def test_set_point_simulado_igual_analitico():
    p = mod.parametros()
    assert np.allclose(obter_set_point(p, "simulado"),
                       obter_set_point(p, "analitico"), rtol=1e-6)


def test_protocolo_em_fases_e_continuo():
    res = simular([Fase(100, dict(m1=0.1), "terapia"),
                   Fase(200, {}, "interrupção")], set_point="analitico")
    assert np.all(np.diff(res.t) > 0)
    assert np.isclose(res.t[-1], 300)
    # depois de interromper, a normal volta a dominar
    assert res.v1[-1] > res.v2[-1]
    m = res.metricas()
    assert m["R1_com_droga"] < 1 < m["R2_com_droga"]


def test_parametro_desconhecido_da_erro():
    try:
        mod.parametros(eficacia=0.9)
    except KeyError:
        return
    raise AssertionError("deveria recusar parâmetro desconhecido")


if __name__ == "__main__":
    falhas = 0
    for nome, f in list(globals().items()):
        if nome.startswith("test_"):
            try:
                f()
                print(f"ok    {nome}")
            except AssertionError as e:
                falhas += 1
                print(f"FALHA {nome}: {e}")
    sys.exit(1 if falhas else 0)
