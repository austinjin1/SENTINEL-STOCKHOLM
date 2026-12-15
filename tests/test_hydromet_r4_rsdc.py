# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""R-SDc (``sentinel.hydromet_sota.r4.rsdc``): the published architecture and recipe constants; window gathering;
and M-4: a run interrupted and resumed from its checkpoint is bit-identical to an uninterrupted run. Synthetic, CPU."""

import numpy as np
import torch

from sentinel.hydromet_sota.r4 import rsdc as R


def test_recipe_constants():
    assert (R.WINDOW, R.HIDDEN, R.LAYERS, R.DROPOUT, R.LR, R.BATCH) == (365, 64, 2, 0.5, 1e-4, 48)
    assert R.STEPS == 100 * -(-216 * 2192 // 48) == 986_400
    m = R.build_model(6, 40)
    assert m.lstm.hidden_size == 64 and m.lstm.num_layers == 2 and m.lstm.dropout == 0.5
    assert m.out.in_features == 64 + 40 and m.out.out_features == 1 and m.drop.p == 0.5


def _data(S=5, T=500, F=6, NS=4, seed=0):
    rs = np.random.default_rng(seed)
    x = torch.tensor(rs.normal(size=(S, T, F)), dtype=torch.float32)
    s = torch.tensor(rs.normal(size=(S, NS)), dtype=torch.float32)
    y = rs.normal(size=(S, T))
    y[:, ::3] = np.nan
    return x, s, y


def test_gather_window_alignment():
    x, s, y = _data()
    pairs = R.windows(y, [1, 3])
    assert (pairs[:, 1] >= 364).all() and set(pairs[:, 0]) <= {1, 3}
    xb, sb = R.gather(x, s, pairs[:2], "cpu")
    assert xb.shape == (2, 365, 6)
    l0, t0 = pairs[0]
    assert torch.equal(xb[0, -1], x[l0, t0]) and torch.equal(xb[0, 0], x[l0, t0 - 364]) and torch.equal(sb[0], s[l0])


def test_resume_is_bit_identical(tmp_path):
    torch.use_deterministic_algorithms(True)
    x, s, y = _data()
    yz = torch.tensor(np.nan_to_num(y), dtype=torch.float32)
    pairs = R.windows(y, range(5))
    a = R.init_state(7, 6, 4, "cpu")
    R.train(a, x, s, yz, pairs, total_steps=12, device="cpu")
    b = R.init_state(7, 6, 4, "cpu")
    R.train(b, x, s, yz, pairs, total_steps=12, until_step=5, device="cpu")
    R.save_checkpoint(tmp_path / "ck.pt", b)
    c = R.init_state(99, 6, 4, "cpu")                      # a different start, overwritten by the checkpoint
    R.load_checkpoint(tmp_path / "ck.pt", c)
    assert c["step"] == 5
    R.train(c, x, s, yz, pairs, total_steps=12, device="cpu")
    for (ka, va), (kc, vc) in zip(a["model"].state_dict().items(), c["model"].state_dict().items()):
        assert ka == kc and torch.equal(va, vc), ka
    assert a["rng"].bit_generator.state == c["rng"].bit_generator.state


def test_predict_shapes_and_nan_prefix():
    x, s, y = _data(T=400)
    m = R.build_model(6, 4)
    p = R.predict(m, x, s, [0, 2], 400, "cpu", batch=16)
    assert p.shape == (2, 400) and np.isnan(p[:, :364]).all() and np.isfinite(p[:, 364:]).all()


def test_vapour_pressure():
    e = R.vapour_pressure_kpa(np.array([[0.01]]), np.array([0.0]))
    assert abs(float(e[0, 0]) - 0.01 * 101.325 / (0.622 + 0.00378)) < 1e-9
