import numpy as np
from floodastra.outputs.flux_ledger import FluxLedger


def test_small_fluxes_survive_a_large_running_total_and_cancellation():
    ledger = FluxLedger(np, ['rain'], dtype=np.float32)
    ledger.add('rain', np.float32(1.e8))
    plain = np.float32(1.e8)
    for _ in range(4096):
        ledger.add('rain', np.float32(1.))
        plain += np.float32(1.)
    ledger.add('rain', np.float32(-1.e8))
    assert float(ledger['rain']) == 4096.
    assert float(plain - np.float32(1.e8)) == 0.
    assert ledger['rain'].dtype == np.float32


def test_signed_fluxes_and_independent_streams_match_float64_reference():
    rng = np.random.default_rng(42)
    increments = rng.uniform(-.01, .02, 20000).astype(np.float32)
    ledger = FluxLedger(np)
    for value in increments:
        ledger.add('boundary', value)
        ledger.add('infiltration', np.float32(abs(value)))
    np.testing.assert_allclose(ledger['boundary'], increments.sum(dtype=np.float64), atol=2.e-5, rtol=0)
    np.testing.assert_allclose(ledger['infiltration'], abs(increments).sum(dtype=np.float64), atol=2.e-5, rtol=0)
    assert len(ledger.state_arrays()) == 4
