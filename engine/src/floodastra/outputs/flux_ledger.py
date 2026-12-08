"""Compensated scalar flux totals without changing any physical state array."""
from __future__ import annotations


class FluxLedger(dict):
    """Backend scalar totals and low-part carries; additions never synchronise.

    Evaluate ``state_arrays()`` alongside physical state on lazy backends. This
    CPU/CUDA totals use float64; Metal totals use Kahan float32. This
    fixes long scalar sums only: it cannot repair an unconserved state update.
    """

    def __init__(self, xp, names=(), *, dtype=None):
        super().__init__()
        self.xp = xp
        self.dtype = (xp.float64 if xp.__name__ in ('numpy', 'cupy') else xp.float32) if dtype is None else dtype
        self.carries = {}
        for name in names:
            self._zero(name)

    def _zero(self, name):
        self[name] = self.xp.array(0., dtype=self.dtype)
        self.carries[name] = self.xp.array(0., dtype=self.dtype)

    def add(self, name, increment):
        if name not in self:
            self._zero(name)
        corrected = increment - self.carries[name]
        updated = self[name] + corrected
        self.carries[name] = (updated - self[name]) - corrected
        self[name] = updated

    def state_arrays(self):
        return (*self.values(), *self.carries.values())
