# py4DSTEM patch provenance

`py4dstem_0_14_18_memory.patch` modifies `py4DSTEM/process/phase/direct_ptychography.py` from the py4DSTEM 0.14.18 wheel. The upstream package declares GNU GPLv3 in its wheel metadata. The complete solver comes from the separately installed upstream distribution. The patch includes the small upstream fragments it replaces. The project release license and the clearance to distribute this local draft are tracked separately.

Upstream project and licensing information. [py4DSTEM source repository](https://github.com/py4dstem/py4DSTEM) · [GNU General Public License, version 3](https://www.gnu.org/licenses/gpl-3.0.html)

The patch comes from the local WS₂ latency workflow. Applying it to the pristine direct solver recreates the direct source used in the project's local CPU baseline validation.

| File state | SHA-256 |
| --- | --- |
| Pristine 0.14.18, checked against the wheel RECORD | `2e7452bf644fa5943923bd1e30b1496b3da6e43e52551737faff4164224c04a3` |
| Patched source | `73894cbc7f2946900f859e56b4eda354c2c398cb2bb9358654d14cfbae93fa6d` |
