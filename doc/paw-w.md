# PAW spin-free X2C W matrix

The `paw-w` branch adds `p dot Vnuc p` for a three-dimensional, Gamma-point
periodic PAW cell. It starts from Ziyao's `numpy` branch.

For an already built PAW object `mydf`:

```python
from pyscf.paw.paw_jk import getw_PAW

W = getw_PAW(mydf)[0]
```

`getw_PAW` returns an array of shape `(1, nao, nao)`. It uses the object's
per-element `alpha0` values for range separation. This is a standalone matrix
builder; it does not enable X2C in an SCF object automatically.

The code follows the existing PAW module layout:

- `paw_jk.py`: `getw_PAW`, assembling the smooth-grid and local contributions.
- `paw_1c.py`: `getWMPQLarrayAtom`, computing one-center compensation moments.
- `paw_Integrals.py`: `getWShortRange` and `getWLongRangeAtom`, computing the
  nuclear integral contributions, including the Gamma-point `G=0` correction.

The one-atom helper slices the primitive arrays directly to preserve the AO
order used by the PAW projectors.

Run the lightweight regression tests from the repository root:

```console
python pyscf/paw/unittests/test_w.py
```

The tests use synthetic data and mocked integral calls. They do not perform
electronic-structure calculations or require an HPC connection.

## Keeping this branch current

`origin` points to `https://github.com/kyxChen2005/pyscf-forge.git`; `upstream`
points to `https://github.com/VvVLzy/pyscf-forge.git`. Keep changes on `paw-w`.
To bring Ziyao's later changes into this branch, start with a clean working tree:

```console
git fetch upstream
git switch paw-w
git merge upstream/numpy
python pyscf/paw/unittests/test_w.py
git push origin paw-w
```
