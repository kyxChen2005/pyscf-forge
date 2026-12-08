"""Test W integral-helper plumbing with NumPy and mocked integral calls.

Only the two helper definitions are compiled from paw_Integrals.py. Their local
imports are replaced by fixtures, so these checks neither import PySCF nor
evaluate physical integrals. They cover primitive ordering, omega grouping,
and the G=0 correction, rather than numerical accuracy of the integrals.

Run directly, or pass --source /path/to/pyscf/paw when reviewing elsewhere.
"""

import argparse
import ast
import copy
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy


PAW_SOURCE = Path(__file__).resolve().parents[1]


class Spy:
    """Record calls to an integral fixture without loading any native modules."""
    def __init__(self, return_value=None, side_effect=None):
        self.return_value, self.side_effect = return_value, side_effect
        self.call_args_list = []

    def __call__(self, *args, **kwargs):
        self.call_args_list.append(SimpleNamespace(args=args, kwargs=kwargs))
        if self.side_effect is not None:
            return self.side_effect(*args, **kwargs)
        return self.return_value

    @property
    def call_args(self):
        return self.call_args_list[-1]

    @property
    def call_count(self):
        return len(self.call_args_list)


def load_helper(name, namespace):
    """Load the production helper while supplying all external dependencies."""
    tree = ast.parse((PAW_SOURCE / "paw_Integrals.py").read_text(encoding="utf-8"))
    function = next(node for node in tree.body
                    if isinstance(node, ast.FunctionDef) and node.name == name)

    class ReplaceImports(ast.NodeTransformer):
        def visit_Import(self, node):
            return None

        def visit_ImportFrom(self, node):
            return None

    function = ReplaceImports().visit(function)
    module = ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[]))
    exec(compile(module, str(PAW_SOURCE / "paw_Integrals.py"), "exec"), namespace)
    return namespace[name]


class FakeCell:
    def copy(self, deep=False):
        if deep:
            return copy.deepcopy(self)
        return copy.copy(self)


class WIntegralTests(unittest.TestCase):
    def test_atom_integral_preserves_primitive_order_and_source(self):
        cell = FakeCell()
        cell._atom = [("He", (0, 0, 0)), ("Au", (1, 2, 3)), ("C", (4, 5, 6))]
        cell._atm = numpy.arange(18).reshape(3, 6)
        # The selected atom's rows are interleaved and intentionally unsorted.
        cell._bas = numpy.array([[1, 2, 801], [0, 0, 402], [1, 0, 305],
                                 [2, 1, 104], [1, 1, 502]])
        cell._env = numpy.array([9.0, 3.0, 5.0])
        original = copy.deepcopy(cell)
        omega = numpy.array([0.4, 1.7, 2.8])
        original_omega = omega.copy()
        pnucp = Spy(return_value=numpy.array([[13., 4.], [4., 8.]]))
        short_range = Spy(return_value=numpy.array([[2., 1.], [1., 3.]]))
        gdf = Spy(side_effect=lambda atom: atom)
        helper = load_helper("getWLongRangeAtom", {
            "pyscf": SimpleNamespace(pbc=SimpleNamespace(df=SimpleNamespace(GDF=gdf))),
            "get_pnucp": pnucp,
            "getWShortRange": short_range,
        })

        result = helper(cell, 1, omega)

        atom = gdf.call_args.args[0]
        self.assertIsNot(atom, cell)
        self.assertEqual(atom._atom, [original._atom[1]])
        numpy.testing.assert_array_equal(atom._atm, original._atm[1:2])
        numpy.testing.assert_array_equal(atom._bas,
                                        [[0, 2, 801], [0, 0, 305], [0, 1, 502]])
        self.assertIs(atom._env, cell._env)
        self.assertFalse(numpy.shares_memory(atom._bas, cell._bas))
        self.assertFalse(numpy.shares_memory(atom._atm, cell._atm))
        self.assertEqual(pnucp.call_count, 1)
        self.assertEqual(gdf.call_count, 1)
        self.assertEqual(short_range.call_count, 1)
        self.assertIs(pnucp.call_args.args[0], atom)
        self.assertIs(short_range.call_args.args[0], atom)
        numpy.testing.assert_array_equal(short_range.call_args.args[1], [1.7])
        numpy.testing.assert_array_equal(result, [[11., 3.], [3., 5.]])
        self.assertEqual(cell._atom, original._atom)
        numpy.testing.assert_array_equal(cell._atm, original._atm)
        numpy.testing.assert_array_equal(cell._bas, original._bas)
        numpy.testing.assert_array_equal(omega, original_omega)

    def test_short_range_groups_omega_and_adds_g_zero_once(self):
        cell = FakeCell()
        cell.nao, cell.vol = 2, 8.0
        cell._atm = numpy.array([[1, 0], [2, 0], [3, 0]])
        original_atm = cell._atm.copy()
        cell.atom_charges = lambda: cell._atm[:, 0].copy()
        kinetic = numpy.array([[1., 0.25], [0.25, 2.]])
        cell.pbc_intor = Spy(return_value=numpy.array([kinetic]))
        omega = numpy.array([2., 1., 2.])
        original_omega = omega.copy()
        builders, supermols = [], []
        packed = {1.: numpy.array([3., 2., 4.]), 2.: numpy.array([5., 1., 6.])}

        def make_builder(subcell, kpts):
            numpy.testing.assert_array_equal(kpts, numpy.zeros((1, 3)))
            builder = SimpleNamespace(rs_cell=subcell, bvk_kmesh=(1, 1, 1), verbose=0)
            def build(omega):
                builder.requested_omega = omega
                builder.omega = 99.0  # Simulate the builder rounding omega.
                return builder
            def integrals(fakenuc, kind):
                self.assertIs(fakenuc, subcell)
                self.assertEqual(kind, "int3c2e_pvp1")
                self.assertEqual(builder.omega, builder.requested_omega)
                self.assertFalse(builder.exclude_dd_block)
                self.assertEqual(builder.supmol.omega, -builder.omega)
                return [packed[builder.omega]]
            builder.build, builder._int_nuc_vloc = build, integrals
            builders.append(builder)
            return builder

        def make_supermol(subcell, kmesh, cutoff, verbose):
            self.assertEqual(kmesh, (1, 1, 1))
            self.assertEqual(cutoff, 5.)
            supmol = SimpleNamespace()
            def strip_basis(rcut):
                numpy.testing.assert_array_equal(rcut, [2., 5.])
                return supmol
            supmol.strip_basis = strip_basis
            supermols.append(supmol)
            return supmol

        estimate_rcut = Spy(return_value=numpy.array([2., 5.]))
        fake_nuc = Spy(side_effect=lambda sub, with_pseudo: sub)
        helper = load_helper("getWShortRange", {
            "numpy": numpy,
            "pyscf": SimpleNamespace(lib=SimpleNamespace(
                unpack_tril=lambda v: numpy.array([[v[0], v[1]], [v[1], v[2]]]))),
            "aft": SimpleNamespace(_fake_nuc=fake_nuc),
            "ft_ao": SimpleNamespace(ExtendedMole=SimpleNamespace(from_cell=make_supermol)),
            "_RSNucBuilder": make_builder,
            "estimate_rcut": estimate_rcut,
        })

        result = helper(cell, omega)

        self.assertEqual([builder.requested_omega for builder in builders], [1., 2.])
        numpy.testing.assert_array_equal(builders[0].rs_cell._atm[:, 0], [0, 2, 0])
        numpy.testing.assert_array_equal(builders[1].rs_cell._atm[:, 0], [1, 0, 3])
        self.assertEqual(len(supermols), 2)
        self.assertEqual(fake_nuc.call_count, 2)
        self.assertEqual(estimate_rcut.call_count, 2)
        for call in fake_nuc.call_args_list:
            self.assertEqual(call.kwargs, {"with_pseudo": False})
        for call in estimate_rcut.call_args_list:
            self.assertEqual(call.kwargs, {"exclude_dd_block": False})
        self.assertEqual(cell.pbc_intor.call_count, 1)
        self.assertEqual(cell.pbc_intor.call_args.args, ("int1e_kin",))
        self.assertEqual(cell.pbc_intor.call_args.kwargs["hermi"], 1)
        numpy.testing.assert_array_equal(cell.pbc_intor.call_args.kwargs["kpts"],
                                        numpy.zeros((1, 3)))
        # Fixture sum Z/omega^2 is 3; volume 8 gives +3*pi/4 times kinetic.
        expected = numpy.array([[8., 3.], [3., 10.]]) + (3*numpy.pi/4)*kinetic
        numpy.testing.assert_allclose(result, expected, rtol=1e-14, atol=1e-14)
        self.assertEqual(result.shape, (2, 2))
        numpy.testing.assert_array_equal(cell._atm, original_atm)
        numpy.testing.assert_array_equal(omega, original_omega)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=PAW_SOURCE)
    args, unittest_args = parser.parse_known_args()
    PAW_SOURCE = args.source
    unittest.main(argv=[__file__] + unittest_args, verbosity=2)
