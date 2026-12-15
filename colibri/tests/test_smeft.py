"""
colibri.tests.test_smeft

Tests for the SMEFT K-factor backends and the smeft_corrections provider.
"""

import sys
import types
from unittest.mock import Mock

import numpy as np
import pytest

from validphys.core import DataSetInput

from colibri.smeft import (
    SMEFT_BACKENDS,
    SIMUnetBackend,
    check_parameter_dependence,
    smeft_corrections,
    smeft_orders,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _mock_dataset(name, ndata, cuts=None):
    ds = Mock()
    ds.name = name
    ds.commondata.ndata = ndata
    if cuts is None:
        ds.cuts = None
    else:
        ds.cuts.load.return_value = np.asarray(cuts)
    return ds


def _mock_data(*datasets):
    data = Mock()
    data.datasets = list(datasets)
    return data


class FakeBackend:
    """Linear response of parameter i on point k of a dataset is 10*i + k."""

    quadratic = False

    def dataset_responses(self, dataset, order, parameters):
        n = dataset.commondata.ndata
        linear = np.array(
            [[10.0 * i + k for k in range(n)] for i in range(len(parameters))]
        )
        quadratic = None
        if self.quadratic:
            quadratic = np.ones((len(parameters), len(parameters), n))
        return linear, quadratic


class FakeQuadraticBackend(FakeBackend):
    quadratic = True


@pytest.fixture
def fake_backends(monkeypatch):
    monkeypatch.setitem(SMEFT_BACKENDS, "fake", FakeBackend)
    monkeypatch.setitem(SMEFT_BACKENDS, "fake_quad", FakeQuadraticBackend)


def _param(name, linear_combination=None):
    return {"name": name, "linear_combination": linear_combination or {name: 1.0}}


def _settings(backend="fake", parameters=None):
    return {
        "backend": backend,
        "parameters": parameters or [_param("OtG"), _param("Y")],
    }


def _dataset_inputs(*names, orders=None):
    """dataset_inputs for ``names``; ``orders`` maps names to their smeft_order."""
    orders = {"SMEFT_DS": "EFT_NLO"} if orders is None else orders
    inputs = []
    for name in names:
        dsinput = _plain_input(name)
        if name in orders:
            dsinput.smeft_order = orders[name]
        inputs.append(dsinput)
    return inputs


def _plain_input(name):
    return DataSetInput(
        name=name, cfac=(), frac=1, weight=1, custom_group="unset", variant=None
    )


# ---------------------------------------------------------------------------
# Datasets with a SMEFT correction
# ---------------------------------------------------------------------------


def test_smeft_orders():
    inputs = _dataset_inputs("A", "B", "C", orders={"A": "EFT_LO", "C": "EFT_NLO"})
    assert smeft_orders(inputs) == {"A": "EFT_LO", "C": "EFT_NLO"}


def test_simunet_backend_is_available():
    assert SMEFT_BACKENDS["simunet"] is SIMUnetBackend


# ---------------------------------------------------------------------------
# smeft_corrections
# ---------------------------------------------------------------------------


def test_smeft_corrections_applies_cuts_and_zero_fills(fake_backends):
    """
    Responses follow the order of data.datasets, cuts are applied and datasets
    without a smeft_order get zero response.
    """
    data = _mock_data(
        _mock_dataset("SM_DS", ndata=3),
        _mock_dataset("SMEFT_DS", ndata=4, cuts=[0, 2, 3]),
    )

    corr = smeft_corrections(data, _dataset_inputs("SM_DS", "SMEFT_DS"), _settings())

    assert corr.parameter_names == ("OtG", "Y")
    expected = np.array(
        [
            [0, 0, 0, 0.0, 2.0, 3.0],
            [0, 0, 0, 10.0, 12.0, 13.0],
        ]
    )
    np.testing.assert_array_equal(corr.linear, expected)
    assert corr.quadratic is None


def test_smeft_corrections_quadratic(fake_backends):
    """Quadratic responses are cut and zero-filled for SM-only datasets."""
    data = _mock_data(
        _mock_dataset("SMEFT_DS", ndata=3, cuts=[1, 2]),
        _mock_dataset("SM_DS", ndata=2),
    )

    corr = smeft_corrections(
        data, _dataset_inputs("SMEFT_DS", "SM_DS"), _settings(backend="fake_quad")
    )

    assert corr.quadratic.shape == (2, 2, 4)
    np.testing.assert_array_equal(corr.quadratic[..., :2], 1.0)
    np.testing.assert_array_equal(corr.quadratic[..., 2:], 0.0)


@pytest.mark.parametrize("backend, quadratic_shift", [("fake", 0), ("fake_quad", 1)])
def test_closure_test_smeft_predictions(
    fake_backends, backend, quadratic_shift, monkeypatch
):
    data = _mock_data(
        _mock_dataset("SMEFT_DS", ndata=3, cuts=[0, 2]),
        _mock_dataset("SM_DS", ndata=1),
    )
    inputs = _dataset_inputs("SMEFT_DS", "SM_DS")
    settings = _settings(backend)
    from colibri.closure_test import closure_test_pdf_model
    from colibri.forward_map import smeft_forward_map, with_closure_pdf
    from colibri.pdf_model import FixedPDFModel

    monkeypatch.setattr(
        "colibri.utils.lhapdf_grid_values", lambda *args: np.ones((1, 3))
    )
    pdf = Mock()
    pdf.name = "NNPDF40_nnlo_as_01180"
    fm = with_closure_pdf(smeft_forward_map)(
        closure_test_pdf_model=closure_test_pdf_model(pdf, Q0=2.0),
        _pred_data=lambda pdf, fk: pdf,
        FIT_XGRID=None,
        closure_test_smeft_corrections=smeft_corrections(data, inputs, settings),
        fast_kernel_arrays=(),
    )
    assert isinstance(fm.pdf_model, FixedPDFModel)
    assert (fm.pdf_model.pdf_name, fm.pdf_model.Q0, fm.pdf_model.member) == (
        pdf.name,
        2.0,
        0,
    )
    np.testing.assert_allclose(
        fm((), np.array([2.0, -1.0]))[0],
        [-9 + quadratic_shift, -7 + quadratic_shift, 1],
    )


def test_smeft_corrections_without_smeft_datasets(fake_backends):
    """A SMEFT fit with no dataset carrying a smeft_order is an error."""
    data = _mock_data(_mock_dataset("SM_DS", ndata=3))
    with pytest.raises(ValueError, match="smeft_order"):
        smeft_corrections(data, _dataset_inputs("SM_DS"), _settings())


def test_smeft_corrections_wrong_shape(fake_backends, monkeypatch):
    def bad_responses(self, dataset, order, parameters):
        return np.zeros((len(parameters), 1)), None

    monkeypatch.setattr(FakeBackend, "dataset_responses", bad_responses)
    data = _mock_data(_mock_dataset("SMEFT_DS", ndata=3))

    with pytest.raises(ValueError, match="expected"):
        smeft_corrections(data, _dataset_inputs("SMEFT_DS"), _settings())


def test_smeft_corrections_wrong_quadratic_shape(fake_backends, monkeypatch):
    def bad_responses(self, dataset, order, parameters):
        n = dataset.commondata.ndata
        return np.zeros((len(parameters), n)), np.zeros((len(parameters), n))

    monkeypatch.setattr(FakeBackend, "dataset_responses", bad_responses)
    data = _mock_data(_mock_dataset("SMEFT_DS", ndata=3))

    with pytest.raises(ValueError, match="Quadratic SMEFT responses"):
        smeft_corrections(data, _dataset_inputs("SMEFT_DS"), _settings())


def test_smeft_corrections_parameter_without_effect(fake_backends, monkeypatch):
    """A parameter whose responses all vanish (after cuts) is an error."""

    def responses(self, dataset, order, parameters):
        # Y only affects point 1, which is cut away
        linear = np.zeros((len(parameters), dataset.commondata.ndata))
        linear[0] = 1.0
        linear[1, 1] = 1.0
        return linear, None

    monkeypatch.setattr(FakeBackend, "dataset_responses", responses)
    data = _mock_data(_mock_dataset("SMEFT_DS", ndata=3, cuts=[0, 2]))

    with pytest.raises(ValueError, match=r"\['Y'\] do not affect"):
        smeft_corrections(data, _dataset_inputs("SMEFT_DS"), _settings())


def test_check_parameter_dependence_linear():
    linear = np.array([[1.0, 0.0], [0.0, 0.0], [0.0, -2.0]])
    with pytest.raises(ValueError, match=r"\['B'\]"):
        check_parameter_dependence(["A", "B", "C"], linear)
    check_parameter_dependence(["A", "C"], linear[[0, 2]])


def test_check_parameter_dependence_quadratic_only():
    """A parameter entering only through the quadratic term (Q_ij or Q_ji) is fine."""
    linear = np.array([[1.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
    quadratic = np.zeros((3, 3, 2))
    quadratic[0, 1, 0] = 1.0  # B through Q_AB
    quadratic[2, 0, 1] = 1.0  # C through Q_CA
    check_parameter_dependence(["A", "B", "C"], linear, quadratic)

    quadratic[2, 0, 1] = 0.0
    with pytest.raises(ValueError, match=r"\['C'\]"):
        check_parameter_dependence(["A", "B", "C"], linear, quadratic)


# ---------------------------------------------------------------------------
# SIMUnet backend
# ---------------------------------------------------------------------------


@pytest.fixture
def fake_simunet(monkeypatch):
    """Install a minimal stand-in for the simunet package."""
    factors = {
        "metadata": {},
        "SM_fixed": [1.0, 1.0],
        "EFT_LO": {"SM": [2.0, 4.0], "OtG": [1.0, 2.0], "Olq1": [4.0, 4.0]},
    }

    class FakeLoader:
        def get_simu_parameters_name_dict(self, setname, names):
            return {n: f"SIMU_{setname}.yaml" for n in names}

        @staticmethod
        def load_simu_factors(path):
            return factors

    def parameter_responses(simu_parameters, cfactors):
        sm = np.asarray(cfactors["SM"])
        out = []
        for p in simu_parameters:
            resp = np.zeros_like(sm)
            for op, coeff in p.get("linear_combination", {p["name"]: 1.0}).items():
                resp += np.asarray(cfactors.get(op, 0.0)) / sm * coeff
            out.append(resp)
        return out

    simunet = types.ModuleType("simunet")
    loader = types.ModuleType("simunet.loader")
    loader.SIMUnetLoader = FakeLoader
    smeft = types.ModuleType("simunet.smeft")
    smeft.parameter_responses = parameter_responses
    monkeypatch.setitem(sys.modules, "simunet", simunet)
    monkeypatch.setitem(sys.modules, "simunet.loader", loader)
    monkeypatch.setitem(sys.modules, "simunet.smeft", smeft)


def test_simunet_backend_responses(fake_simunet):
    """Responses are K-factor / SM, combined linearly."""
    backend = SIMUnetBackend()
    parameters = [_param("OtG"), _param("Y", {"Olq1": 0.5, "OtG": 1.0})]

    linear, quadratic = backend.dataset_responses(Mock(name="ds"), "EFT_LO", parameters)

    np.testing.assert_allclose(linear, [[0.5, 0.5], [1.5, 1.0]])
    assert quadratic is None


def test_simunet_backend_missing_order(fake_simunet):
    backend = SIMUnetBackend()
    with pytest.raises(KeyError, match="EFT_NLO"):
        backend.dataset_responses(Mock(), "EFT_NLO", [_param("OtG")])


def test_simunet_backend_missing_package(monkeypatch):
    monkeypatch.setitem(sys.modules, "simunet", None)
    monkeypatch.setitem(sys.modules, "simunet.loader", None)
    with pytest.raises(ImportError, match="requires SIMUnet"):
        SIMUnetBackend()


# ---------------------------------------------------------------------------
# Resolution through the reportengine API
# ---------------------------------------------------------------------------


def test_smeft_corrections_from_api(fake_backends):
    """smeft_corrections resolves as a reportengine resource from runcard input."""
    from colibri.api import API
    from colibri.tests.conftest import TEST_DATASETS

    inputs = {
        **TEST_DATASETS,
        "dataset_inputs": [
            {**TEST_DATASETS["dataset_inputs"][0], "smeft_order": "EFT_NLO"}
        ],
    }
    smeft_settings = {"backend": "fake", "parameters": [{"name": "OtG"}]}

    corr = API.smeft_corrections(**inputs, smeft_settings=smeft_settings)
    fk_arrays = API.fast_kernel_arrays(**TEST_DATASETS)

    assert corr.parameter_names == ("OtG",)
    assert corr.linear.shape == (1, fk_arrays[0][0].shape[0])


@pytest.mark.parametrize("level", [0, 1])
def test_smeft_closure_pseudodata_from_api(fake_simunet, monkeypatch, tmp_path, level):
    """Closure data and its noisy version share the same injected shift."""
    from colibri.api import API
    from colibri.tests.conftest import CLOSURE_TEST_PDFSET, T0_PDFSET, TEST_DATASETS
    from simunet.loader import SIMUnetLoader

    inputs = {
        **TEST_DATASETS,
        **CLOSURE_TEST_PDFSET,
        **T0_PDFSET,
        "closure_test_level": level,
    }
    unshifted = API.commondata_tuple(**inputs)[0].central_values
    central = API.commondata_tuple(**{**inputs, "closure_test_level": 0})[
        0
    ].central_values
    ndata = API.data(**inputs).datasets[0].commondata.ndata
    factors = {
        "EFT_LO": {"SM": [2.0] * ndata, "OtG": [1.0] * ndata, "Olq1": [4.0] * ndata}
    }
    monkeypatch.setattr(
        SIMUnetLoader, "load_simu_factors", staticmethod(lambda path: factors)
    )
    inputs["dataset_inputs"] = [
        {**inputs["dataset_inputs"][0], "smeft_order": "EFT_LO"},
        *inputs["dataset_inputs"][1:],
    ]
    # A non-default backend must be used for both maps.
    monkeypatch.setitem(SMEFT_BACKENDS, "shared", SIMUnetBackend)
    monkeypatch.delitem(SMEFT_BACKENDS, "simunet")
    inputs.update(
        forward_map_type="smeft",
        smeft_settings={"backend": "shared", "parameters": [{"name": "OtG"}]},
        closure_test_extra_params_settings={
            "parameters": {"Y": {"value": 0.15, "linear_combination": {"Olq1": 0.5}}}
        },
    )
    shifted = API.commondata_tuple(**inputs)
    np.testing.assert_allclose(shifted[0].central_values, unshifted + 0.15 * central)

    if level == 0:
        injection = API.closure_test_forward_map(**inputs)
        fit = API.forward_map(
            **inputs,
            fixed_pdf=inputs["closure_test_pdf"],
            output_path=tmp_path,
            dump_model=False,
        )
        assert injection is not fit
        assert injection.extra_param_names == ["Y"]
        assert fit.extra_param_names == ["OtG"]
        np.testing.assert_allclose(injection.smeft_kfactor(np.array([1.0])), 2.0)
        np.testing.assert_allclose(fit.smeft_kfactor(np.array([1.0])), 1.5)


def test_closure_and_fit_can_define_the_same_name_differently(fake_simunet):
    from colibri.smeft import closure_test_smeft_corrections

    data = _mock_data(_mock_dataset("SMEFT_DS", 2))
    inputs = _dataset_inputs("SMEFT_DS", orders={"SMEFT_DS": "EFT_LO"})
    fit = _settings("simunet", [_param("Y", {"OtG": 1.0})])
    closure = {"definitions": [_param("Y", {"OtG": 2.0})]}
    injected = closure_test_smeft_corrections(data, inputs, fit, closure)
    fitted = smeft_corrections(data, inputs, fit)
    np.testing.assert_allclose(injected.linear, 2 * fitted.linear)
