"""
colibri.tests.test_external_loglikelihood.py

Tests for the external log-likelihood module.
"""

import logging
import pathlib
import textwrap

import pytest

from colibri.external_loglikelihood import (
    load_external_loglikelihoods,
    resolve_external_path,
)


def write_module(tmp_path, filename, body):
    """Write a python module with the given (dedented) body and return its path."""
    path = tmp_path / filename
    path.write_text(textwrap.dedent(body))
    return path


SIMPLE_MODULE = """
    class MyTerm:
        def __init__(self, strength):
            self.strength = strength

        def compute_loglikelihood(self, pdf, predictions=None):
            return self.strength
"""


def test_loads_class_and_forwards_runcard_kwargs(tmp_path):
    path = write_module(tmp_path, "my_term.py", SIMPLE_MODULE)

    objs = load_external_loglikelihoods(
        {"MyTerm": {"path": path, "strength": 3.0}}, available={}
    )

    assert len(objs) == 1
    assert type(objs[0]).__name__ == "MyTerm"
    assert objs[0].strength == 3.0
    assert objs[0].compute_loglikelihood(None) == 3.0


def test_accepts_path_as_string(tmp_path):
    path = write_module(tmp_path, "my_term.py", SIMPLE_MODULE)

    objs = load_external_loglikelihoods(
        {"MyTerm": {"path": str(path), "strength": 1.0}}, available={}
    )

    assert objs[0].strength == 1.0


def test_empty_input_returns_empty_list():
    assert load_external_loglikelihoods({}, available={"FIT_XGRID": [1, 2, 3]}) == []


def test_injects_only_declared_arguments(tmp_path):
    path = write_module(
        tmp_path,
        "needs_xgrid.py",
        """
        class NeedsXgrid:
            def __init__(self, FIT_XGRID, scale):
                self.xgrid = FIT_XGRID
                self.scale = scale

            def compute_loglikelihood(self, pdf, predictions=None):
                return 0.0
        """,
    )
    available = {"FIT_XGRID": [0.1, 0.5, 1.0], "pdf_model": object()}

    objs = load_external_loglikelihoods(
        {"NeedsXgrid": {"path": path, "scale": 2.0}}, available=available
    )

    assert objs[0].xgrid == [0.1, 0.5, 1.0]
    assert objs[0].scale == 2.0


def test_undeclared_available_objects_are_not_passed(tmp_path):
    """A constructor that does not declare `pdf_model` must not receive it."""
    path = write_module(tmp_path, "my_term.py", SIMPLE_MODULE)

    # would raise TypeError if pdf_model were passed to MyTerm.__init__
    objs = load_external_loglikelihoods(
        {"MyTerm": {"path": path, "strength": 1.0}},
        available={"pdf_model": object(), "FIT_XGRID": [1, 2, 3]},
    )

    assert len(objs) == 1


def test_class_without_init_loads(tmp_path):
    path = write_module(
        tmp_path,
        "no_init.py",
        """
        class NoInit:
            def compute_loglikelihood(self, pdf, predictions=None):
                return 0.0
        """,
    )

    objs = load_external_loglikelihoods({"NoInit": {"path": path}}, available={})

    assert type(objs[0]).__name__ == "NoInit"


def test_multiple_entries_preserve_runcard_order(tmp_path):
    path_a = write_module(
        tmp_path,
        "term_a.py",
        """
        class TermA:
            def compute_loglikelihood(self, pdf, predictions=None):
                return 1.0
        """,
    )
    path_b = write_module(
        tmp_path,
        "term_b.py",
        """
        class TermB:
            def compute_loglikelihood(self, pdf, predictions=None):
                return 2.0
        """,
    )

    objs = load_external_loglikelihoods(
        {"TermB": {"path": path_b}, "TermA": {"path": path_a}}, available={}
    )

    assert [type(o).__name__ for o in objs] == ["TermB", "TermA"]


def test_input_dict_is_not_mutated(tmp_path):
    """The loader pops `path` from a copy, so the parsed runcard stays intact."""
    path = write_module(tmp_path, "my_term.py", SIMPLE_MODULE)
    external = {"MyTerm": {"path": path, "strength": 1.0}}

    load_external_loglikelihoods(external, available={})

    assert external == {"MyTerm": {"path": path, "strength": 1.0}}


def test_logs_script_path(tmp_path, caplog):
    path = write_module(tmp_path, "my_term.py", SIMPLE_MODULE)

    with caplog.at_level(logging.INFO, logger="colibri.external_loglikelihood"):
        load_external_loglikelihoods(
            {"MyTerm": {"path": path, "strength": 1.0}}, available={}
        )

    assert any(
        "MyTerm" in record.getMessage() and str(path) in record.getMessage()
        for record in caplog.records
    )


# ---------------------------------------------------------------------------
# load_external_loglikelihoods: error paths
# ---------------------------------------------------------------------------


def test_missing_file_raises(tmp_path):
    missing = tmp_path / "does_not_exist.py"

    with pytest.raises(FileNotFoundError, match="MyTerm"):
        load_external_loglikelihoods({"MyTerm": {"path": missing}}, available={})


def test_missing_class_raises(tmp_path):
    path = write_module(tmp_path, "my_term.py", SIMPLE_MODULE)

    with pytest.raises(AttributeError, match="defines no class named 'WrongName'"):
        load_external_loglikelihoods({"WrongName": {"path": path}}, available={})


def test_missing_compute_loglikelihood_raises(tmp_path):
    path = write_module(
        tmp_path,
        "no_method.py",
        """
        class NoMethod:
            pass
        """,
    )

    with pytest.raises(AttributeError, match="compute_loglikelihood"):
        load_external_loglikelihoods({"NoMethod": {"path": path}}, available={})


def test_non_callable_compute_loglikelihood_raises(tmp_path):
    path = write_module(
        tmp_path,
        "bad_attr.py",
        """
        class BadAttr:
            compute_loglikelihood = 5.0
        """,
    )

    with pytest.raises(AttributeError, match="compute_loglikelihood"):
        load_external_loglikelihoods({"BadAttr": {"path": path}}, available={})


def test_old_method_name_compute_chi2_is_rejected(tmp_path):
    """The contract is compute_loglikelihood, not smefit's compute_chi2."""
    path = write_module(
        tmp_path,
        "old_name.py",
        """
        class OldName:
            def compute_chi2(self, pdf, predictions=None):
                return 0.0
        """,
    )

    with pytest.raises(AttributeError, match="compute_loglikelihood"):
        load_external_loglikelihoods({"OldName": {"path": path}}, available={})


def test_runcard_key_clashing_with_injected_object_raises(tmp_path):
    path = write_module(
        tmp_path,
        "needs_xgrid.py",
        """
        class NeedsXgrid:
            def __init__(self, FIT_XGRID):
                self.xgrid = FIT_XGRID

            def compute_loglikelihood(self, pdf, predictions=None):
                return 0.0
        """,
    )

    with pytest.raises(ValueError, match="FIT_XGRID"):
        load_external_loglikelihoods(
            {"NeedsXgrid": {"path": path, "FIT_XGRID": [1, 2, 3]}},
            available={"FIT_XGRID": [0.1, 0.5, 1.0]},
        )


def test_unknown_runcard_kwarg_raises_type_error(tmp_path):
    path = write_module(tmp_path, "my_term.py", SIMPLE_MODULE)

    with pytest.raises(TypeError):
        load_external_loglikelihoods(
            {"MyTerm": {"path": path, "strength": 1.0, "typo_key": 5}}, available={}
        )


def test_missing_required_kwarg_raises_type_error(tmp_path):
    path = write_module(tmp_path, "my_term.py", SIMPLE_MODULE)

    with pytest.raises(TypeError):
        load_external_loglikelihoods({"MyTerm": {"path": path}}, available={})


def test_error_inside_user_module_propagates(tmp_path):
    path = write_module(
        tmp_path,
        "broken.py",
        """
        raise RuntimeError("module is broken")
        """,
    )

    with pytest.raises(RuntimeError, match="module is broken"):
        load_external_loglikelihoods({"Broken": {"path": path}}, available={})


def test_failed_load_does_not_log_success(tmp_path, caplog):
    path = write_module(
        tmp_path,
        "no_method.py",
        """
        class NoMethod:
            pass
        """,
    )

    with caplog.at_level(logging.INFO, logger="colibri.external_loglikelihood"):
        with pytest.raises(AttributeError):
            load_external_loglikelihoods({"NoMethod": {"path": path}}, available={})

    assert not any(
        "Running with external likelihood" in r.getMessage() for r in caplog.records
    )


# ---------------------------------------------------------------------------
# resolve_external_path
# ---------------------------------------------------------------------------


def test_resolve_absolute_path_is_unchanged(tmp_path):
    p = tmp_path / "file.py"

    assert resolve_external_path(p) == p.resolve()
    assert resolve_external_path(str(p)) == p.resolve()


def test_resolve_relative_path_uses_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    resolved = resolve_external_path("sub/file.py")

    assert resolved == (tmp_path / "sub" / "file.py").resolve()
    assert resolved.is_absolute()


def test_resolve_expands_user(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))  # Windows

    resolved = resolve_external_path("~/file.py")

    assert resolved == (tmp_path / "file.py").resolve()


def test_resolve_normalises_dot_segments(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    resolved = resolve_external_path("a/../b/file.py")

    assert resolved == (tmp_path / "b" / "file.py").resolve()


def test_resolve_returns_path_object(tmp_path):
    assert isinstance(resolve_external_path(str(tmp_path / "f.py")), pathlib.Path)
