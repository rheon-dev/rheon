"""The static checks: the tests that need no build, which run first.

A check of the repository's text -- the writing rules, the test tiers, the
source-size cap, the changelog's shape, the dependency policy, the plan
references -- reads files and needs neither the extension nor a Rust
binary. ``scripts/gate.sh`` runs these first, in both tiers, before any
Rust build, and stops there when one fails; ``scripts/quick.sh`` runs them on
every run. One of them failing used to surface only at the end of a gate,
after its Rust tests. Each test here carries the ``static`` mark
(``tests/conftest.py``), and every later pytest run of the gate leaves the
mark out, so between the two runs every test runs once.

They run with ``RHEON_STATIC_CHECKS=1``, under which the extension is
unimportable and no binary is built (``tests/_site/without_extension.py``):
a check that read the extension would read whatever build the checkout last
held. So a test that needs either fails there, and belongs in
``NEEDS_THE_BUILD`` or out of ``FILES``.

A child interpreter is held to the same: the static checks run with
``tests/_site/static`` first on PYTHONPATH, whose ``sitecustomize.py``
installs the block in every interpreter they start.

Left out on purpose, since they need the build: the API snapshot
(``tests/test_api_surface.py``, which reads the extension's signatures) and
the generated pages (``tests/test_outputs_doc.py`` and the like, whose
generators run the models).

    python tests/static_checks.py     # the files, one a line, for the scripts
"""

from __future__ import annotations

import sys

#: The test files whose tests are static checks, but those in
#: ``NEEDS_THE_BUILD``. Each passed with the extension and cargo's builds
#: blocked.
FILES = (
    "tests/test_accepted_run.py",
    "tests/test_advisories.py",
    "tests/test_budgets.py",
    "tests/test_changelog_shape.py",
    "tests/test_ci_cost_policy.py",
    "tests/test_ci_status.py",
    "tests/test_data_and_reference.py",
    "tests/test_defect_pins.py",
    "tests/test_dependency_policy.py",
    "tests/test_dev_loop.py",
    "tests/test_doc_structure.py",
    "tests/test_docs_math_renders.py",
    "tests/test_memory_scope.py",
    "tests/test_message_links.py",
    "tests/test_models_families.py",
    "tests/test_mutants_report.py",
    "tests/test_no_plan_references.py",
    "tests/test_offline_skips.py",
    "tests/test_old_names.py",
    "tests/test_performance_page.py",
    "tests/test_plan_references.py",
    "tests/test_platform_calls.py",
    "tests/test_py_mutants.py",
    "tests/test_pypi_readme.py",
    "tests/test_reference_ewm_moments.py",
    "tests/test_release_packaging.py",
    "tests/test_repo_hygiene.py",
    "tests/test_script_output_encoding.py",
    "tests/test_stream_typing.py",
    "tests/test_test_impact.py",
    "tests/test_tiers.py",
    "tests/test_validation_doc.py",
    "tests/test_vm_checks.py",
    "tests/test_writing_checks.py",
    "tests/test_yanks.py",
)

#: Tests in ``FILES`` that read the extension or run a binary, by the part
#: of the node id after the file (a test's name, or its name and parameter):
#: they run with the rest of the suite, after the build.
NEEDS_THE_BUILD = {
    "tests/test_tiers.py": (
        # It collects the whole suite in a child pytest.
        "test_the_shards_partition_what_pytest_collects",
    ),
    "tests/test_validation_doc.py": (
        # scripts/validate.py runs the models.
        "test_the_committed_document_is_what_the_code_produces",
        "test_it_still_measures_the_defaults_it_claims_to",
    ),
    "tests/test_no_plan_references.py": (
        # The public docstrings and the command line's help.
        "test_the_docstrings_were_found",
        "test_no_public_docstring_cites_the_plan_a_task_a_review_or_a_record",
        "test_the_command_lines_help_cites_nothing",
    ),
    "tests/test_writing_checks.py": (
        # The docstrings' checks read the package's objects.
        "test_writing_ratchet_toml_holds[docstrings]",
        "test_writing_ratchet_toml_holds[vocabulary]",
        "test_each_check_reads_what_it_governs",
    ),
}


def is_static(nodeid: str) -> bool:
    """Whether the test ``nodeid`` (``tests/test_x.py::name[param]``) is a
    static check."""
    path, _, rest = nodeid.partition("::")
    path = path.replace("\\", "/")
    if path not in FILES:
        return False
    return not any(
        rest == name or rest.startswith(f"{name}[") for name in NEEDS_THE_BUILD.get(path, ())
    )


if __name__ == "__main__":
    sys.stdout.write("".join(f"{f}\n" for f in FILES))
