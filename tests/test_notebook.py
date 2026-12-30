"""Structural validation of the notebook (execution is covered by tools/run_notebook.py)."""
import ast
from pathlib import Path

import nbformat

NB = Path(__file__).resolve().parents[1] / "notebooks" / "Dog_Breed_Classification_120_Advanced.ipynb"
URL = "https://d3ilbtxij3aepc.cloudfront.net/projects/CNN-PROJECT-1-6/dog-breed-120.zip"
REQUIRED_LABELS = ("Purpose", "Key variables", "Expected output", "Why it matters", "Common errors")


def _nb():
    nb = nbformat.read(NB, as_version=4)
    nbformat.validate(nb)
    return nb


def test_notebook_valid_and_contains_exact_url():
    nb = _nb()
    assert any(f'DATASET_URL = "{URL}"' in c.source for c in nb.cells if c.cell_type == "code")


def test_every_code_cell_has_preceding_markdown_with_teaching_fields():
    cells = _nb().cells
    for i, c in enumerate(cells):
        if c.cell_type == "code":
            prev = cells[i - 1]
            assert prev.cell_type == "markdown", f"code cell {i} has no preceding markdown"
            for label in REQUIRED_LABELS:
                assert label in prev.source, f"cell {i}: explanation misses '{label}'"


def test_code_cells_are_valid_python_and_toc_exists():
    cells = _nb().cells
    assert any(c.cell_type == "markdown" and c.source.startswith("## Table of contents") for c in cells)
    for i, c in enumerate(cells):
        if c.cell_type == "code":
            ast.parse(c.source)


def test_test_set_not_built_before_evaluation_section():
    cells = _nb().cells
    first = next(i for i, c in enumerate(cells) if c.cell_type == "code" and "test_ds" in c.source)
    heading = [c.source for c in cells[:first] if c.cell_type == "markdown" and c.source.startswith("## 10.")]
    assert heading, "test dataset is created before the test-evaluation section"
