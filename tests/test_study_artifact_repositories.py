from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import pandas as pd
import pytest

from ips_learning.visualization.utils import (
    FigureRepository,
    TableRepository,
    StudyFigureRepository,
    StudyTableRepository,
)


def test_study_figure_repository_path(tmp_path: Path) -> None:
    repo = StudyFigureRepository(root_dir=tmp_path)

    path = repo.stage_dir(
        study_name="scalability",
        stage_name="summary",
    )

    assert path == (
        tmp_path
        / "studies"
        / "scalability"
        / "figures"
        / "summary"
    )
    assert path.is_dir()


def test_study_table_repository_path(tmp_path: Path) -> None:
    repo = StudyTableRepository(root_dir=tmp_path)

    path = repo.stage_dir(
        study_name="scalability",
        stage_name="summary",
    )

    assert path == (
        tmp_path
        / "studies"
        / "scalability"
        / "tables"
        / "summary"
    )
    assert path.is_dir()


@pytest.fixture
def project_root(tmp_path, monkeypatch):
    project = tmp_path.resolve() / "project"
    (project / "src" / "ips_learning").mkdir(parents=True)
    (project / "pyproject.toml").write_text("", encoding="utf-8")
    notebooks = project / "notebooks"
    notebooks.mkdir()
    monkeypatch.chdir(notebooks)
    return project


@pytest.mark.parametrize(
    "repo_class, kwargs, directory",
    [
        (TableRepository, {"system_name": "kuramoto"}, "kuramoto/tables"),
        (
            TableRepository,
            {"system_name": "kuramoto", "profile_name": "profile1"},
            "kuramoto/profile1/tables",
        ),
        (
            StudyTableRepository,
            {"study_name": "scalability"},
            "studies/scalability/tables",
        ),
    ],
)
def test_table_saves_report_project_relative_paths(
    project_root, repo_class, kwargs, directory
):
    repo = repo_class(root_dir=project_root / "artifacts")
    df = pd.DataFrame({"value": [1.0, 2.0]})
    expected = Path("artifacts") / directory / "summary"

    # Saving from notebooks must still write under the project's artifacts.
    outputs = repo.save(df, stage_name="summary", file_name="results", **kwargs)

    assert outputs == {
        "csv": str(expected / "results.csv"),
        "tex": str(expected / "results.tex"),
    }
    pd.testing.assert_frame_equal(
        pd.read_csv(project_root / outputs["csv"]), df
    )
    assert "\\begin{tabular}" in (project_root / outputs["tex"]).read_text()

    # Individual saves use the same base and preserve their Path return type.
    csv_path = repo.save_csv(df, stage_name="summary", file_name="csv_only", **kwargs)
    tex_path = repo.save_tex(df, stage_name="summary", file_name="tex_only", **kwargs)
    assert csv_path == expected / "csv_only.csv"
    assert tex_path == expected / "tex_only.tex"
    assert (project_root / csv_path).is_file()
    assert (project_root / tex_path).is_file()


@pytest.mark.parametrize(
    "repo_class, kwargs, directory",
    [
        (FigureRepository, {"system_name": "kuramoto"}, "kuramoto/figures"),
        (
            FigureRepository,
            {"system_name": "kuramoto", "profile_name": "profile1"},
            "kuramoto/profile1/figures",
        ),
        (
            StudyFigureRepository,
            {"study_name": "scalability"},
            "studies/scalability/figures",
        ),
    ],
)
def test_figure_saves_report_project_relative_paths(
    project_root, repo_class, kwargs, directory
):
    repo = repo_class(root_dir=project_root / "artifacts")
    expected = Path("artifacts") / directory / "summary"
    fig, ax = plt.subplots(figsize=(1, 1))
    ax.plot([0, 1], [0, 1])
    try:
        path = repo.save(
            fig, stage_name="summary", file_name="plot", dpi=30, close=False, **kwargs
        )
        assert path == expected / "plot.png"
        assert (project_root / path).is_file()
        assert (project_root / path.with_suffix(".pdf")).is_file()

        animation = FuncAnimation(fig, lambda _: [], frames=1)
        gif_path = repo.save_gif(
            animation, stage_name="summary", file_name="animation", **kwargs
        )
        assert gif_path == expected / "animation.gif"
        assert (project_root / gif_path).is_file()
    finally:
        plt.close(fig)


def test_relative_root_is_resolved_before_working_directory_changes(
    project_root, monkeypatch
):
    monkeypatch.chdir(project_root)
    repo = TableRepository(root_dir="artifacts")
    monkeypatch.chdir(project_root / "notebooks")

    path = repo.save_csv(
        pd.DataFrame({"value": [1]}),
        system_name="kuramoto",
        stage_name="summary",
        file_name="results",
    )

    assert path == Path("artifacts/kuramoto/tables/summary/results.csv")
    assert (project_root / path).is_file()


def test_custom_artifact_directory_uses_explicit_project_root(project_root):
    repo = TableRepository(
        root_dir=project_root / "outputs" / "tables", project_root=project_root
    )

    outputs = repo.save(
        pd.DataFrame({"value": [1]}),
        system_name="kuramoto",
        stage_name="summary",
        file_name="results",
        save_tex=False,
    )

    assert outputs == {
        "csv": "outputs/tables/kuramoto/tables/summary/results.csv"
    }
    assert (project_root / outputs["csv"]).is_file()
