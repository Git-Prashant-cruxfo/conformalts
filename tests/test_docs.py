"""Documentation consistency: links resolve, resources are direct, and the project stays asynchronous."""

import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]
MARKDOWN = [p for p in ROOT.rglob("*.md") if ".git" not in p.parts]
LINK = re.compile(r"(?<!\!)\[[^\]]*\]\(([^)\s]+)\)")


def slug(heading):
    text = re.sub(r"[^\w\s-]", "", heading.strip().lower())
    return re.sub(r"\s+", "-", text)


def anchors(path):
    return {slug(m.group(1)) for m in re.finditer(r"^#+\s+(.*)$", path.read_text(), re.M)}


def test_internal_markdown_links_and_anchors_resolve():
    for path in MARKDOWN:
        for target in LINK.findall(path.read_text()):
            if target.startswith(("http://", "https://", "mailto:")):
                continue
            file_part, _, fragment = target.partition("#")
            resolved = (path.parent / file_part).resolve() if file_part else path
            assert resolved.exists(), f"{path.relative_to(ROOT)}: broken link {target}"
            if fragment and resolved.suffix == ".md":
                assert fragment in anchors(resolved), f"{path.relative_to(ROOT)}: missing anchor {target}"


def test_public_repository_has_no_internal_or_obsolete_documents():
    for name in ("grading_rubric", "registration_blurb", "resume_bullets"):
        assert not (ROOT / "docs" / f"{name}.md").exists()
    text = "\n".join(p.read_text() for p in MARKDOWN).lower()
    for obsolete in ("grading_rubric", "registration_blurb", "resume_bullets", "certificate"):
        assert obsolete not in text, obsolete


def test_the_collaboration_model_is_asynchronous_only():
    collaboration = (ROOT / "docs" / "collaboration.md").read_text()
    assert "## Meetings" not in collaboration
    assert re.search(r"no scheduled meetings", collaboration, re.I) and "video calls" in collaboration
    text = "\n".join(p.read_text() for p in MARKDOWN).lower()
    for obsolete in ("meet to discuss", "in meetings", "weekly team meeting for", "attend the"):
        assert obsolete not in text, obsolete


def _weekly_resource_section(week):
    readme = (ROOT / f"week{week}" / "README.md").read_text(encoding="utf-8")
    match = re.search(rf"^## Week {week} resources.*?(?=^## )", readme, re.M | re.S)
    assert match, f"Week {week} resource section is missing in week{week}/README.md"
    return match.group(0)


def test_every_week_has_four_or_five_direct_videos_with_durations():
    all_markdown = "\n".join(p.read_text(encoding="utf-8") for p in MARKDOWN)
    assert "youtube.com/results" not in all_markdown
    all_ids = []
    for week in range(1, 5):
        section = _weekly_resource_section(week)
        ids = re.findall(r"\]\(https://www\.youtube\.com/watch\?v=([\w-]{11})\)", section)
        assert 4 <= len(ids) <= 5, f"Week {week} has {len(ids)} videos, expected 4-5"
        assert not re.search(r"\|\s*\?\s*\|", section), f"Week {week} contains an unverified duration"
        all_ids.extend(ids)
    assert len(all_ids) == len(set(all_ids)), "A video is repeated across weeks"


def test_each_week_has_direct_full_text_paper_pdfs():
    for week in range(1, 5):
        section = _weekly_resource_section(week)
        direct_pdfs = re.findall(r"\[Direct PDF\]\((https?://[^)]+)\)", section)
        assert 2 <= len(direct_pdfs) <= 4, f"Week {week} needs 2-4 direct paper PDFs"
        assert all("/pdf/" in url or ".pdf" in url.lower() for url in direct_pdfs)
        assert not re.search(r"arxiv\.org/abs/|doi\.org/|/Abstract\.html", section, re.I)


def test_resources_md_is_an_index_and_weekly_readmes_are_self_contained():
    index_text = (ROOT / "RESOURCES.md").read_text(encoding="utf-8")
    assert "youtube.com" not in index_text
    for week in range(1, 5):
        assert f"week{week}/README.md#week-{week}-resources" in index_text
        readme = (ROOT / f"week{week}" / "README.md").read_text(encoding="utf-8")
        assert f"## Week {week} resources" in readme


COLAB_URL = "https://colab.research.google.com/github/Git-Prashant-cruxfo/conformalts/blob/master/ConformalTS_Colab.ipynb"


def test_week1_is_learning_only_with_a_direct_colab_link():
    text = (ROOT / "week1" / "README.md").read_text(encoding="utf-8")
    assert COLAB_URL in text
    early = text[:1500].lower()
    assert "no submission" in early
    for obsolete in ("pair summary", "peer reply", "post a short explanation", "every mentee must"):
        assert obsolete not in text.lower(), obsolete


def test_week2_defines_individual_midterm_submission_and_report_sections():
    text = (ROOT / "week2" / "README.md").read_text(encoding="utf-8")
    assert "individual package" in text
    assert "report PDF" in text and "executed notebook" in text
    assert "official WiDS process" in text
    assert 'RUN_MODE = "week2_baseline"' in text
    assert "ACI" in text and "Week 3" in text
    template = (ROOT / "reports" / "midterm_report.md").read_text(encoding="utf-8")
    assert "independent work" in template
    for number, title in enumerate(("Research objective and progress", "Dataset and experimental protocol",
                                    "Methods studied and evaluated so far", "Preliminary results", "Interpretation",
                                    "Limitations and next steps"), 1):
        assert f"**{number}. {title}" in text, title


def test_main_readme_distinguishes_week1_week2_and_final_deliverables():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert COLAB_URL in text
    for needle in ("Week 1", "Week 2", "Week 3", "Week 4", "Individual report PDF", "one final report PDF"):
        assert needle in text, needle


def test_github_only_workspace_files_and_links_exist():
    for path in (
        "docs/team_research_log.md",
        "results/results_summary.md",
        "results/figures/README.md",
        "reports/README.md",
        "reports/midterm_report.md",
        "reports/final_report.md",
        "submissions/README.md",
        "submissions/midterm/README.md",
        "submissions/final/README.md",
        ".github/ISSUE_TEMPLATE/research_observation.md",
    ):
        assert (ROOT / path).is_file(), path

    collaboration = (ROOT / "docs" / "collaboration.md").read_text(encoding="utf-8")
    assert "WhatsApp" in collaboration and "GitHub" in collaboration and "Colab" in collaboration
    assert "no scheduled meetings" in collaboration.lower()


def test_results_documentation_matches_notebook_exports():
    readme = (ROOT / "results" / "README.md").read_text(encoding="utf-8")
    summary = (ROOT / "results" / "results_summary.md").read_text(encoding="utf-8")
    for name in (
        "per_origin_interval_metrics.csv",
        "point_forecast_metrics.csv",
        "validation_model_selection.csv",
        "summary_across_origins.csv",
    ):
        assert name in readme
        assert name in summary
    assert "primary_results.csv" not in readme + summary

    for columns in (
        ("dataset", "origin", "scenario", "magnitude", "change_point", "method", "is_sensitivity", "coverage",
         "mean_width", "interval_score", "pre_coverage", "post_coverage", "pre_width", "post_width",
         "width_inflation", "post_coverage_deficit", "excess_misses", "recovered", "recovery_time", "boundary_rate"),
        ("dataset", "origin", "scenario", "magnitude", "change_point", "forecaster", "mae", "rmse"),
        ("n_estimators", "val_rmse", "dataset", "origin", "selected"),
    ):
        assert all(column in summary for column in columns)


def test_common_csv_upload_test_is_documented_consistently():
    source = (ROOT / "tools" / "build_notebook.py").read_text(encoding="utf-8")
    week4 = (ROOT / "week4" / "README.md").read_text(encoding="utf-8")
    datasets = (ROOT / "docs" / "datasets.md").read_text(encoding="utf-8")
    notebook = (ROOT / "ConformalTS_Colab.ipynb").read_text(encoding="utf-8")
    uci_url = "https://archive.ics.uci.edu/dataset/374/appliances-energy-prediction"
    for text in (source, week4, datasets, notebook):
        assert uci_url in text
        assert "energydata_complete.csv" in text
        assert "`date`" in text and "`Appliances`" in text
        assert "19,735" in text
        assert "first 150 data rows" in text
        assert "fewer than 200 observations" in text


def test_weekly_submission_rules_and_report_placeholders_are_consistent():
    week1 = (ROOT / "week1" / "README.md").read_text(encoding="utf-8").lower()
    week3 = (ROOT / "week3" / "README.md").read_text(encoding="utf-8").lower()
    week4 = (ROOT / "week4" / "README.md").read_text(encoding="utf-8").lower()
    midterm = (ROOT / "reports" / "midterm_report.md").read_text(encoding="utf-8")
    final = (ROOT / "reports" / "final_report.md").read_text(encoding="utf-8")

    assert "no submission" in week1
    assert "no separate formal report" in week3
    assert "two final deliverables" in week4
    assert "ACI and distribution-shift experiments are **not** completed" in midterm
    assert "[Insert your verified ETTh1 results.]" in midterm
    assert "[Insert evidence-based abstract" in final

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "Individual report PDF" in readme
    assert "one final report PDF" in readme
    assert "well-researched report" in (ROOT / "RESOURCES.md").read_text(encoding="utf-8")
    assert "well-researched report" in week4
    final_report = (ROOT / "reports" / "final_report.md").read_text(encoding="utf-8").lower()
    final_submission = (ROOT / "submissions" / "final" / "README.md").read_text(encoding="utf-8").lower()
    assert "target length" not in final_report
    assert "excluding references" not in final_submission


def test_two_phase_workflow_has_no_old_team_midterm_language():
    text = "\n".join(p.read_text(encoding="utf-8") for p in MARKDOWN).lower()
    for obsolete in (
        "one collaborative team submission",
        "one team midterm",
        "one shared week 2 notebook",
        "one shared executed colab notebook",
        "nobody submits individually",
        "mandatory week 2 pair",
        "ten mentees",
        "two mentors and ten mentees",
        "all ten mentees",
        "mentor-controlled",
        "ten individual submissions",
        "ten copies",
        "do not add all ten",
    ):
        assert obsolete not in text, obsolete

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "Weeks 1-2 are individual" in readme
    assert "Weeks 3-4 are collaborative" in readme
    assert "Individual report PDF" in readme
    assert "one final report PDF" in readme


def test_public_docs_do_not_require_external_document_sharing():
    text = "\n".join(p.read_text(encoding="utf-8") for p in MARKDOWN).lower()
    for obsolete in ("share one google drive", "share the executed notebook through google", "save a copy in drive"):
        assert obsolete not in text, obsolete
