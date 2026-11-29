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


def test_videos_are_direct_links_never_search_pages():
    text = (ROOT / "RESOURCES.md").read_text()
    assert "youtube.com/results" not in "\n".join(p.read_text() for p in MARKDOWN)
    ids = re.findall(r"\]\(https://www\.youtube\.com/watch\?v=([\w-]{11})\)", text)
    assert len(ids) == len(set(ids)) >= 20  # every video is listed once, with a direct watch URL


def test_every_weekly_readme_links_to_its_resource_section_instead_of_duplicating_lists():
    for week in range(1, 5):
        readme = (ROOT / f"week{week}" / "README.md").read_text()
        assert f"../RESOURCES.md#week-{week}-" in readme
        assert "youtube.com" not in readme and "arxiv.org" not in readme
