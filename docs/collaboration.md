# ConformalTS Collaboration Manual

ConformalTS is one shared research project for two mentors and ten mentees. The team has one research question, one
common experimental pipeline, one research log, one results record, one midterm report, one final report and one
canonical notebook. It does not have ten separate projects or report drafts.

## Platform responsibilities

| Platform | Primary role |
|---|---|
| WhatsApp | Primary conversation for questions, paper discussion, conceptual explanation, Colab troubleshooting, preliminary observations and coordination. |
| GitHub | Permanent workspace for documentation, verified findings, experiment records, report drafts, Issues, reviewed contributions and archived deliverables. |
| Google Colab | Experiment execution only. Students use temporary copies or sessions; no shared Google document or Drive submission is required. |

The mentors privately share the WhatsApp invitation. Do not publish the invitation link, phone numbers or private
participant details in this repository.

## Four-week operating plan

| Week | Research work | GitHub record | Submission |
|---|---|---|---|
| 1 | Learning and familiarisation | Optional approved clarifications only | None |
| 2 | ETTh1 baselines and initial interval methods | Results, experiment log and midterm report draft | One team midterm submission |
| 3 | ACI and distribution shifts | Updated results and team research log | None |
| 4 | Appliances, cross-dataset analysis and final writing | Final results and report draft | Two final deliverables |

Week 1 is learning-only. Week 3 has no separate report. Week 4 has exactly two final deliverables.

## Asynchronous workflow

The project has no scheduled meetings, live lectures, presentations, video calls or attendance requirements. Participants
work at their own pace through the weekly guides.

1. Read the assigned weekly guide and relevant resources.
2. Run the assigned Colab sections in a temporary copy.
3. Discuss questions and preliminary observations in WhatsApp.
4. Submit a [Research Observation issue](../.github/ISSUE_TEMPLATE/research_observation.md) only when a durable,
   reviewed record is useful.
5. A designated editor consolidates accepted findings into the [team research log](team_research_log.md), results table
   and report drafts.
6. Propose focused documentation or code changes through a Pull Request.

Important findings and approved methodology decisions must be preserved in GitHub so they are not lost in chat history.
Ordinary questions do not need an issue.

## Mentor responsibilities

- Privately share the WhatsApp invitation and official WiDS submission links.
- Explain methodology and approve protocol changes.
- Review research observations before they become accepted conclusions.
- Approve report drafts, source-code changes and archived team snapshots.
- Maintain the canonical notebook and the repository's scientific integrity.
- Ensure public files contain no credentials, tokens, raw datasets or private participant information.

## Mentee responsibilities

- Learn the methods and run the assigned notebook sections.
- Verify outputs and understand the limitations.
- Discuss findings in WhatsApp.
- Submit research observations when a permanent record is useful.
- Review team conclusions and report sections.
- Propose focused changes through Issues or Pull Requests when appropriate.

No mentee is required to install Git, clone the repository or submit a Pull Request for ordinary participation.

## Research records

- [Team research log](team_research_log.md): accepted findings and approved decisions.
- [Experiment log](experiment_log.md): individual run metadata and corrections.
- [Results record](../results/README.md): verified notebook exports and interpretation.
- [Results summary](../results/results_summary.md): interpretation and aggregate summaries.
- [Midterm report draft](../reports/midterm_report.md): Week 2 team draft.
- [Final report draft](../reports/final_report.md): final team draft.

Do not invent results or pre-fill these records with fictional findings.

## Notebook workflow

The root `ConformalTS_Colab.ipynb` is the canonical notebook generated from `src/conformalts/` and
`tools/build_notebook.py`. Students open it in Colab and run their own temporary copies. One designated notebook editor,
coordinated with the mentors, maintains the agreed team execution.

Other mentees may run independent temporary copies. Verified findings are transferred to the common records. The
designated editor downloads or exports the agreed executed notebook and submits it through a branch and Pull Request,
or mentors archive the approved snapshot. Exactly one mentor-approved Week 2 team snapshot may be archived under
`submissions/midterm/`; personal copies and uncontrolled executed uploads are prohibited. Ten separate notebook
submissions are not required. Only mentors regenerate the canonical root notebook, and the Week 4 final notebook must
remain identical to it after validation.

## Reporting and review

The [starter issue backlog](starter_issues.md) is optional and unassigned. Pull Requests are used only for genuine
changes, not ordinary participation. A documentation or code change is reviewed by one mentee and approved by a mentor.
Software changes must preserve the scientific protocol and include appropriate tests.

The official WiDS manager provides submission URLs. GitHub is a working and archival repository; it does not replace
the official portal.
