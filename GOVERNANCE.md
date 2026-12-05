# Governance

SurgTrack is an open research and engineering project. This document explains
how decisions are made, who maintains the project, and how contributors can
take on more responsibility over time.

## Maintainers

Maintainers are listed in `.github/CODEOWNERS` and `AUTHORS.md`. They are
responsible for:

- Reviewing and merging pull requests.
- Triage of issues and security reports.
- Cutting releases and maintaining the changelog.
- Enforcing the Code of Conduct and the clinical-data policy in `SECURITY.md`.

## Decision Making

The project uses a **lazy-consensus** model:

1. Any contributor may open an issue or discussion describing a proposal.
2. For small changes (documentation, tests, bug fixes), one maintainer approval
   is sufficient to merge.
3. For substantial changes (new detectors, tracker architecture, safety logic,
   public API changes), the proposal stays open for at least five business days
   so that maintainers and users can comment.
4. If consensus cannot be reached, the maintainer most familiar with the
   affected component makes the final decision and records the rationale in the
   pull request or an architecture decision record.
5. Changes to the instrument-counting safety layer require an explicit review
   from a maintainer and must include tests for alarm and trocar-exit behavior.

## Roles

- **Contributor**: Anyone who opens an issue, discussion, or pull request.
- **Reviewer**: A regular contributor who has demonstrated sound judgement and
  may review pull requests. Reviewers are nominated by a maintainer.
- **Maintainer**: A reviewer with merge access, release responsibility, and a
  sustained record of high-quality contributions. New maintainers are nominated
  by an existing maintainer and approved by lazy consensus.

## Release Process

SurgTrack follows [Semantic Versioning](https://semver.org/):

1. Update `CHANGELOG.md` and the version in `pyproject.toml`.
2. Open a release pull request and confirm CI is green.
3. Merge the release pull request into `main`.
4. Create and push an annotated tag, for example `git tag -a v0.2.0 -m "v0.2.0"`.
5. The `Release` workflow builds the source and wheel distributions, verifies
   them with `twine`, and publishes a GitHub release with generated notes.

## Security

Security reports are handled privately as described in `SECURITY.md`. Do not
open a public issue for a suspected vulnerability.

## Code of Conduct

All project spaces are governed by `CODE_OF_CONDUCT.md`. Maintainers may remove
comments, close issues, or block accounts that violate it.

## Amendments

Governance changes are proposed by pull request. They follow the substantial
change process above and take effect after maintainer approval.
