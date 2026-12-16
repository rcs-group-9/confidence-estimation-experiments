# Repository settings to apply on GitHub

These settings cannot be stored in a local Git repository. Apply them when this repository is connected to its GitHub remote, then review them as the contributor group grows.

1. Set `main` as the default branch and keep the repository description group-wide: independent confidence estimation experiments for the RCS Group 9 research project.
2. Protect `main` with a ruleset: require a pull request and at least one approval before merge; block force pushes and deletion. Keep a maintainer recovery route for genuine emergencies.
3. Enable Issues and pull requests. The local `.github` directory provides issue forms and a pull request template once pushed.
4. Decide whether private-repository forking should be allowed at the organization level. If it is disabled, contributors need repository access and should use branches.
5. Grant write access only to contributors who need to push branches, and review permissions periodically. Keep secrets in GitHub Actions secrets or local environment variables, never in the repository.
6. Avoid making a required status check until a check actually exists and runs reliably for the relevant experiments. Independent folders do not need a single shared test command.

When Jira is available, use the issue key in the branch name and link the issue in the pull request. Until then, name the branch after the experiment and task. The protection rule should enforce reviewed pull requests when the repository is published.
