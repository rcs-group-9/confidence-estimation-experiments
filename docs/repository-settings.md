# Repository settings to apply on GitHub

These settings cannot be stored in a local Git repository. Apply them when this repository is connected to its GitHub remote, then review them as the contributor group grows.

1. Set `main` as the default branch and keep the repository description group-wide: independent confidence estimation experiments for the RCS Group 9 research project.
2. Protect `main` with a ruleset: require a pull request and at least one approval before merge; block force pushes and deletion. Keep a maintainer recovery route for genuine emergencies.
3. Enable Issues and pull requests. The local `.github` directory provides issue forms and a pull request template once pushed.
4. Decide whether private-repository forking should be allowed at the organization level. Until it is enabled, contributors need repository access and should use branches. Update `CONTRIBUTING.md` if the policy changes.
5. Grant write access only to contributors who need to push branches, and review permissions periodically. Keep secrets in GitHub Actions secrets or local environment variables, never in the repository.
6. Avoid making a required status check until a check actually exists and runs reliably for the relevant experiments. Independent folders do not need a single shared test command.

The Group 9 project-hub convention is a contributor-named task branch, no direct pushes to `main`, and a reviewed pull request. The protection rule should enforce that convention when the repository is published.
