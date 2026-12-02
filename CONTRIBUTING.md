# Contributing

How the team works in this repository. The branch flow itself is in [README.md](README.md).

## One-time setup

```bash
git clone https://github.com/EmilioYared/velib-forecaster.git
cd velib-forecaster
git config user.name  "Your Name"
git config user.email "<id>+<username>@users.noreply.github.com"
gh auth login
```

Use the GitHub noreply address so commits link to your account without exposing a private email.

## Working on a task

1. Start from an up-to-date `dev`:
   ```bash
   git switch dev && git pull
   git switch -c feature/<short-name>
   ```
2. Keep the branch to one task. Small PRs are reviewed faster and are easier to revert.
3. Push and open a pull request into `dev`:
   ```bash
   git push -u origin feature/<short-name>
   gh pr create --base dev
   ```
4. Ask a teammate to review. The author never approves their own PR.
5. Merge once the PR is approved and the checks are green. The branch is deleted automatically.

## Commit messages

- One logical change per commit.
- Subject line in the imperative, 72 characters at most: `Add data contract for dataset v1`.
- Explain the reason in the body when it is not obvious from the diff.

## Reviewing

- Read the diff and run the tests when behaviour changes.
- Check that secrets, datasets and model files are not part of the change.
- Approve only when you would be comfortable owning the change yourself.
- Leave comments as conversations. All conversations must be resolved before merge.

## Promotions

`dev` → `staging` → `main` happen only through pull requests. Nobody commits to these branches directly.

## Undoing a change

Use `git revert <sha>` in a new feature branch and open a PR. History on the protected branches is never rewritten.

## Secrets

Tokens, keys and connection strings live in GitHub Actions secrets or a local `.env` file that is never committed. If a secret is pushed by mistake, revoke it first, then remove it.
