# GitHub CLI Helper Scripts

Scripts for managing GitHub issues, pull requests, and repository workflows using the GitHub CLI (`gh`).

## Prerequisites

- GitHub CLI installed and authenticated
- Run `gh auth status` to verify authentication

## Scripts

### `gh-standup.sh` - Daily Standup Report

Shows your current GitHub activity for the Obiwan repository.

**Usage:**
```bash
bash scripts/github/gh-standup.sh
```

**Output:**
- Issues assigned to you
- Your open pull requests
- Pull requests awaiting your review
- Recent activity (last 7 days)

**Alias (optional):**
```bash
alias obi-standup='bash scripts/github/gh-standup.sh'
```

---

### `gh-create-pr.sh` - Quick PR Creation

Creates a pull request with automatic template and diff stats.

**Usage:**
```bash
# Create PR to dev (default)
bash scripts/github/gh-create-pr.sh

# Create PR to main
bash scripts/github/gh-create-pr.sh main

# Create draft PR to dev
bash scripts/github/gh-create-pr.sh dev true
```

**Features:**
- Automatic diff stats calculation
- Pre-filled PR template with checklist
- Defaults to `dev` branch (Obiwan workflow)
- Supports draft PRs

**Requirements:**
- Must be on a feature/fix branch (not dev or main)
- Branch must have commits

**Alias (optional):**
```bash
alias obi-pr-helper='bash scripts/github/gh-create-pr.sh'
# Or use `gh pr create --base dev` directly; some setups use `alias obi-pr='gh pr create --base dev'`
```

---

### `gh-triage.sh` - Issue Triage Helper

Lists issues that need attention and triage.

**Usage:**
```bash
bash scripts/github/gh-triage.sh
```

**Output:**
- Issues needing triage
- High priority bugs
- Recent issues (last 7 days)
- Stale issues (30+ days without activity)

**Alias (optional):**
```bash
alias obi-triage='bash scripts/github/gh-triage.sh'
```

---

### `gh-setup-labels.sh` - Repository Label Setup

One-time script to create recommended GitHub labels for the repository.

**Usage:**
```bash
bash scripts/github/gh-setup-labels.sh
```

**Labels Created:**
- **Type:** bug, enhancement, documentation
- **Priority:** priority-high, priority-medium, priority-low
- **Platform:** rocm, cuda
- **Component:** vae, dit, t5
- **Status:** needs-triage, good-first-issue, help-wanted, wontfix, duplicate
- **Work:** performance, testing, refactoring
- **Review:** ready-for-review, changes-requested
- **CI:** ci

**Note:** Only needs to be run once per repository.

---

## Common Workflows

### Morning Routine
```bash
# Check your GitHub activity
bash scripts/github/gh-standup.sh

# Check items needing triage
bash scripts/github/gh-triage.sh
```

### Creating a Bug Report
```bash
gh issue create \
  --title "[BUG] Description here" \
  --body "Detailed description..." \
  --label bug,priority-high
```

### Creating a Feature Request
```bash
gh issue create \
  --title "[FEATURE] Description here" \
  --body "Feature details..." \
  --label enhancement
```

### Feature Development Workflow
```bash
# 1. Create feature branch
git checkout dev
git pull origin dev
git checkout -b feature/my-feature

# 2. Make changes and commit
git add .
git commit -m "feat: add new feature"
git push -u origin feature/my-feature

# 3. Create PR
bash scripts/github/gh-create-pr.sh

# 4. After review, merge
gh pr merge --squash --delete-branch
```

## Quick Reference

### Issue Management
```bash
# List issues
gh issue list
gh issue list --label bug
gh issue list --assignee @me

# View issue
gh issue view 123

# Close issue
gh issue close 123
```

### Pull Request Management
```bash
# List PRs
gh pr list
gh pr list --author @me

# View PR
gh pr view 45

# Checkout PR locally
gh pr checkout 45

# Review PR
gh pr review 45 --approve
gh pr review 45 --comment --body "Looks good!"

# Merge PR
gh pr merge 45 --squash
```

### Recommended Issue Prefixes
- `[BUG]` - Bug reports
- `[FEATURE]` - New feature requests
- `[ENHANCEMENT]` - Improvements to existing features
- `[DOCS]` - Documentation updates
- `[TEST]` - Testing related
- `[REFACTOR]` - Code refactoring
- `[PERF]` - Performance improvements
- `[ROCM]` - ROCm/AMD GPU specific
- `[SETUP]` - Installation/setup issues

## Documentation

For comprehensive GitHub CLI documentation, see:
- **Complete Workflow Guide**: `.cursor/rules/github-cli-workflow.mdc` (955 lines)
- **Quick Start Guide**: `GITHUB_CLI_GUIDE.md`
- **GitHub CLI Manual**: https://cli.github.com/manual/

## Optional Shell Aliases

Add to your `~/.bashrc` or `~/.zshrc`:

```bash
# Quick GitHub operations
alias ghi='gh issue create'
alias ghil='gh issue list'
alias ghiv='gh issue view'
alias ghpr='gh pr create --base dev'
alias ghprl='gh pr list'

# Obiwan-specific
alias obi-bug='gh issue create --title "[BUG] " --label bug'
alias obi-feature='gh issue create --title "[FEATURE] " --label enhancement'
alias obi-standup='bash scripts/github/gh-standup.sh'
alias obi-triage='bash scripts/github/gh-triage.sh'
alias obi-pr='gh pr create --base dev'
alias obi-pr-helper='bash scripts/github/gh-create-pr.sh'
```

## Troubleshooting

### "Not authenticated"
```bash
gh auth login
gh auth refresh
```

### "No default remote repository"
```bash
cd /path/to/obiwan
gh repo set-default ORG/obiwan
```

### "Label not found"
```bash
# Run the label setup script
bash scripts/github/gh-setup-labels.sh
```

## Support

For issues with these scripts:
1. Check `.cursor/rules/github-cli-workflow.mdc` for detailed documentation
2. Run `gh help` for CLI command help
3. Visit https://cli.github.com/manual/
