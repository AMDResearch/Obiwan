# Release Workflow Guide

This document describes the lightweight versioning and release process for Obiwan.

## Quick Reference

```bash
# Check current version
cat VERSION

# List all releases
git tag -l

# View a specific release
git show v0.1.0

# Create a new release (see detailed steps below)
./scripts/release.sh 0.2.0
```

---

## Versioning System

**Semantic Versioning (SemVer)**: `MAJOR.MINOR.PATCH`

- **MAJOR** (1.0.0): Breaking changes, API incompatibility
  - Example: Removing or renaming public methods, changing model architecture incompatibly
- **MINOR** (0.1.0): New features, backward compatible
  - Example: Adding new attention plugins, new generation parameters
- **PATCH** (0.0.1): Bug fixes, backward compatible
  - Example: Fixing memory leaks, correcting tensor dimensions

---

## Release Process

### Step 1: Prepare the Release (on `dev` branch)

1. **Update VERSION file**
   ```bash
   echo "0.2.0" > VERSION
   ```

2. **Update CHANGELOG.md**
   - Move items from `[Unreleased]` to a new version section
   - Add release date
   - Update comparison links at the bottom
   
   Example:
   ```markdown
   ## [0.2.0] - 2026-01-20
   
   ### Added
   - Batch video generation support
   - New attention plugin for memory efficiency
   
   ### Fixed
   - VRAM memory leak in VAE decoder
   ```

3. **Commit the version bump**
   ```bash
   git add VERSION CHANGELOG.md
   git commit -m "chore: bump version to 0.2.0"
   ```

### Step 2: Merge to Main (if stable)

```bash
# Switch to main branch
git checkout main

# Merge from dev
git merge dev

# Push to remote
git push origin main
```

### Step 3: Create Git Tag

```bash
# Create annotated tag (recommended)
git tag -a v0.2.0 -m "Release v0.2.0: Batch generation support"

# Push tag to remote
git push origin v0.2.0

# Or push all tags
git push origin --tags
```

### Step 4: Create GitHub Release (Optional)

Using GitHub CLI:
```bash
gh release create v0.2.0 \
  --title "v0.2.0: Batch Generation Support" \
  --notes "See CHANGELOG.md for details" \
  --target main
```

Or manually:
1. Go to GitHub → Releases → "Draft a new release"
2. Choose tag: `v0.2.0`
3. Title: `v0.2.0: Batch Generation Support`
4. Description: Copy from CHANGELOG.md
5. Publish release

---

## Helper Script

For convenience, use the provided release script:

```bash
# Usage: ./scripts/release.sh <version> [--dry-run]

# Dry run (preview changes)
./scripts/release.sh 0.2.0 --dry-run

# Actual release
./scripts/release.sh 0.2.0
```

The script will:
1. Validate version format
2. Update VERSION file
3. Create git commit
4. Create git tag
5. Show next steps for pushing

---

## Release Checklist

Before creating a release, verify:

- [ ] All tests pass
- [ ] Documentation is up to date
- [ ] CHANGELOG.md has all changes listed
- [ ] VERSION file is updated
- [ ] Changes are merged to `main` (for stable releases)
- [ ] Git tag is created
- [ ] Tag is pushed to remote
- [ ] GitHub release is created (optional)

---

## Version Query

### In Python Code

```python
# Read version from file
def get_version():
    with open("VERSION") as f:
        return f.read().strip()

version = get_version()
print(f"Obiwan version: {version}")
```

### In Shell Scripts

```bash
# Read version
VERSION=$(cat VERSION)
echo "Current version: $VERSION"
```

### From Git Tags

```bash
# Latest tag
git describe --tags --abbrev=0

# All tags
git tag -l

# Tags with dates
git tag -l --format='%(refname:short) %(creatordate:short)'
```

---

## Workflow Examples

### Example 1: Bug Fix Release (Patch)

```bash
# Current version: 0.1.0
# Fix a bug in VAE decoder

# 1. Make the fix on dev
git checkout dev
# ... make changes ...
git commit -m "fix: correct VAE decoder memory leak"

# 2. Update version
echo "0.1.1" > VERSION

# 3. Update CHANGELOG.md
# Add entry under [0.1.1] - 2026-01-15

# 4. Commit version bump
git add VERSION CHANGELOG.md
git commit -m "chore: bump version to 0.1.1"

# 5. Merge to main
git checkout main
git merge dev
git push origin main

# 6. Tag and push
git tag -a v0.1.1 -m "Release v0.1.1: Fix VAE memory leak"
git push origin v0.1.1
```

### Example 2: Feature Release (Minor)

```bash
# Current version: 0.1.1
# Add batch generation feature

# 1. Develop on dev
git checkout dev
# ... implement feature ...
git commit -m "feat: add batch generation support"

# 2. Update version (minor bump)
echo "0.2.0" > VERSION

# 3. Update CHANGELOG.md
# Add entry under [0.2.0] - 2026-01-20

# 4. Commit version bump
git add VERSION CHANGELOG.md
git commit -m "chore: bump version to 0.2.0"

# 5. Merge to main
git checkout main
git merge dev
git push origin main

# 6. Tag and push
git tag -a v0.2.0 -m "Release v0.2.0: Batch generation"
git push origin v0.2.0
```

### Example 3: Development Snapshot (No Main Merge)

```bash
# For development milestones that aren't stable yet

# 1. On dev branch
git checkout dev

# 2. Update VERSION with dev suffix
echo "0.2.0-dev.1" > VERSION

# 3. Tag on dev branch only
git tag -a v0.2.0-dev.1 -m "Development snapshot"
git push origin v0.2.0-dev.1

# Note: Don't merge to main yet
```

---

## Best Practices

1. **Always use annotated tags** (`git tag -a`) for releases
   - Include meaningful commit messages
   - Can be verified with GPG signatures if needed

2. **Keep CHANGELOG.md up to date**
   - Update it as you make changes, not at release time
   - Use the `[Unreleased]` section for work in progress

3. **Use conventional commit messages**
   - `feat:` for features (minor version)
   - `fix:` for bug fixes (patch version)
   - `chore:` for maintenance
   - `docs:` for documentation
   - `BREAKING CHANGE:` for breaking changes (major version)

4. **Version on main, develop on dev**
   - Only create official releases from `main` branch
   - Use dev tags (e.g., `v0.2.0-dev.1`) for development snapshots

5. **Never delete tags**
   - Tags are permanent markers in history
   - If you need to fix a release, create a new patch version

---

## Automation (Optional)

For future automation, consider:

1. **GitHub Actions** for automatic releases
2. **Pre-commit hooks** to validate VERSION and CHANGELOG
3. **Python `__version__` in `kenobi/__init__.py`** reading from VERSION
4. **CI/CD** to build and test before releases

---

## Troubleshooting

### Forgot to update CHANGELOG

```bash
# Fix it and amend the commit
vim CHANGELOG.md
git add CHANGELOG.md
git commit --amend

# If already pushed, make a new commit
git add CHANGELOG.md
git commit -m "docs: update CHANGELOG for v0.2.0"
```

### Wrong version number in tag

```bash
# Delete local tag
git tag -d v0.2.0

# Delete remote tag
git push origin :refs/tags/v0.2.0

# Create correct tag
git tag -a v0.2.1 -m "Release v0.2.1"
git push origin v0.2.1
```

### Need to rollback a release

```bash
# Don't delete the tag, create a new release
echo "0.2.1" > VERSION
# Update CHANGELOG with fix
git commit -am "chore: rollback issue, bump to 0.2.1"
git tag -a v0.2.1 -m "Release v0.2.1: Fix v0.2.0 issues"
git push origin v0.2.1
```
