# Obiwan Versioning Guide

## 📋 Overview

This document provides a quick reference for the versioning system used in the Obiwan repository. For detailed workflows, see `RELEASE_WORKFLOW.md`.

---

## 🎯 Quick Start

### Check Current Version

```bash
# From VERSION file
cat VERSION

# From Python package
python -c "import kenobi; print(kenobi.__version__)"

# From git tags
git describe --tags --abbrev=0
```

### Create a New Release

```bash
# Use the helper script
./scripts/release.sh 0.2.0

# Or manually
echo "0.2.0" > VERSION
git add VERSION CHANGELOG.md
git commit -m "chore: bump version to 0.2.0"
git tag -a v0.2.0 -m "Release v0.2.0"
git push origin v0.2.0
```

---

## 📐 Versioning Scheme

We use **Semantic Versioning (SemVer)**: `MAJOR.MINOR.PATCH`

### Version Number Guide

| Type | When to Increment | Examples |
|------|-------------------|----------|
| **MAJOR** (1.0.0) | Breaking changes, API incompatibility | • Removing public methods<br>• Changing model architecture<br>• Incompatible config changes |
| **MINOR** (0.1.0) | New features (backward compatible) | • Adding attention plugins<br>• New generation parameters<br>• Additional model support |
| **PATCH** (0.0.1) | Bug fixes (backward compatible) | • Memory leak fixes<br>• Tensor dimension corrections<br>• Documentation updates |

### Pre-release Versions

For development snapshots, use suffixes:
- `0.2.0-dev.1` - Development snapshot
- `0.2.0-alpha.1` - Alpha release
- `0.2.0-beta.1` - Beta release
- `0.2.0-rc.1` - Release candidate

---

## 📁 File Structure

```
obiwan/
├── VERSION                    # Single source of truth (0.1.0)
├── CHANGELOG.md              # Human-readable change history
├── RELEASE_WORKFLOW.md       # Detailed release process
├── VERSIONING_GUIDE.md       # This file (quick reference)
├── kenobi/__init__.py        # Reads from VERSION file
├── setup.py                  # Reads from VERSION file
└── scripts/
    └── release.sh            # Helper script for releases
```

### Single Source of Truth

All version information comes from the `VERSION` file:
- `kenobi/__init__.py` reads it to set `__version__`
- `setup.py` reads it for package version
- Release scripts update it
- Git tags reference it (prefixed with 'v')

---

## 🔖 Git Tags

### Tagging Conventions

- **Format**: `v{MAJOR}.{MINOR}.{PATCH}` (e.g., `v0.1.0`)
- **Type**: Annotated tags (not lightweight)
- **Message**: Brief release description

### Common Commands

```bash
# List all tags
git tag -l

# List tags with dates
git tag -l --format='%(refname:short) %(creatordate:short)'

# Show tag details
git show v0.1.0

# Create annotated tag
git tag -a v0.2.0 -m "Release v0.2.0: Feature description"

# Push tag to remote
git push origin v0.2.0

# Push all tags
git push origin --tags

# Delete local tag (if mistake)
git tag -d v0.2.0

# Delete remote tag
git push origin :refs/tags/v0.2.0
```

---

## 📝 CHANGELOG Format

We follow [Keep a Changelog](https://keepachangelog.com/) format:

```markdown
## [Unreleased]

### Added
- New features go here

### Changed
- Changes to existing functionality

### Fixed
- Bug fixes

---

## [0.2.0] - 2026-01-20

### Added
- Batch video generation support
- New SDPA attention plugin

### Fixed
- Memory leak in VAE decoder
```

### Categories

- **Added**: New features
- **Changed**: Changes to existing functionality
- **Deprecated**: Soon-to-be removed features
- **Removed**: Removed features
- **Fixed**: Bug fixes
- **Security**: Security vulnerability fixes

---

## 🔄 Release Workflow (Quick)

### For Bug Fixes (Patch)

```bash
# 1. Fix bug on dev
git checkout dev
# ... make fix ...
git commit -m "fix: description"

# 2. Create release
./scripts/release.sh 0.1.1

# 3. Merge to main (if stable)
git checkout main && git merge dev && git push

# 4. Push tag
git push origin v0.1.1
```

### For New Features (Minor)

```bash
# 1. Develop on dev
git checkout dev
# ... implement feature ...
git commit -m "feat: description"

# 2. Create release
./scripts/release.sh 0.2.0

# 3. Merge to main (if stable)
git checkout main && git merge dev && git push

# 4. Push tag
git push origin v0.2.0
```

### For Breaking Changes (Major)

```bash
# 1. Make breaking changes on dev
git checkout dev
# ... make changes ...
git commit -m "feat!: BREAKING CHANGE: description"

# 2. Create release
./scripts/release.sh 1.0.0

# 3. Merge to main (if stable)
git checkout main && git merge dev && git push

# 4. Push tag
git push origin v1.0.0
```

---

## 🛠️ Helper Script Usage

The `scripts/release.sh` script automates the release process:

```bash
# Dry run (preview changes)
./scripts/release.sh 0.2.0 --dry-run

# Actual release
./scripts/release.sh 0.2.0

# What it does:
# ✓ Validates version format
# ✓ Checks for existing tags
# ✓ Updates VERSION file
# ✓ Creates commit
# ✓ Creates annotated tag
# ✓ Shows next steps
```

---

## 🔍 Version Queries

### In Python

```python
import kenobi

# Get version
print(kenobi.__version__)  # "0.1.0"

# Check version
from packaging import version
if version.parse(kenobi.__version__) >= version.parse("0.2.0"):
    # Use new features
    pass
```

### In Shell Scripts

```bash
# Read from VERSION file
VERSION=$(cat VERSION)
echo "Current version: $VERSION"

# Get from git tags
LATEST_TAG=$(git describe --tags --abbrev=0)
echo "Latest release: $LATEST_TAG"
```

### In Makefile

```makefile
VERSION := $(shell cat VERSION)

.PHONY: version
version:
	@echo "Obiwan version: $(VERSION)"
```

---

## 📊 Version History

View version history with:

```bash
# All releases with dates
git tag -l --format='%(refname:short) %(creatordate:short) %(subject)'

# Changes between versions
git log v0.1.0..v0.2.0 --oneline

# Detailed changes
git diff v0.1.0..v0.2.0
```

---

## ✅ Best Practices

1. **Always use annotated tags** (`-a` flag)
   - Includes author, date, and message
   - Can be GPG signed for security

2. **Update CHANGELOG with every release**
   - Keep `[Unreleased]` section updated
   - Move items to versioned section on release

3. **Use conventional commits**
   - `feat:` → Minor version bump
   - `fix:` → Patch version bump
   - `feat!:` or `BREAKING CHANGE:` → Major version bump

4. **Version on main, develop on dev**
   - Official releases from `main`
   - Development snapshots from `dev`

5. **Never delete tags**
   - Tags are permanent historical markers
   - Create new patch version if fix needed

6. **Keep VERSION file clean**
   - Single line with version number
   - No comments or extra whitespace
   - Use suffixes for pre-releases

---

## 🐛 Troubleshooting

### Version Mismatch

If `kenobi.__version__` doesn't match `VERSION` file:

```bash
# Reinstall the package
pip install -e .

# Or force reinstall
pip install --force-reinstall -e .
```

### Tag Already Exists

If you need to correct a tag:

```bash
# Delete local tag
git tag -d v0.2.0

# Delete remote tag
git push origin :refs/tags/v0.2.0

# Create correct tag
git tag -a v0.2.1 -m "Release v0.2.1"
git push origin v0.2.1
```

### Uncommitted Changes

Release script requires clean working directory:

```bash
# Commit changes
git add . && git commit -m "Your message"

# Or stash temporarily
git stash
./scripts/release.sh 0.2.0
git stash pop
```

---

## 📚 Additional Resources

- **Detailed Workflow**: See `RELEASE_WORKFLOW.md`
- **Change History**: See `CHANGELOG.md`
- **Semantic Versioning**: https://semver.org/
- **Keep a Changelog**: https://keepachangelog.com/
- **Conventional Commits**: https://www.conventionalcommits.org/

---

## 🎓 Examples

### Example 1: Quick Patch Release

```bash
# Fix a bug
git checkout dev
vim kenobi/models/wan21/vae.py
git commit -m "fix: correct memory leak in VAE decoder"

# Release
./scripts/release.sh 0.1.1
git checkout main && git merge dev
git push origin main v0.1.1
```

### Example 2: Feature Release with Changelog

```bash
# Implement feature
git checkout dev
# ... implement ...
git commit -m "feat: add batch generation support"

# Update CHANGELOG
vim CHANGELOG.md  # Add entry for 0.2.0

# Release
./scripts/release.sh 0.2.0
git checkout main && git merge dev
git push origin main v0.2.0

# Create GitHub release
gh release create v0.2.0 \
  --title "v0.2.0: Batch Generation" \
  --notes-file CHANGELOG.md
```

### Example 3: Development Snapshot

```bash
# Create dev snapshot (no main merge)
git checkout dev
./scripts/release.sh 0.2.0-dev.1
git push origin v0.2.0-dev.1
```

---

## 📞 Support

If you encounter issues with the versioning system:
1. Check this guide and `RELEASE_WORKFLOW.md`
2. Verify `VERSION` file format
3. Ensure git tags are pushed
4. Check CHANGELOG.md is up to date

**Remember**: Versioning is lightweight and semi-automated. The tools are here to help, but you're in control of when and how to release!
