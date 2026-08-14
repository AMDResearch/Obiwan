# Developer Documentation

This directory contains documentation for developers working on the Obiwan/Kenobi project.

## 📚 Documentation Index

### Versioning & Release Management

| Document | Purpose | When to Read |
|----------|---------|--------------|
| **[VERSIONING_GUIDE.md](VERSIONING_GUIDE.md)** ⭐ | Quick reference guide | **Start here** - Common commands and workflows |
| **[RELEASE_WORKFLOW.md](RELEASE_WORKFLOW.md)** | Detailed release process | When creating a release |
| **[VERSIONING_SUMMARY.md](VERSIONING_SUMMARY.md)** | Implementation overview | Understanding the system |
| **[VERSIONING_RECOMMENDATION.md](VERSIONING_RECOMMENDATION.md)** | System rationale & design | Architecture decisions |

### Quick Links

- **Current Version**: See [VERSION](../../VERSION) file or run `make version`
- **Change History**: See [CHANGELOG.md](../../CHANGELOG.md)
- **Release Script**: [scripts/release.sh](../../scripts/release.sh)

## 🚀 Quick Start

### Check Version
```bash
# From root directory
make version
cat VERSION
```

### Create a Release
```bash
# Dry run first
./scripts/release.sh 0.2.0 --dry-run

# Actual release
./scripts/release.sh 0.2.0
```

### Common Workflows

#### Bug Fix (Patch Release)
```bash
git checkout dev
# Fix bug
git commit -m "fix: description"
./scripts/release.sh 0.1.1
git checkout main && git merge dev
git push origin main v0.1.1
```

#### New Feature (Minor Release)
```bash
git checkout dev
# Add feature
git commit -m "feat: description"
vim ../../CHANGELOG.md  # Update
./scripts/release.sh 0.2.0
git checkout main && git merge dev
git push origin main v0.2.0
```

## 📖 Documentation Structure

```
docs/
├── developer/                         # Developer guides (you are here)
│   ├── README.md                      # This file
│   ├── ARCHITECTURE.md                # Repo-wide architecture overview
│   ├── VERSIONING_GUIDE.md            # Quick reference ⭐
│   ├── RELEASE_WORKFLOW.md            # Detailed workflows
│   ├── VERSIONING_SUMMARY.md          # Implementation details
│   └── VERSIONING_RECOMMENDATION.md   # Design rationale
└── model architectures/               # Per-variant architecture walkthroughs
    ├── WAN_2.1-t2v_1.3b/              # T2V-1.3B VAE, UMT5, and architecture/ DiT notes
    ├── WAN_2.1-i2v_14b/               # I2V-14B-720P end-to-end pipeline breakdown
    └── WAN_2.2-ti2v_5b/               # WAN2.2 TI2V-5B unified T2V+I2V (mask-based I2V, per-token time modulation, 48-ch VAE)
```

> Package-local docs live under each package: `kenobi/docs/` (`configuration.md`, `api_reference.md`, `attention_plugins.md`, `installation.md`), `yoda/docs/`, `hyperdrive/docs/`, `holocron/README.md`.

## 🎯 Recommended Reading Order

1. **First Time**: Read [VERSIONING_GUIDE.md](VERSIONING_GUIDE.md) (15 min)
2. **Creating Release**: Follow [RELEASE_WORKFLOW.md](RELEASE_WORKFLOW.md)
3. **Understanding System**: Read [VERSIONING_SUMMARY.md](VERSIONING_SUMMARY.md)
4. **Design Decisions**: See [VERSIONING_RECOMMENDATION.md](VERSIONING_RECOMMENDATION.md)

## 🛠️ Tools & Commands

### Cursor Commands

Cursor IDE provides custom commands for project management:

#### `/audit-rules`
Audit cursor rules files for consistency with project structure.

**Usage:**
- In Cursor IDE, type `/audit-rules` in the chat
- The command will check `.cursor/rules/` files against the current project structure
- Identifies inconsistencies like deprecated module paths, incorrect class names, etc.
- Provides recommendations and applies fixes after confirmation

**What it checks:**
- Module and directory references
- Import statements
- Class and function names
- Documentation consistency

**Location**: `.cursor/commands/audit-rules.md`

### Makefile Commands
```bash
make version    # Show current version
make tags       # List all releases
make release VERSION=0.2.0  # Create release
make help       # Show all commands
```

### Release Script
```bash
./scripts/release.sh <version> [--dry-run]
```

### Git Commands
```bash
git tag -l                    # List tags
git show v0.1.0              # Show tag details
git describe --tags          # Latest tag
```

## 📐 Versioning Scheme

**Semantic Versioning (SemVer)**: `MAJOR.MINOR.PATCH`

- **MAJOR** (1.0.0): Breaking changes
- **MINOR** (0.1.0): New features (backward compatible)
- **PATCH** (0.0.1): Bug fixes (backward compatible)

### Pre-release Versions
- `0.2.0-dev.1` - Development snapshot
- `0.2.0-alpha.1` - Alpha release
- `0.2.0-beta.1` - Beta release
- `0.2.0-rc.1` - Release candidate

## ✅ Best Practices

- ✅ Use the release script for consistency
- ✅ Update CHANGELOG.md continuously
- ✅ Use conventional commits (feat:, fix:, docs:)
- ✅ Test before tagging
- ✅ Always use annotated tags
- ✅ Never delete tags

## 🔗 External Resources

- [Semantic Versioning](https://semver.org/)
- [Keep a Changelog](https://keepachangelog.com/)
- [Conventional Commits](https://www.conventionalcommits.org/)
- [Git Tagging](https://git-scm.com/book/en/v2/Git-Basics-Tagging)

## 📞 Support

For questions about versioning:
1. Check [VERSIONING_GUIDE.md](VERSIONING_GUIDE.md) for common scenarios
2. Review [RELEASE_WORKFLOW.md](RELEASE_WORKFLOW.md) for detailed steps
3. Open an issue on GitHub if you need help

---

**Happy developing!** 🚀
