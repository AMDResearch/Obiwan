# Versioning System Recommendation for Obiwan

**Date**: January 14, 2026  
**Status**: ✅ Implemented  
**Complexity**: 🟢 Lightweight

---

## Executive Summary

A lightweight, Git-based versioning system has been implemented for the Obiwan repository using **Semantic Versioning (SemVer)**, Git tags, and a simple CHANGELOG. This approach requires minimal overhead while providing robust version tracking and release management.

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    VERSION FILE (v0.1.0)                    │
│                  [Single Source of Truth]                   │
└──────────────┬────────────────────────────┬─────────────────┘
               │                            │
       ┌───────▼────────┐          ┌────────▼────────┐
       │ kenobi/        │          │ setup.py        │
       │ __init__.py    │          │ version=...     │
       │ __version__    │          │                 │
       └────────────────┘          └─────────────────┘
               │                            │
       ┌───────▼────────────────────────────▼─────────┐
       │         Python Package (kenobi)              │
       └──────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────┐
│                     CHANGELOG.md                            │
│              [Human-Readable History]                       │
│  ## [0.2.0] - 2026-01-20                                    │
│  ### Added                                                  │
│  - New feature X                                            │
│  ### Fixed                                                  │
│  - Bug in component Y                                       │
└─────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────┐
│                      GIT TAGS                               │
│            [Permanent Release Markers]                      │
│  v0.1.0 ────> v0.2.0 ────> v1.0.0                          │
│   │            │             │                              │
│   │            │             └─ Major release               │
│   │            └─ Feature release                           │
│   └─ Initial version                                        │
└─────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────┐
│                  AUTOMATION                                 │
│  scripts/release.sh  +  Makefile  +  Documentation         │
└─────────────────────────────────────────────────────────────┘
```

---

## Why This System?

### ✅ Lightweight
- **Minimal files**: VERSION, CHANGELOG, one script
- **No external tools**: Uses Git built-ins
- **No dependencies**: Pure Git + Bash + Python
- **Low maintenance**: Update on release only

### ✅ Industry Standard
- **Semantic Versioning**: Used by 90%+ of open-source projects
- **Git tags**: Native Git feature, well-understood
- **Keep a Changelog**: Established format since 2014
- **GitHub integration**: Works seamlessly with GitHub Releases

### ✅ Developer-Friendly
- **Automated script**: `./scripts/release.sh 0.2.0`
- **Dry-run mode**: Test before committing
- **Makefile shortcuts**: `make version`, `make tags`
- **Clear documentation**: 4 comprehensive guides

### ✅ Flexible
- **Pre-releases**: Support for dev/alpha/beta/rc versions
- **Two-branch workflow**: Aligns with your dev/main strategy
- **Manual override**: Can still do everything manually if needed
- **CI/CD ready**: Easy to integrate into automation later

---

## What Was Implemented

### Core Files Created

| File | Purpose | Size |
|------|---------|------|
| `VERSION` | Single source of truth | 6 bytes |
| `CHANGELOG.md` | Change history | ~2 KB |
| `VERSIONING_SUMMARY.md` | Overview & quick start | ~15 KB |
| `VERSIONING_GUIDE.md` | Detailed reference | ~12 KB |
| `RELEASE_WORKFLOW.md` | Step-by-step workflows | ~10 KB |
| `scripts/release.sh` | Automated release tool | ~8 KB |

### Integrations

1. **Python Package** (`kenobi/__init__.py`)
   - Reads `__version__` from VERSION file
   - Available as `kenobi.__version__`

2. **Setup.py** (`setup.py`)
   - Reads version from VERSION file
   - Single source of truth maintained

3. **Makefile** (`Makefile`)
   - `make version` - Show current version
   - `make tags` - List releases
   - `make release VERSION=x.y.z` - Create release

---

## Usage Examples

### Example 1: Creating a Bug Fix Release

```bash
# Scenario: Fix memory leak in VAE decoder
# Current version: 0.1.0 → Target: 0.1.1 (PATCH)

# 1. Fix the bug
git checkout dev
vim kenobi/models/wan21/vae/encoder_decoder.py
git commit -m "fix: correct memory leak in VAE decoder"

# 2. Update CHANGELOG.md
# Add entry under [0.1.1] - 2026-01-20

# 3. Run release script
./scripts/release.sh 0.1.1

# 4. Merge to main and push
git checkout main && git merge dev
git push origin main v0.1.1

# Done! Release v0.1.1 is now live
```

### Example 2: Creating a Feature Release

```bash
# Scenario: Add batch generation capability
# Current version: 0.1.1 → Target: 0.2.0 (MINOR)

# 1. Implement feature
git checkout dev
# ... implement batch generation ...
git commit -m "feat: add batch generation support"

# 2. Update CHANGELOG.md
# Add entry under [0.2.0] - 2026-01-25

# 3. Release (with dry-run first)
./scripts/release.sh 0.2.0 --dry-run  # Preview
./scripts/release.sh 0.2.0             # Actual

# 4. Merge to main and push
git checkout main && git merge dev
git push origin main v0.2.0

# 5. Create GitHub release (optional)
gh release create v0.2.0 \
  --title "v0.2.0: Batch Generation" \
  --notes-file CHANGELOG.md

# Done! Feature released
```

### Example 3: Quick Version Check

```bash
# Check current version
$ cat VERSION
0.1.0

$ make version
Obiwan/Kenobi version: 0.1.0

$ python -c "import kenobi; print(kenobi.__version__)"
0.1.0

# List all releases
$ make tags
Git tags:
v0.1.0  2026-01-14  Initial release
```

---

## Versioning Rules (SemVer)

### Version Format: `MAJOR.MINOR.PATCH`

| Type | Increment When | Examples |
|------|----------------|----------|
| **MAJOR** | Breaking changes, API incompatibility | • Remove public methods<br>• Change model architecture<br>• Incompatible config format |
| **MINOR** | New features (backward compatible) | • Add attention plugins<br>• New generation parameters<br>• Additional model support |
| **PATCH** | Bug fixes (backward compatible) | • Fix memory leaks<br>• Correct tensor shapes<br>• Update documentation |

### Pre-release Suffixes

- `0.2.0-dev.1` - Development snapshot
- `0.2.0-alpha.1` - Alpha testing
- `0.2.0-beta.1` - Beta release
- `0.2.0-rc.1` - Release candidate

---

## Comparison with Alternatives

| Approach | Complexity | Maintenance | Flexibility | Our Choice |
|----------|------------|-------------|-------------|------------|
| **Git Tags + SemVer** | 🟢 Low | 🟢 Low | 🟢 High | ✅ **Selected** |
| CalVer (Date-based) | 🟢 Low | 🟢 Low | 🟡 Medium | ❌ Less semantic |
| Manual VERSION only | 🟢 Low | 🟢 Low | 🔴 Low | ❌ No Git integration |
| Automated (bump2version) | 🟡 Medium | 🟡 Medium | 🟢 High | ❌ Additional dependency |
| GitFlow + automation | 🔴 High | 🔴 High | 🟢 High | ❌ Too complex |

**Why Git Tags + SemVer?**
- Lightweight yet powerful
- Industry standard
- No additional tools required
- Easy to understand and follow
- Aligns with existing Git workflow

---

## Migration Path (Already Complete)

### ✅ Phase 1: Foundation (DONE)
- [x] Create VERSION file
- [x] Create CHANGELOG.md with initial entries
- [x] Document versioning scheme

### ✅ Phase 2: Automation (DONE)
- [x] Create `scripts/release.sh` helper
- [x] Add Makefile commands
- [x] Test dry-run functionality

### ✅ Phase 3: Integration (DONE)
- [x] Update `kenobi/__init__.py` to read VERSION
- [x] Update `setup.py` to read VERSION
- [x] Verify single source of truth

### ✅ Phase 4: Documentation (DONE)
- [x] Create VERSIONING_GUIDE.md
- [x] Create RELEASE_WORKFLOW.md
- [x] Create VERSIONING_SUMMARY.md
- [x] Create this recommendation document

### 🔮 Phase 5: Future Enhancements (OPTIONAL)
- [ ] GitHub Actions for automated releases
- [ ] Pre-commit hooks for version validation
- [ ] Automatic CHANGELOG generation
- [ ] Release announcement automation

---

## Maintenance Effort

### Per Release (5-10 minutes)
1. Update CHANGELOG.md - 2 min
2. Run release script - 1 min
3. Review and push - 2 min
4. Create GitHub release (optional) - 2 min

### Continuous (ongoing)
- Update CHANGELOG as you work - seconds per commit
- Check version before major changes - instant

**Total overhead**: ~10 minutes per release + minimal ongoing effort

---

## Success Metrics

### ✅ Easy to Use
- Single command: `./scripts/release.sh 0.2.0`
- Dry-run mode prevents mistakes
- Clear error messages

### ✅ Well Documented
- 4 comprehensive guides
- Examples for every scenario
- Troubleshooting section

### ✅ Low Maintenance
- No external dependencies
- Self-contained scripts
- Minimal configuration

### ✅ Developer-Friendly
- Makefile shortcuts
- Python integration
- Git-native approach

---

## Recommendations

### Immediate Actions

1. **Read the guides** (15 minutes)
   - Start with `VERSIONING_GUIDE.md`
   - Reference `RELEASE_WORKFLOW.md` when needed

2. **Try dry-run mode** (2 minutes)
   ```bash
   ./scripts/release.sh 0.1.1 --dry-run
   ```

3. **Update CHANGELOG continuously**
   - Add entries to `[Unreleased]` as you work
   - Move to version section on release

### Best Practices

1. **Use conventional commits**
   - `feat:` for features (minor bump)
   - `fix:` for fixes (patch bump)
   - `feat!:` for breaking changes (major bump)

2. **Test before releasing**
   - Run tests
   - Verify builds
   - Check documentation

3. **Keep CHANGELOG updated**
   - Don't wait until release time
   - Document as you code

4. **Version stable releases on main**
   - Dev snapshots can use dev branch
   - Official releases from main

---

## Support & Resources

### Quick Help

```bash
# Show version
make version

# List releases
make tags

# Get help
make help
./scripts/release.sh --help
```

### Documentation

- **Quick Reference**: `VERSIONING_GUIDE.md`
- **Detailed Workflows**: `RELEASE_WORKFLOW.md`
- **Implementation Details**: `VERSIONING_SUMMARY.md`
- **Change History**: `CHANGELOG.md`

### External Resources

- Semantic Versioning: https://semver.org/
- Keep a Changelog: https://keepachangelog.com/
- Git Tagging: https://git-scm.com/book/en/v2/Git-Basics-Tagging

---

## Conclusion

✅ **System Status**: Fully implemented and ready to use

✅ **Complexity**: Lightweight - minimal overhead

✅ **Maintenance**: Low - ~10 minutes per release

✅ **Documentation**: Comprehensive - 4 detailed guides

✅ **Integration**: Complete - Python, Makefile, Git

**Recommendation**: This versioning system strikes the perfect balance between being lightweight and providing robust version tracking. It's easy to follow, well-documented, and requires minimal maintenance while following industry best practices.

---

**Get started today!** 🚀

```bash
# Try it out
./scripts/release.sh 0.1.1 --dry-run

# Read the guide
less VERSIONING_GUIDE.md

# Create your first release when ready
./scripts/release.sh 0.2.0
```
