#!/usr/bin/env bash
# Release helper script for Obiwan repository
# Usage: ./scripts/release.sh <version> [--dry-run]

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Script directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

# Change to repo root
cd "$REPO_ROOT"

# Function to print colored messages
print_info() {
    echo -e "${BLUE}ℹ${NC} $1"
}

print_success() {
    echo -e "${GREEN}✓${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}⚠${NC} $1"
}

print_error() {
    echo -e "${RED}✗${NC} $1"
}

# Function to validate version format
validate_version() {
    local version=$1
    if [[ ! $version =~ ^[0-9]+\.[0-9]+\.[0-9]+(-[a-zA-Z0-9.]+)?$ ]]; then
        print_error "Invalid version format: $version"
        print_info "Expected format: MAJOR.MINOR.PATCH or MAJOR.MINOR.PATCH-suffix"
        print_info "Examples: 0.1.0, 1.2.3, 0.2.0-dev.1"
        exit 1
    fi
}

# Function to check if version tag already exists
check_existing_tag() {
    local version=$1
    if git rev-parse "v$version" >/dev/null 2>&1; then
        print_error "Tag v$version already exists!"
        print_info "Existing tags:"
        git tag -l "v*" | tail -5
        exit 1
    fi
}

# Function to get current branch
get_current_branch() {
    git rev-parse --abbrev-ref HEAD
}

# Main script
main() {
    # Check arguments
    if [ $# -lt 1 ]; then
        print_error "Usage: $0 <version> [--dry-run]"
        print_info "Example: $0 0.2.0"
        print_info "Example: $0 0.2.0 --dry-run"
        exit 1
    fi

    local version=$1
    local dry_run=false

    if [ "${2:-}" = "--dry-run" ]; then
        dry_run=true
        print_warning "DRY RUN MODE - No changes will be made"
    fi

    # Validate version format
    validate_version "$version"
    print_success "Version format is valid: $version"

    # Check if tag already exists
    check_existing_tag "$version"
    print_success "Tag v$version does not exist yet"

    # Check current branch
    local current_branch=$(get_current_branch)
    print_info "Current branch: $current_branch"
    
    if [[ "$current_branch" != "dev" && "$current_branch" != "main" ]]; then
        print_warning "You are not on 'dev' or 'main' branch"
        read -p "Continue anyway? (y/N) " -n 1 -r
        echo
        if [[ ! $REPLY =~ ^[Yy]$ ]]; then
            print_info "Release cancelled"
            exit 0
        fi
    fi

    # Check for uncommitted changes
    if ! git diff-index --quiet HEAD --; then
        print_error "You have uncommitted changes. Please commit or stash them first."
        git status --short
        exit 1
    fi
    print_success "Working directory is clean"

    # Show what will be done
    echo ""
    print_info "═══════════════════════════════════════════════════════════"
    print_info "                    RELEASE SUMMARY"
    print_info "═══════════════════════════════════════════════════════════"
    echo ""
    print_info "Version:       v$version"
    print_info "Branch:        $current_branch"
    print_info "Tag:           v$version"
    print_info "Dry run:       $dry_run"
    echo ""
    print_info "Actions to be performed:"
    echo "  1. Update VERSION file to: $version"
    echo "  2. Create commit: 'chore: bump version to $version'"
    echo "  3. Create annotated git tag: v$version"
    echo ""
    print_info "═══════════════════════════════════════════════════════════"
    echo ""

    # Confirm before proceeding
    if [ "$dry_run" = false ]; then
        print_warning "This will modify VERSION file, create a commit, and create a tag."
        read -p "Continue? (y/N) " -n 1 -r
        echo
        if [[ ! $REPLY =~ ^[Yy]$ ]]; then
            print_info "Release cancelled"
            exit 0
        fi
    fi

    # Update VERSION file
    print_info "Updating VERSION file..."
    if [ "$dry_run" = false ]; then
        echo "$version" > VERSION
        print_success "VERSION file updated"
    else
        print_info "[DRY RUN] Would write '$version' to VERSION file"
    fi

    # Check if CHANGELOG.md exists and show reminder
    if [ -f "CHANGELOG.md" ]; then
        print_warning "Remember to update CHANGELOG.md manually!"
        print_info "Add entry for version $version with:"
        echo "  - Release date: $(date +%Y-%m-%d)"
        echo "  - Changes in this release"
        echo ""
        read -p "Press Enter when CHANGELOG.md is updated (or Ctrl+C to cancel)..."
    fi

    # Stage VERSION file (and CHANGELOG if modified)
    print_info "Staging changes..."
    if [ "$dry_run" = false ]; then
        git add VERSION
        if ! git diff --cached --quiet CHANGELOG.md 2>/dev/null; then
            git add CHANGELOG.md
            print_success "Staged VERSION and CHANGELOG.md"
        else
            print_success "Staged VERSION"
        fi
    else
        print_info "[DRY RUN] Would stage VERSION file"
    fi

    # Create commit
    local commit_message="chore: bump version to $version"
    print_info "Creating commit: $commit_message"
    if [ "$dry_run" = false ]; then
        git commit -m "$commit_message"
        print_success "Commit created"
    else
        print_info "[DRY RUN] Would create commit: $commit_message"
    fi

    # Create annotated tag
    local tag_message="Release v$version"
    print_info "Creating annotated tag: v$version"
    if [ "$dry_run" = false ]; then
        git tag -a "v$version" -m "$tag_message"
        print_success "Tag v$version created"
    else
        print_info "[DRY RUN] Would create tag v$version with message: $tag_message"
    fi

    # Show success message and next steps
    echo ""
    print_success "═══════════════════════════════════════════════════════════"
    print_success "                  RELEASE PREPARED!"
    print_success "═══════════════════════════════════════════════════════════"
    echo ""
    
    if [ "$dry_run" = false ]; then
        print_info "Next steps:"
        echo ""
        echo "  1. Review the commit:"
        echo "     git show HEAD"
        echo ""
        echo "  2. Review the tag:"
        echo "     git show v$version"
        echo ""
        echo "  3. If releasing to main, merge dev to main:"
        echo "     git checkout main"
        echo "     git merge dev"
        echo "     git push origin main"
        echo ""
        echo "  4. Push the tag:"
        echo "     git push origin v$version"
        echo ""
        echo "  5. (Optional) Create GitHub release:"
        echo "     gh release create v$version --title \"v$version\" --notes-file CHANGELOG.md"
        echo ""
        print_warning "If you need to undo these changes (before pushing):"
        echo "  git tag -d v$version"
        echo "  git reset --soft HEAD~1"
        echo "  git restore --staged VERSION CHANGELOG.md"
        echo ""
    else
        print_info "This was a dry run. No changes were made."
        print_info "Run without --dry-run to actually create the release:"
        echo "  $0 $version"
        echo ""
    fi

    print_success "Done!"
}

# Run main function
main "$@"
