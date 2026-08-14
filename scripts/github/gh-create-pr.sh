#!/bin/bash
# Quick PR creation script for Obiwan repository
# Creates a PR with automatic template and diff stats

set -e

# Configuration
BASE="${1:-dev}"
DRAFT="${2:-false}"

# Get current branch
BRANCH=$(git branch --show-current)

if [ "$BRANCH" = "dev" ] || [ "$BRANCH" = "main" ]; then
    echo "❌ Error: Cannot create PR from dev or main branch"
    echo "Please create a feature/fix branch first"
    exit 1
fi

# Get last commit message as default title
TITLE=$(git log -1 --pretty=%B | head -n 1)

# Get diff stats
echo "Calculating diff stats..."
STATS=$(git diff $BASE...$BRANCH --stat | tail -n 1)

# Build PR body
PR_BODY="## Changes

\`\`\`
$(git diff $BASE...$BRANCH --stat)
\`\`\`

## Description

<!-- Describe your changes in detail -->

## Testing

- [ ] Manual testing completed
- [ ] Unit tests pass
- [ ] Integration tests pass
- [ ] Tested on ROCm/CUDA (specify which)

## Checklist

- [ ] Code follows the Obiwan style guidelines
- [ ] Documentation updated (if applicable)
- [ ] Environment variables documented (if added)
- [ ] No linter errors
- [ ] Tested with both FP16 and BF16 (if model changes)

## Related Issues

<!-- Link related issues: Fixes #123, Closes #456 -->
"

# Create PR
echo ""
echo "Creating PR from '$BRANCH' to '$BASE'..."
echo "Title: $TITLE"
echo "Stats: $STATS"
echo ""

if [ "$DRAFT" = "true" ]; then
    gh pr create \
        --base "$BASE" \
        --title "$TITLE" \
        --body "$PR_BODY" \
        --draft
    echo "✅ Draft PR created successfully!"
else
    gh pr create \
        --base "$BASE" \
        --title "$TITLE" \
        --body "$PR_BODY"
    echo "✅ PR created successfully!"
fi

echo ""
echo "To view the PR, run: gh pr view"
