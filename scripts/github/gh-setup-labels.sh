#!/bin/bash
# Setup recommended GitHub labels for Obiwan repository
# Run this once to create a consistent labeling system

set -e

echo "==================================================================="
echo "      Setting up GitHub labels for Obiwan repository"
echo "==================================================================="
echo ""

# Type labels
echo "Creating type labels..."
gh label create "bug" --color "D73A4A" --description "Something isn't working" --force 2>/dev/null || echo "  ↳ bug already exists"
gh label create "enhancement" --color "A2EEEF" --description "New feature or request" --force 2>/dev/null || echo "  ↳ enhancement already exists"
gh label create "documentation" --color "0075CA" --description "Documentation improvements" --force 2>/dev/null || echo "  ↳ documentation already exists"

# Priority labels
echo ""
echo "Creating priority labels..."
gh label create "priority-high" --color "D73A4A" --description "High priority" --force 2>/dev/null || echo "  ↳ priority-high already exists"
gh label create "priority-medium" --color "FFA500" --description "Medium priority" --force 2>/dev/null || echo "  ↳ priority-medium already exists"
gh label create "priority-low" --color "0E8A16" --description "Low priority" --force 2>/dev/null || echo "  ↳ priority-low already exists"

# Platform labels
echo ""
echo "Creating platform labels..."
gh label create "rocm" --color "FF6B6B" --description "ROCm/AMD GPU specific" --force 2>/dev/null || echo "  ↳ rocm already exists"
gh label create "cuda" --color "76B900" --description "NVIDIA/CUDA specific" --force 2>/dev/null || echo "  ↳ cuda already exists"

# Component labels
echo ""
echo "Creating component labels..."
gh label create "vae" --color "FBCA04" --description "VAE model related" --force 2>/dev/null || echo "  ↳ vae already exists"
gh label create "dit" --color "FBCA04" --description "DiT model related" --force 2>/dev/null || echo "  ↳ dit already exists"
gh label create "t5" --color "FBCA04" --description "T5 encoder related" --force 2>/dev/null || echo "  ↳ t5 already exists"

# Status labels
echo ""
echo "Creating status labels..."
gh label create "needs-triage" --color "EDEDED" --description "Needs triage" --force 2>/dev/null || echo "  ↳ needs-triage already exists"
gh label create "good-first-issue" --color "7057FF" --description "Good for newcomers" --force 2>/dev/null || echo "  ↳ good-first-issue already exists"
gh label create "help-wanted" --color "008672" --description "Extra attention needed" --force 2>/dev/null || echo "  ↳ help-wanted already exists"
gh label create "wontfix" --color "FFFFFF" --description "Won't be fixed" --force 2>/dev/null || echo "  ↳ wontfix already exists"
gh label create "duplicate" --color "CFD3D7" --description "Duplicate issue" --force 2>/dev/null || echo "  ↳ duplicate already exists"

# Work labels
echo ""
echo "Creating work labels..."
gh label create "performance" --color "FFA500" --description "Performance related" --force 2>/dev/null || echo "  ↳ performance already exists"
gh label create "testing" --color "1D76DB" --description "Testing related" --force 2>/dev/null || echo "  ↳ testing already exists"
gh label create "refactoring" --color "BFDADC" --description "Code refactoring" --force 2>/dev/null || echo "  ↳ refactoring already exists"

# Review labels
echo ""
echo "Creating review labels..."
gh label create "ready-for-review" --color "0E8A16" --description "Ready for review" --force 2>/dev/null || echo "  ↳ ready-for-review already exists"
gh label create "changes-requested" --color "D93F0B" --description "Changes requested" --force 2>/dev/null || echo "  ↳ changes-requested already exists"

# CI labels
echo ""
echo "Creating CI labels..."
gh label create "ci" --color "1D76DB" --description "CI/CD related" --force 2>/dev/null || echo "  ↳ ci already exists"

echo ""
echo "==================================================================="
echo "✅ Label setup complete!"
echo "==================================================================="
echo ""
echo "To view all labels, run: gh label list"
