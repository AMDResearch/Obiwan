#!/bin/bash
# GitHub Issue Triage Helper
# Lists issues that need attention

set -e

echo "==================================================================="
echo "              Obiwan Repository - Issue Triage"
echo "==================================================================="
echo ""

echo "🏷️  ISSUES NEEDING TRIAGE:"
echo "-------------------------------------------------------------------"
TRIAGE_COUNT=$(gh issue list --label needs-triage --json number --jq 'length')
if [ "$TRIAGE_COUNT" -gt 0 ]; then
    gh issue list --label needs-triage --limit 20
else
    echo "✅ No issues need triage"
fi
echo ""

echo "🐛 HIGH PRIORITY BUGS:"
echo "-------------------------------------------------------------------"
BUG_COUNT=$(gh issue list --label bug,priority-high --json number --jq 'length')
if [ "$BUG_COUNT" -gt 0 ]; then
    gh issue list --label bug,priority-high --limit 10
else
    echo "✅ No high priority bugs"
fi
echo ""

echo "📅 RECENT ISSUES (Last 7 days):"
echo "-------------------------------------------------------------------"
gh issue list --search "created:>$(date -d '7 days ago' +%Y-%m-%d)" --limit 15
echo ""

echo "🔧 STALE ISSUES (No activity in 30+ days):"
echo "-------------------------------------------------------------------"
STALE_COUNT=$(gh issue list --state open --json number,updatedAt --jq "[.[] | select(.updatedAt < \"$(date -d '30 days ago' +%Y-%m-%d)\")] | length")
if [ "$STALE_COUNT" -gt 0 ]; then
    gh issue list --state open --json number,title,updatedAt --jq '.[] | select(.updatedAt < "'"$(date -d '30 days ago' +%Y-%m-%d)"'") | "\(.number): \(.title) (Last update: \(.updatedAt))"' | head -n 10
    echo ""
    echo "💡 Consider closing or updating these issues"
else
    echo "✅ No stale issues"
fi
echo ""

echo "==================================================================="
echo "                      End of Triage Report"
echo "==================================================================="
