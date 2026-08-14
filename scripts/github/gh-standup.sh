#!/bin/bash
# GitHub CLI Daily Standup Helper
# Shows your current GitHub activity for the Obiwan repository

set -e

echo "==================================================================="
echo "         Obiwan Repository - Your GitHub Activity"
echo "==================================================================="
echo ""

echo "📋 ISSUES ASSIGNED TO YOU:"
echo "-------------------------------------------------------------------"
gh issue list --assignee @me --limit 10
echo ""

echo "🔄 YOUR OPEN PULL REQUESTS:"
echo "-------------------------------------------------------------------"
gh pr list --author @me --state open --limit 10
echo ""

echo "👀 PULL REQUESTS AWAITING YOUR REVIEW:"
echo "-------------------------------------------------------------------"
gh pr list --search "user-review-requested:@me state:open" --limit 10
echo ""

echo "📊 RECENT ACTIVITY (Last 7 days):"
echo "-------------------------------------------------------------------"
echo "Issues created by you:"
gh issue list --author @me --search "created:>$(date -d '7 days ago' +%Y-%m-%d)" --limit 5
echo ""

echo "==================================================================="
echo "                     End of Standup Report"
echo "==================================================================="
