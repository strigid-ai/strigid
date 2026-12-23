#!/usr/bin/env bash
# Install Strigid local git hooks (.git/hooks/pre-push):
#   1. Rejects direct pushes to main / master.
#   2. Enforces `python3 tools/check-infographic-sync.py --require-pr-update --base origin/main`
#      so no feature branch can be pushed without updating `docs/assets/images/strigid-infographic.png`
#      from `docs/assets/images/src/strigid-infographic.html`.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
HOOK_PATH="${REPO_ROOT}/.git/hooks/pre-push"

cat > "${HOOK_PATH}" << 'HOOK'
#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"

while read -r local_ref local_sha remote_ref remote_sha; do
  case "${remote_ref}" in
    refs/heads/main|refs/heads/master)
      echo "pre-push: direct pushes to ${remote_ref} are forbidden; open a PR from a feature branch." >&2
      exit 1
      ;;
  esac

  # Skip branch deletions (all-zero local_sha) or tag pushes.
  if [[ "${local_sha}" =~ ^0+$ ]] || [[ "${remote_ref}" != refs/heads/* ]]; then
    continue
  fi

  python3 "${REPO_ROOT}/tools/check-infographic-sync.py" \
    --require-pr-update \
    --base origin/main
done
HOOK

chmod +x "${HOOK_PATH}"
echo "Installed ${HOOK_PATH}"
