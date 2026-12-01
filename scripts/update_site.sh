#!/usr/bin/env bash
# Update the public site in one go:
#   1. vmap rebuild   (manual changes → … → rank → explorer → static map, fresh view counts, no new searches)
#   2. vmap publish   (copies explorer + map into site/, refuses view counts older than 29 days)
#   3. commit + push the site/ repository (vmap publish --push), after showing what changed and asking
#      (the same as «Publicar» in `vmap edit`)
#
# Usage:  scripts/update_site.sh [--no-rebuild] [-y]
#   --no-rebuild   publish the outputs as they are (e.g. right after «Reconstruir» in `vmap edit`
#                  with the map box ticked)
#   -y             do not ask before committing and pushing
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SITE="$ROOT/site"
ENV="${VMAP_ENV:-my_analysis}"
SITE_USER="gwenywere"
rebuild=1
yes=0
for arg in "$@"; do
  case "$arg" in
    --no-rebuild) rebuild=0 ;;
    -y|--yes) yes=1 ;;
    -h|--help) sed -n '2,11p' "$0"; exit 0 ;;
    *) echo "unknown option: $arg" >&2; exit 2 ;;
  esac
done

cd "$ROOT"
[ -d "$SITE/.git" ] || { echo "site/ is not a git repository" >&2; exit 1; }
who="$(git -C "$SITE" config user.name || true)"
[ "$who" = "$SITE_USER" ] || { echo "site/ commits as '$who', expected '$SITE_USER' (git -C site config user.name)" >&2; exit 1; }

if [ "$rebuild" = 1 ]; then
  echo "== vmap rebuild"
  conda run --no-capture-output -n "$ENV" vmap rebuild
fi

echo "== vmap publish"
out="$(conda run -n "$ENV" vmap publish)" || { echo "$out"; exit 1; }
echo "$out"

if [ -z "$(git -C "$SITE" status --porcelain)" ]; then
  echo "== site unchanged, nothing to push"
  exit 0
fi

echo "== changes in site/"
git -C "$SITE" status --short
if [ "$yes" != 1 ]; then
  read -r -p "Commit and push as $SITE_USER? [y/N] " ok
  [[ "$ok" =~ ^[yYsS]$ ]] || { echo "not pushed (files are copied into site/)"; exit 0; }
fi

echo "== commit + push"
conda run -n "$ENV" vmap publish --push
echo "== GitHub Pages updates in a minute or two (reload with Ctrl+F5)"
