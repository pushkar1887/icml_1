#!/usr/bin/env bash
# Shallow-clone every repo listed in third_party/repos.txt into third_party/<name> (git-ignored).
set -euo pipefail
cd "$(dirname "$0")/.."
grep -v '^#' third_party/repos.txt | awk 'NF>=2{print $1, $2}' | while read -r name url; do
  [ -d "third_party/$name/.git" ] && { echo "skip $name"; continue; }
  git clone -q --depth 1 --filter=blob:limit=2m "$url" "third_party/$name" && echo "ok   $name" || echo "FAIL $name"
done
