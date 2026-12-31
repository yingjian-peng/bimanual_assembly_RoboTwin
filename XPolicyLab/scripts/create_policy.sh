#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ $# != 1 || ! $1 =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]]; then
    echo "Usage: bash scripts/create_policy.sh <policy_name>" >&2
    exit 1
fi
target="$root/policy/$1"
mkdir "$target"
cp "$root/templates/demo_policy/"*.{py,sh,yml,md} "$target/"
sed -i "s/^policy_name:.*/policy_name: $1/" "$target/deploy.yml"
sed -i "s/\[demo_policy\]/[$1]/g" "$target/train.sh" "$target/process_data.sh"
sed -i "s/ExamplePolicy/$1/g" "$target/README.md"
echo "Created $target"
