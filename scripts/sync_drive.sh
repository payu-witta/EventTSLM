#!/usr/bin/env bash
# uploads the HEAD code snapshot, data, and hash lists to the Drive project folder the Colab notebook reads
set -eo pipefail
remote=${1:-gdrive:EventTSLM}
cd "$(dirname "$0")/.."
sha=$(git rev-parse HEAD)
tmp=$(mktemp -d)
git archive --format=tar.gz -o "$tmp/eventtslm-$sha.tar.gz" "$sha"
(cd "$tmp" && sha256sum "eventtslm-$sha.tar.gz" > "eventtslm-$sha.tar.gz.sha256")
echo "$sha" > "$tmp/CURRENT"
sha256sum data/prices/closes.parquet data/prices/raw.parquet data/prices/manifest.json data/events/events.parquet data/events/manifest.json > "$tmp/data.sha256"
rclone copy "$tmp" "$remote/repo" --exclude data.sha256
rclone copy "$tmp/data.sha256" "$remote/transfer"
rclone copy data/prices "$remote/data/prices"
rclone copy data/events "$remote/data/events" --exclude "raw/**"
rclone copy notebooks/pilot_colab.ipynb "$remote/notebooks"
rclone check data/prices "$remote/data/prices"
rclone check data/events "$remote/data/events" --exclude "raw/**"
rclone check "$tmp" "$remote/repo" --exclude data.sha256 --one-way
rm -rf "$tmp"
echo "uploaded $sha to $remote"
