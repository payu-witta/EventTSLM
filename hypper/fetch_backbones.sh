#!/usr/bin/env bash
set -euo pipefail
dest="$1"

get() {
    local repo="$1" rev="$2" name="$3"
    shift 3
    mkdir -p "$dest/$name"
    for f in "$@"; do
        [ -s "$dest/$name/$f" ] && continue
        curl -fsSL --retry 5 -o "$dest/$name/$f.part" "https://huggingface.co/$repo/resolve/$rev/$f"
        mv "$dest/$name/$f.part" "$dest/$name/$f"
    done
}

get FacebookAI/roberta-base e2da8e2f811d1448a5b465c236feacd80ffbac7b roberta-base config.json model.safetensors vocab.json merges.txt tokenizer_config.json
get openai-community/gpt2 607a30d783dfa663caf39e06633721c8d4cfcd7e gpt2 config.json model.safetensors
get AutonLab/MOMENT-1-large 4e13083190ff6072880878f307b0bae62967aecc MOMENT-1-large config.json model.safetensors

cd "$dest"
sha256sum -c <<'EOF'
5bde1d28afb363d0103324efeb5afc8b2b397fe5e04beabb9b1ef355255ade81  roberta-base/model.safetensors
248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707  gpt2/model.safetensors
a56928052ac6f5d09b97c3834bea6ce3aef9f02b513b5fac98954e7377801572  MOMENT-1-large/model.safetensors
EOF
sha256sum */config.json roberta-base/vocab.json roberta-base/merges.txt roberta-base/tokenizer_config.json
