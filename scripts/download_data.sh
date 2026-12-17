#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
data_dir="${project_root}/data/raw"
base_url="https://engineering.case.edu/sites/default/files"
recordings=(97 98 99 100 105 106 107 108 118 119 120 121 130 131 132 133)

mkdir -p "${data_dir}"
for recording in "${recordings[@]}"; do
    destination="${data_dir}/${recording}.mat"
    if [[ -s "${destination}" ]]; then
        printf 'Already present: %s.mat\n' "${recording}"
        continue
    fi
    printf 'Downloading %s.mat\n' "${recording}"
    curl --fail --location --retry 3 \
        "${base_url}/${recording}.mat" \
        --output "${destination}"
done

printf 'CWRU recordings are ready in %s\n' "${data_dir}"
