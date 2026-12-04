#!/bin/bash
# Downloads the pretrained checkpoints, ANI datasets, and pre-computed
# result caches (data/, model/, results/) from the GitHub Release "assets-v2"
# of this repository. See README.md, section 3.
# (assets-v2 = assets-v1 plus the files for the conditions analysis, the ANI-1x
#  E+F study and the shot-noise study; an existing assets-v1 extraction is
#  completed in place - identical files are simply overwritten.)
set -euo pipefail

ASSETS_URL="https://github.com/nusanyoma/Quantum-MLIP/releases/download/assets-v2/code_code_assets-v2.tar.gz"
EXPECTED_SHA256="eaf50cc1ddfa3349fb895c3a7132f21912ee21512f9ba775aaf2e0bf861c1246"

cd "$(dirname "$0")"

# assets-v2 is complete once its marker file (the ANI-1x test cache) is there
if [ -f data/ani1x_ef_cache_test_D1-4.npz ] && [ -d model ] && [ -d results ]; then
    echo "assets-v2 already extracted - nothing to do."
    echo "Delete data/*.h5, data/*.npz, model/ and results/ first if you want to force a re-download."
    exit 0
fi

echo "Downloading assets from $ASSETS_URL ..."
curl -L --fail -o assets.tar.gz "$ASSETS_URL"

echo "Verifying checksum ..."
echo "${EXPECTED_SHA256}  assets.tar.gz" | sha256sum -c -

echo "Extracting ..."
tar -xzf assets.tar.gz
rm assets.tar.gz

echo "Done. data/, model/, results/ and 02_ani_dataset_results/*.pickle are now populated."
