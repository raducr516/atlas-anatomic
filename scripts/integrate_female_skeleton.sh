#!/bin/zsh
# Rebuild assets/female from the packed body BEFORE the skeleton fixes, then redo everything derived from it.
#   scripts/integrate_female_skeleton.sh <dir with the pre-fix female body> [staging dir]
# The pre-fix body is the output of pack_female.py + the add_*/fix_galea scripts (commit f3d80d2 of assets/female).
# Do not point it at an already fixed assets/female: the modules would be applied twice.
set -e
unset INFERIOR_CACHE SUPERIOR_BONES_CACHE AXIAL_CACHE
ROOT=${0:A:h:h}; SRC=${1:?director sursă}; STAGE=${2:-$ROOT/../atlas-work/integrare/female}
PY=~/.venvs/atlas/bin/python; PYAO=~/.venvs/atlas-ao/bin/python
cd $ROOT
$PY scripts/asset_patch.py apply --src $SRC --out $STAGE \
    fix_female_skeleton_inferior fix_female_skeleton_superior fix_female_skeleton_axial
# a doua etapă pornește de la corpul deja reparat: straturile tâmplei (același modul se aplică și pe corpul
# masculin:  asset_patch.py apply --src assets --out <dir> fix_temple_layers, apoi bake_ao.py assets)
$PY scripts/asset_patch.py apply --src $STAGE --out $STAGE-tampla fix_temple_layers
cp $STAGE-tampla/{positions.bin,normals.bin,ao.bin,catalog.json} assets/female/
$PY scripts/translate_names.py assets/catalog.json assets/female/catalog.json
$PY scripts/annotate_layers.py assets assets/female
$PY scripts/fix_female_brain_sides.py assets/female assets      # after annotate: it swaps regions with the geometry
$PY scripts/build_bone_landmarks.py
$PYAO scripts/bake_ao.py assets/female
$PY scripts/asset_patch.py check assets/female
echo "== GATA: incrementează ASSET_VERSION / FEMALE_ASSET_VERSION (atlas.mjs) și AO_VERSION (viewer.mjs)"
