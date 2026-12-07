#!/usr/bin/env bash
# Download the pinned public sources the cartridges and task suites are built from.
#
#   data/chebi.owl            ChEBI release 249 (CC BY 4.0)
#   data/ReactionClassifier/  schwallergroup/ReactionClassifier @ 4d26f18 (MIT)
#
# Only needed to *rebuild* cartridges and tasks (`make data`); the built artefacts
# are committed, and grading/figures run without them.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data

CHEBI_URL="http://ftp.ebi.ac.uk/pub/databases/chebi/archive/rel249/ontology/chebi.owl.gz"
CHEBI_MD5="0271ee96b17dadf0754d1d3bce71bb9c"
RXC_REPO="https://github.com/schwallergroup/ReactionClassifier.git"
RXC_COMMIT="4d26f18a2350dfc9bdba8d57742fd3344545c3a0"

md5() { md5sum "$1" 2>/dev/null | cut -d' ' -f1 || md5 -q "$1"; }

if [[ -f data/chebi.owl && "$(md5 data/chebi.owl)" == "$CHEBI_MD5" ]]; then
  echo "data/chebi.owl: release 249 already present"
else
  echo "downloading ChEBI release 249 ..."
  curl -fSL --retry 3 "$CHEBI_URL" | gunzip -c > data/chebi.owl.tmp
  [[ "$(md5 data/chebi.owl.tmp)" == "$CHEBI_MD5" ]] || { echo "checksum mismatch for chebi.owl" >&2; exit 1; }
  mv data/chebi.owl.tmp data/chebi.owl
fi

if [[ ! -d data/ReactionClassifier/.git ]]; then
  git clone --quiet "$RXC_REPO" data/ReactionClassifier
fi
git -C data/ReactionClassifier -c advice.detachedHead=false checkout --quiet "$RXC_COMMIT"
echo "data/ReactionClassifier: $(git -C data/ReactionClassifier rev-parse --short HEAD)"
