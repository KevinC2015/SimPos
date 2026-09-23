#!/usr/bin/env bash
# Per-category k-core threshold, shared by scripts/run_pipeline.sh (which builds
# catalogs and embeddings) and scripts/run_tokenizers.sh (which fits quantizers on
# them).
#
# Every stage MUST agree on the value, because the artifacts are keyed by it:
#   processed/<category>/catalog_k<k>.json.gz
#   processed/<category>/item_emb_<encoder>_k<k>.parquet
#   out/<tokenizer>/<category>/<encoder>/kcore_<k>_ncodebook_<n>_size_<s>/
# A disagreement makes a later stage look for artifacts an earlier stage never
# built. Defining the mapping once removes that failure mode.
#
# Source it after the scripts' `cd "$(dirname "$0")/.."`:
#   source scripts/lib/k_core.sh
#
# Overrides:
#   K_CORE_DEFAULT=5 ...                              # the fallback value
#   K_CORE_HIGH=20 ...                                # the elevated value
#   K_CORE_HIGH_CATEGORIES="Books CDs_and_Vinyl" ...  # which categories get it

K_CORE_DEFAULT="${K_CORE_DEFAULT:-10}"
K_CORE_HIGH="${K_CORE_HIGH:-15}"
read -r -a K_CORE_HIGH_CATEGORIES <<< "${K_CORE_HIGH_CATEGORIES:-Beauty_and_Personal_Care Clothing_Shoes_and_Jewelry}"

# Print the k-core threshold for one category.
#
# Args:
#   $1: Canonical Amazon 2023 category name.
# Outputs:
#   K_CORE_HIGH when the category is listed in K_CORE_HIGH_CATEGORIES,
#   K_CORE_DEFAULT otherwise.
k_core_for() {
  local category="$1"
  local high
  for high in "${K_CORE_HIGH_CATEGORIES[@]}"; do
    if [[ "$category" == "$high" ]]; then
      printf '%s\n' "$K_CORE_HIGH"
      return 0
    fi
  done
  printf '%s\n' "$K_CORE_DEFAULT"
}

# Print a one-line summary of the active policy.
k_core_policy() {
  printf 'k-core: %s for %s; %s otherwise\n' \
    "$K_CORE_HIGH" "${K_CORE_HIGH_CATEGORIES[*]}" "$K_CORE_DEFAULT"
}
