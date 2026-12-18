#!/usr/bin/env bash
# Set up and run one FACTS2 experiment per scenario: fair2-climate -> cvae2-ais/gis/glaciers -> facts-total.
#
#   tools/run_experiments.sh <workspace> <registry> <prefix> <scenarios...>
#
# <workspace> holds data/{module_specific_input_data,shared_input_data}; experiments go in
# <workspace>/experiments/<prefix>_<scenario>. An experiment that already finished is skipped.
# Env: NSAMPS (1001), BASEYEAR (2015), FEB_REF (v0.7.0), SEALEVEL (cvae2-ais,cvae2-gis,cvae2-glaciers),
# KEEP_CONTAINERS=1 leaves the finished containers in Docker (to inspect their logs).
set -euo pipefail
ws=$1 reg=$2 prefix=$3; shift 3
feb() { uvx --from "git+https://github.com/fact-sealevel/facts-experiment-builder@${FEB_REF:-v0.7.0}" feb "$@"; }
cd "$ws"
for s in "$@"; do
  name="experiments/${prefix}_${s}"
  if [ -f "$name/output-compose/facts-total/all-modules_local_total.nc" ]; then
    echo "== $s: already done"; continue
  fi
  rm -rf "$name"
  echo "== $s: setup"
  echo N | feb setup-experiment --experiment-name "$name" --climate-step fair2-climate \
    --sealevel-step "${SEALEVEL:-cvae2-ais,cvae2-gis,cvae2-glaciers}" --total-all-modules true \
    --pipeline-id "$prefix" --scenario "$s" --baseyear "${BASEYEAR:-2015}" \
    --pyear-start 2020 --pyear-end 2100 --pyear-step 10 --nsamps "${NSAMPS:-1001}" \
    --location-file location.lst --module-specific-input-data "$ws/data/module_specific_input_data" \
    --shared-input-data "$ws/data/shared_input_data" --projection-scale local --module-registry "$reg" \
    > "$ws/$name.setup.log" 2>&1 || { cat "$ws/$name.setup.log"; exit 1; }
  feb generate-compose --experiment-name "$name" > /dev/null
  # facts-total runs as uid 9876 and cannot create its own folder (2026-10-23 finding)
  mkdir -p "$name/output-compose/facts-total" "$name/output-compose/fair2-climate"
  chmod -R a+rwX "$name/output-compose"
  echo "== $s: run"
  start=$(date +%s)
  docker compose -f "$name/experiment-compose.yaml" up --abort-on-container-failure > "$name/compose.log" 2>&1 \
    || { tail -30 "$name/compose.log"; exit 1; }
  [ "${KEEP_CONTAINERS:-0}" = 1 ] || docker compose -f "$name/experiment-compose.yaml" down > /dev/null 2>&1 || true
  echo "== $s: done in $(( $(date +%s) - start )) s"
done
