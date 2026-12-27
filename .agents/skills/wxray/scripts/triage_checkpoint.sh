#!/usr/bin/env bash
set -euo pipefail

usage() {
  echo "Usage: $0 <checkpoint_path> [output_dir] [--full|--sample]" >&2
  exit 1
}

CKPT_PATH=""
OUT_DIR=""
MODE_FLAG="--sample"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --full)
      MODE_FLAG="--full"
      shift
      ;;
    --sample)
      MODE_FLAG="--sample"
      shift
      ;;
    -h|--help)
      usage
      ;;
    -*)
      echo "Unknown option: $1" >&2
      usage
      ;;
    *)
      if [[ -z "${CKPT_PATH}" ]]; then
        CKPT_PATH="$1"
      elif [[ -z "${OUT_DIR}" ]]; then
        OUT_DIR="$1"
      else
        echo "Unexpected positional argument: $1" >&2
        usage
      fi
      shift
      ;;
  esac
done

if [[ -z "${CKPT_PATH}" ]]; then
  usage
fi
if [[ -z "${OUT_DIR}" ]]; then
  OUT_DIR="./wxray_triage_out"
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../../.." && pwd)"

if [[ -z "${WXRAY_BIN:-}" ]]; then
  if [[ -x "${REPO_ROOT}/.venv/bin/wxray" ]]; then
    WXRAY_BIN="${REPO_ROOT}/.venv/bin/wxray"
  else
    WXRAY_BIN="wxray"
  fi
fi

mkdir -p "${OUT_DIR}"

"${WXRAY_BIN}" scan "${CKPT_PATH}" "${MODE_FLAG}" -f xray -o "${OUT_DIR}/digest.xray.md" --json-output "${OUT_DIR}/report.json" > /dev/null

echo "Wrote X-Ray digest to ${OUT_DIR}/digest.xray.md and JSON report to ${OUT_DIR}/report.json"
