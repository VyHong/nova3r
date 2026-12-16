#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "$SCRIPT_DIR/../.." && pwd)
SHARED_DATA_ROOT=${SHARED_DATA_ROOT:-/mnt/projects/theses/vyhong}
MOUNT_ROOT=${MOUNT_ROOT:-/tmp/datasets}
MOUNT_HELPER="$REPO_ROOT/bulk_mount_mount_zip.sh"
UNIONFS_BIN=${UNIONFS_BIN:-$(command -v unionfs || true)}
UNIONFS_BIN=${UNIONFS_BIN:-$REPO_ROOT/.deps/unionfs/usr/bin/unionfs}
PYTHON_BIN=${PYTHON_BIN:-/opt/conda/envs/nova3r/bin/python}
CONFIG=${CONFIG:-checkpoints/hunyuan_dit/config_hunyuandit_cubemap_518_ablation.yaml}
CKPT=${CKPT:-exp_output/hunyuandit_cubemap_518_ablation/checkpoints/last.ckpt}

cd "$REPO_ROOT"

# Keep GPU active while FUSE mounts initialize so idle-GPU monitors do not preempt the job.
"$PYTHON_BIN" -u scripts/training/gpu_keepalive.py --memory-fraction 0.5 &
KEEPALIVE_PID=$!
stop_keepalive() {
  if [[ -n "${KEEPALIVE_PID:-}" ]] && kill -0 "$KEEPALIVE_PID" 2>/dev/null; then
    kill "$KEEPALIVE_PID" 2>/dev/null || true
    wait "$KEEPALIVE_PID" 2>/dev/null || true
  fi
  KEEPALIVE_PID=""
}
trap stop_keepalive EXIT INT TERM

mount_specs=(
  "$SHARED_DATA_ROOT/scannetpp/cubemap_data.zip|$MOUNT_ROOT/scannetpp|"
  "$SHARED_DATA_ROOT/scannetpp/udf_color.zip|$MOUNT_ROOT/scannetpp|"
  "$SHARED_DATA_ROOT/scannetpp/fix_vis_latents.zip|$MOUNT_ROOT/scannetpp|"
  "$SHARED_DATA_ROOT/scannetpp/fix_gt_latents.zip|$MOUNT_ROOT/scannetpp|"
  "$SHARED_DATA_ROOT/sage-10k/udf_color.zip|$MOUNT_ROOT/sage-10k|"
  "$SHARED_DATA_ROOT/sage-10k/cubemap_data.zip|$MOUNT_ROOT/sage-10k|-o notrim"
  "$SHARED_DATA_ROOT/sage-10k/fix_vis_latents.zip|$MOUNT_ROOT/sage-10k|"
  "$SHARED_DATA_ROOT/sage-10k/fix_gt_latents.zip|$MOUNT_ROOT/sage-10k|"
  "$SHARED_DATA_ROOT/3dfront/udf_color.zip|$MOUNT_ROOT/3dfront|"
)

FRONT_ROOT="$MOUNT_ROOT/3dfront"
BASES=(panorama_scenes better_gt_latents better_vis_latents)
ADDITIONS=(add_panorama_scenes add_gt_latents add_vis_latents)

mount_3dfront_merged() (
  set -euo pipefail
  for index in "${!BASES[@]}"; do
    base=${BASES[$index]}
    addition=${ADDITIONS[$index]}
    original="$FRONT_ROOT/.original/$base"
    extra="$FRONT_ROOT/$addition"
    merged="$FRONT_ROOT/$base"
    if mountpoint -q "$merged"; then
      fstype=$(findmnt -rn -M "$merged" -o FSTYPE)
      if [[ "$fstype" == fuse.unionfs* ]]; then
        continue
      fi
    fi
    bash "$MOUNT_HELPER" "$SHARED_DATA_ROOT/3dfront/$base.zip" "$FRONT_ROOT/.original"
    bash "$MOUNT_HELPER" "$SHARED_DATA_ROOT/3dfront/$addition.zip" "$FRONT_ROOT"
    while mountpoint -q "$merged"; do
      fusermount -u "$merged"
    done
    mkdir -p "$merged"
    "$UNIONFS_BIN" -o ro "$original=RO:$extra=RO" "$merged"
    echo "Merged $base.zip + $addition.zip at $merged"
  done
)

echo "[$(date -u +%H:%M:%S)] Mounting datasets required for 518 cubemap ablation..."
pids=()
for spec in "${mount_specs[@]}"; do
  IFS='|' read -r source destination options <<< "$spec"
  args=("$source" "$destination")
  if [[ -n "$options" ]]; then
    read -r -a option_args <<< "$options"
    args+=("${option_args[@]}")
  fi
  bash "$MOUNT_HELPER" "${args[@]}" &
  pids+=("$!")
done
mount_3dfront_merged &
pids+=("$!")

for pid in "${pids[@]}"; do
  wait "$pid"
done
echo "[$(date -u +%H:%M:%S)] All required datasets mounted."

stop_keepalive
trap - EXIT INT TERM

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
export PYTHONPATH="${PYTHONPATH:-}:$REPO_ROOT"

if [[ -f "$CKPT" ]]; then
  echo "[$(date -u +%H:%M:%S)] Resuming from $CKPT"
  exec "$PYTHON_BIN" -u training/resume_train.py --config "$CONFIG" --ckpt "$CKPT"
else
  echo "[$(date -u +%H:%M:%S)] Starting fresh training with $CONFIG"
  exec "$PYTHON_BIN" -u training/train.py --config "$CONFIG"
fi
