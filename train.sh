#!/bin/sh
 
#SBATCH --job-name=train
#SBATCH --output=train.out
#SBATCH --error=train.err
#SBATCH --gres=gpu:1
#SBATCH --nodes=1

# Import image
if podman image exists nova3r; then
    echo "Image nova3r already exists, skipping import."
else
    echo "Importing nova3r container from export..."
    podman import /mnt/home/${USER}/projects/demo/nova3r.tar nova3r
fi

# Start container
echo "Starting container..."
podman run -v /mnt:/mnt:rw \
    -v /usr/bin/start-ssh-server:/usr/bin/start-ssh-server:ro \
    -v /etc/ssh/node_rsa_key:/etc/ssh/node_rsa_key \
    -v /mnt/home/${USER}:/root:rw \
    -v /tmp:/tmp:rw \
    -v /mnt/home/${USER}:/workspaces:rw \
    -w /mnt/home/${USER}/projects/nova3r \
    --device=nvidia.com/gpu=all \
    --network=host -e USER=root --replace \
    --shm-size=1000gb \
    -e CUDA_VISIBLE_DEVICES=0 \
    --device=/dev/fuse \
    --cap-add=SYS_ADMIN \
    --cap-add=SYS_PTRACE \
    --cap-add=IPC_LOCK \
    --cap-add=DAC_READ_SEARCH \
    --cap-drop=MKNOD \
    --security-opt=apparmor:unconfined \
    --security-opt=seccomp=unconfined \
    --name=nova3r-train -d nova3r sleep infinity


# Run commands inside container
RUN() { podman exec nova3r-train "$@"; }
RUN nvidia-smi

echo "Setting up environment and running cubemap 518 training inside container..."
RUN bash -c "
  source /opt/conda/etc/profile.d/conda.sh
  conda activate nova3r || echo 'Failed to activate conda environment'
  python -c 'import torch; print(f\"Num GPUs: {torch.cuda.device_count()}\")'

  # Continue from the canonical latest full-training checkpoint.
  # The training scripts reuse checkpoints/best.ckpt across resumed runs.
  CONFIG=checkpoints/hunyuan_dit/config_hunyuandit_cubemap_518_visible_latent.yaml \
  CKPT=exp_output/hunyuandit_cubemap_518/checkpoints/last.ckpt \
  bash scripts/training/run_cubemap_518_ablation.sh
"
training_status=$?

# Stop and remove the container
echo "Cleaning up..."
podman rm -f nova3r-train
exit "$training_status"
