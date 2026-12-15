#!/bin/bash --login
#SBATCH --job-name=hex_12x96
#SBATCH -p gpuL
#SBATCH --gres=gpu:1
#SBATCH -n 1
#SBATCH -c 12
#SBATCH --mem=32G
#SBATCH -t 0-12
#SBATCH --output=/mnt/iusers01/fse-ugpgt01/compsci01/x77599jl/COMP34111-AI-Games-Hex/runs/hex_train_12x96/slurm_%j.out
# 10-block net grown from the 6-block 11x11_main run (see grow_net.py in the repo root).
# Resubmit this same script to continue; the grow step only runs the first time.
REPO=/mnt/iusers01/fse-ugpgt01/compsci01/x77599jl/COMP34111-AI-Games-Hex
OUT=$REPO/runs/hex_train_12x96
cd $REPO
mkdir -p $OUT
source agents/Group004/training/jobs/env_gpu.sh
bash agents/Group004/build.sh >> $OUT/train.log 2>&1 || { echo "build.sh failed" | tee -a $OUT/train.log; exit 1; }
python -c "from agents.Group004 import hexmcts; print('hexmcts ok')" >> $OUT/train.log 2>&1 || { echo "hexmcts import failed" | tee -a $OUT/train.log; exit 1; }
source agents/Group004/training/jobs/memlog.sh
memlog $OUT/mem.log
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 60 >> $OUT/gpu.csv &
echo "$(date '+%F %T') job $SLURM_JOB_ID on $(hostname) cpus=$SLURM_CPUS_PER_TASK $(nvidia-smi --query-gpu=name --format=csv,noheader)" | tee -a $OUT/train.log
python -u -m agents.Group004.training.coach --config 12x96 --resume --rounds 4000 >> $OUT/train.log 2>&1
rc=$?
echo "$(date '+%F %T') job $SLURM_JOB_ID coach exit code: $rc" | tee -a $OUT/train.log
exit $rc
