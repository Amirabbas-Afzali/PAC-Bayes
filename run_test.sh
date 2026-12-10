#!/bin/bash
# Short test job for Isambard. Submit from the repo folder with:  sbatch run_test.sh
# Output goes to test_<jobid>.out in the folder you submitted from.

#SBATCH --job-name=isambard-test
#SBATCH --output=test_%j.out
#SBATCH --time=00:05:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1

echo "Job $SLURM_JOB_ID started on $(hostname) at $(date)"
module load cray-python
python3 test_isambard.py
echo "Job finished at $(date)"
