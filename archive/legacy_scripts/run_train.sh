#!/usr/bin/env bash
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate evuav
cd "$HOME/EV-UAV"
export CUBLAS_WORKSPACE_CONFIG=":16:8"
python train.py --config /home/enz/EV-UAV/configs/evisseg_evuav.yaml
