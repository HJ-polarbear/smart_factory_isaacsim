#!/usr/bin/env bash
# usage: run_kitting.sh <cube|sphere|bar> <seed>
set -e
P=$HOME/smart_factory_kitting
TRUE=$1; SEED=$2
OUT=$(mktemp -d)
cd $HOME/IsaacLab
./isaaclab.sh -p $P/data_gen/generate_dataset.py --per-class 1 --seed $SEED --out $OUT --headless > $OUT/gen.log 2>&1
IMG=$(ls $OUT/$TRUE/rgb_*.png | head -n 1)
CLS=$(env -u PYTHONPATH -u LD_LIBRARY_PATH -u PYTHONHOME /home/manzo/venv_tf/bin/python $P/sim_cell/classify.py $IMG $TRUE)
echo "image=$IMG bin=$CLS"
./isaaclab.sh -p $P/sim_cell/kitting_scene.py --seed $SEED --cls $CLS
