#!/usr/bin/env bash
# NIST23 hold-out: compounds new in NIST23 are the test set. Train the TCN and
# rescore models on the rest and evaluate, alone and with BUDDY and SIRIUS.
# Run from the repository root with the raw data of train_release_v2.5.sh
# (data/origin/).
set -e
source experiments/running_scripts/compare.sh

DATA=./data/nist23_pkl

# The release models' libraries, as in train_release_v2.5.sh
for spec in "qtof agilent nist20 nist23 mona waters gnps" "orbitrap nist20 nist23 mona gnps"; do
    set -- $spec; INST=$1; shift
    CONFIG=./msfiddle/config/fiddle_tcn_$INST.yml
    TCN=./check_point/fiddle_tcn_${INST}_nist23.pt
    RESCORE=./check_point/fiddle_rescore_${INST}_nist23.pt

    python experiments/scripts/prepare_msms_nist23.py --dataset "$@" --instrument_type $INST \
        --config_path $CONFIG --pkl_dir $DATA/

    python -u experiments/scripts/train_tcn_gpus_cl.py \
        --train_data $DATA/${INST}_train.pkl --val_data $DATA/${INST}_val.pkl \
        --config_path $CONFIG --checkpoint_path $TCN --device 0 1

    python experiments/scripts/prepare_augment_rescore.py \
        --train_data $DATA/${INST}_train.pkl --val_data $DATA/${INST}_val.pkl \
        --config_path $CONFIG --resume_path $TCN --rescore_dir $DATA/ \
        --pos_cap 10 --neg_per_pos 8 --tolerance 50 --device 0
    python experiments/scripts/train_rescore.py \
        --train_data $DATA/${INST}_rescore_train.pkl \
        --val_data $DATA/${INST}_rescore_val.pkl \
        --config_path $CONFIG --resume_path $TCN --checkpoint_path $RESCORE --device 0

    compare $DATA/${INST}_test.mgf $INST ${INST}_nist23 \
        --config_path $CONFIG --resume_path $TCN --rescore_resume_path $RESCORE
done
