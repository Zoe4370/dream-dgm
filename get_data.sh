#!/usr/bin/env bash
# Downloads the public datasets used in the paper into ./data
set -e
mkdir -p data && cd data
FM=https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion
for f in train-images-idx3-ubyte train-labels-idx1-ubyte t10k-images-idx3-ubyte t10k-labels-idx1-ubyte; do curl -sfLO $FM/$f.gz; done
JB=https://raw.githubusercontent.com/jbrownlee/Datasets/master
for f in ionosphere sonar glass haberman pima-indians-diabetes banknote_authentication wheat-seeds ecoli abalone wine oil-spill phoneme german; do curl -sfL -o jb_$f.csv $JB/$f.csv; done
SB=https://raw.githubusercontent.com/mwaskom/seaborn-data/master
curl -sfLO $SB/penguins.csv; curl -sfLO $SB/titanic.csv
echo "done"
