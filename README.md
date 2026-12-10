# Dream gates for Darwin Gödel Machines

Code, per-seed results and paper source for the preprint *Dream Gates for Darwin Gödel Machines: When Does Generative Replay Protect a Self-Modifying Agent from Regression?* (Zoe Faith Gumise, 2026).

The paper is available at [doi.org/10.5281/zenodo.25033783](https://doi.org/10.5281/zenodo.25033783). Two experiments:

**Experiment A** (class-incremental Fashion-MNIST, JAX): fine-tuning, EWC, raw replay, Gaussian-noise replay, and VAE-based deep generative replay at three generator capacities, plus joint training.

**Experiment B** (DGM-structured testbed): agents are Python source mutated at the AST level, validated by execution, kept in an archive with DGM-style parent sampling, and evaluated on 13 real tabular classification tasks over three phases. Conditions: plain DGM, an edit-distance anchor, raw replay, and dream gates built from three generators of different fidelity. The mutator is programmatic, not a language model, so this is not a SWE-bench experiment.

## Run it

```bash
pip install -r requirements.txt
./get_data.sh                      # downloads datasets into ./data
python expA.py 0,1,2,3,4 finetune,ewc,raw,joint,gr_noise,gr_z32,gr_z8,gr_z2
python run_many.py 0 12            # Experiment B, resumable, skips finished seeds
python figs.py                     # figures and statistics
```

Experiment B takes roughly two minutes per seed on one CPU core. Seeds 0 to 6 and 8 are included in `results/`. Seeds 7 and 9 did not finish within the compute limit and are excluded. Seeds 0 to 6 ran before the 1.5 second per-fit timeout was added to `dgm_ml.py`.

## Layout

`dgm_ml.py` mutation operators, validity check, archive and objectives. `drive.py` one seed, all conditions. `run_many.py` seed loop. `prep.py` dataset loading. `expA.py` Experiment A. `figs.py` figures and statistics. `results/` and `res_expA/` raw per-seed outputs. `discarded_prefix_runs/` generative-replay runs from before a labelling bug was fixed (the replay labeller was one task out of date); they are kept for transparency and are not used anywhere in the paper.

## License

MIT, see `LICENSE`. The datasets are third-party and keep their own terms.

