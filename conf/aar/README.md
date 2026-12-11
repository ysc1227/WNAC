# AAR training-seed layout

Keep training-seed replicas of one experiment together:

```text
conf/aar/<model>/seed0.yml
conf/aar/<model>/seed1.yml
conf/aar/<model>/seed2.yml

runs/aar/<model>/seed0/{best,latest,10k,...,logs}
runs/aar/<model>/seed1/{best,latest,10k,...,logs}
runs/aar/<model>/seed2/{best,latest,10k,...,logs}
```

Each YAML explicitly sets its training `seed` and nested `save_path`.
Other settings must match within a seed-replica group; generation sampling
seeds do not belong in these training-config names. Keep architecture, loss,
and data-protocol changes in separate experiment groups.

Example (inside the training container):

```bash
bash scripts/launchers/train_aar.sh conf/aar/wnac_1_blockwise_pivot005/seed2.yml --gpus 0,1,2,3
```

Add `--resume` to resume the selected seed's `latest` checkpoint.

The `wnac_1_blockwise_pivot005/seed{0,1,2}.yml` group uses token CE and
`data_protocol: legacy_train_crop_inplace`. The flat
`conf/aar/wnac_1_blockwise_pivot005.yml` instead specifies
`fixed_full_condition`; it is a separate data-protocol configuration.

The same convention applies to `wnac_1_sequential_pivot005/seed{0,1,2}.yml`.
These configs include a shared `base.yml`: original RVQ order, 21 sequential
AR stages, token CE, and `legacy_train_crop_inplace`. Only `seed` and
`save_path` differ between replicas. The separate flat
`conf/aar/wnac_1_sequential_pivot005.yml` also specifies
`fixed_full_condition` and is not part of this seed-replica group.

To train sequential seeds 1 then 2:

```bash
bash scripts/launchers/train_aar.sh conf/aar/wnac_1_sequential_pivot005/seed1.yml --gpus 0,1,2,3 && bash scripts/launchers/train_aar.sh conf/aar/wnac_1_sequential_pivot005/seed2.yml --gpus 0,1,2,3
```

This runs seed 2 only after seed 1 succeeds. To resume an interrupted seed,
run its individual command with `--resume`; do not resume seed 1 from seed 0.

Use explicit `runs/aar/<model>/seedN/` paths for checkpoint selection.
The `seed` field controls training randomness. Generation sampling seeds are
selected separately at evaluation time.
