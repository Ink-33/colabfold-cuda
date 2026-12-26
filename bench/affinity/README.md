# Boltz-2 affinity on MF-PCBA

We use eight [MF-PCBA](https://pubmed.ncbi.nlm.nih.gov/37058588/) targets from the
[Boltzina test set](https://github.com/ohuelab/boltzina/releases/tag/v1.0.1) to measure
how precision in the pocket fold affects Boltz-2 screening performance and runtime.

Boltz-2 folds the full complex, then refolds the region around the ligand. We compare
[Boltz 2.2.1](https://github.com/jwohlwend/boltz/blob/v2.2.1/docs/prediction.md#L240-L247)
with two runs of the same `cf-af3` binary. Both use the fast path for the first fold.
Only the pocket fold changes, from float32 (FP32, default) to Fast (`--fast-affinity`).

## Pipeline

| Step | Script | Output |
|---|---|---|
| 1. Inputs | `prepare.py` | `cohort.csv` with compound IDs, SMILES and activity labels for each target |
| 2. Screen | `run.py` | One JSON file per method and block of 50 compounds in `results/<target>/` |
| 3. Score | `score.py` | CSV on stdout with one row per target and an overall summary |

## Setup

Run from the repository root with Python 3.10+, Boltz 2.2.1 (`boltz` on PATH) and
[a built cf-af3](../../af3/README.md). Download `mf-pcba_test.zip` from
[Boltzina v1.0.1](https://github.com/ohuelab/boltzina/releases/tag/v1.0.1).
`prepare.py` stops if `cohort.csv` exists, and `run.py` stops if `results/<target>/` exists.

```sh
bench=bench/affinity
mkdir -p work/screen/msa
python "$bench/prepare.py" mf-pcba_test.zip work/screen/cohort.csv
```

Provide an unpaired A3M for each [target](targets.fasta) at `work/screen/msa/<target>.a3m`
(query first, one line per sequence, up to 8,192 sequences). The release does not include
the alignments used here.

## Running

Set `WEIGHTS` to the `cf-af3` weights directory containing `af3am-boltz2/`.

```sh
for target in $(sed -n 's/^>//p' "$bench/targets.fasta"); do
  python "$bench/run.py" "$target" work/screen/cohort.csv \
    "work/screen/msa/$target.a3m" work/screen/results \
    --cuda ./cf-af3 --weights "${WEIGHTS:?set WEIGHTS first}" || exit 1
done
python "$bench/score.py" work/screen/cohort.csv work/screen/results
```

## Screening on H100

[subset.txt](subset.txt) lists 125 actives and 875 inactives per target by PubChem CID.
All compounds are single fragments with at most 56 heavy atoms. All three runs used the
same compounds and alignments with a single seed (42). The first fold used 3 recycles and 1 sample,
the pocket fold 5 recycles and 3 samples. Both used 200 diffusion steps.

Each target ran on one NVIDIA H100 with eight AMD EPYC 9654 cores and 96 GB of host memory
on TSUBAME 4.0. Neither `cf-af3` run used FP8 on the H100.
We built `cf-af3` at `dad4a98` with the fast pocket switch using CUDA 13.1.1
(`-O1 -arch=sm_90a --use_fast_math --default-stream per-thread`). We used Boltz-2 weights from `af3-any-model` at `e576f94a`.

We timed all three runs on the same GPU in blocks of 50 compounds, varying the order
between blocks. Each timing covers one Boltz invocation or one `cf-af3` server from startup
through shutdown, including both folds and scoring. Weights were cached. MSA search and
input preparation were excluded. Speedups use total wall times.

### Screening performance

We ranked each target's 1,000 compounds by predicted binding probability
(`affinity_probability_binary`). AUROC and EF1% are averages over the eight targets.
EF1% divides the active fraction in the top ten by the overall active fraction (12.5%).

All three runs scored all 8,000 pairs. With `--fast-affinity`, time per complex fell
from 5.84 to 2.42 s (2.41×).

| Method | s/complex | Speed vs Boltz | AUROC | EF1% | Actives in top 1% |
|---|---:|---:|---:|---:|---:|
| Boltz 2.2.1 | 19.36 | 1× | 0.8046 | 5.30 | 53/80 |
| cf-af3, float32 pocket | 5.84 | 3.32× | 0.8011 | 5.20 | 52/80 |
| cf-af3, `--fast-affinity` | 2.42 | 7.99× | 0.7998 | 5.40 | 54/80 |

### Agreement between runs

We compared binding probabilities and affinity scores (`affinity_pred_value`, log₁₀(IC₅₀ / μM))
between runs. Spearman rank correlation (ρ) and mean absolute error (MAE) were computed
per target and averaged over the eight targets.

| Comparison | Binding probability ρ | Binding probability MAE | Affinity score ρ | Affinity score MAE |
|---|---:|---:|---:|---:|
| FP32 vs Boltz 2.2.1 | 0.9507 | 0.0245 | 0.9190 | 0.1268 |
| Fast vs Boltz 2.2.1 | 0.9497 | 0.0255 | 0.9164 | 0.1315 |
| Fast vs FP32 | 0.9964 | 0.0073 | 0.9944 | 0.0348 |

FP32 and Fast shared 70 of the 80 top-ten selections. The largest absolute difference
in affinity score was 0.4772.

### Per target

Each column lists Boltz 2.2.1 / FP32 / Fast.

| MF-PCBA target | s/complex | AUROC | EF1% |
|---|---:|---:|---:|
| 1053173-743445 | 16.16 / 4.30 / 1.69 | 0.8318 / 0.8298 / 0.8267 | 4.8 / 4.8 / 4.8 |
| 434954-2097 | 20.78 / 7.22 / 3.20 | 0.8767 / 0.8743 / 0.8755 | 8.0 / 8.0 / 8.0 |
| 463203-2650 | 23.11 / 7.30 / 3.27 | 0.8074 / 0.7986 / 0.7977 | 6.4 / 6.4 / 7.2 |
| 493248-485317 | 17.24 / 4.05 / 1.68 | 0.6951 / 0.6845 / 0.6858 | 3.2 / 3.2 / 4.0 |
| 504329 | 17.67 / 4.84 / 1.54 | 0.8398 / 0.8217 / 0.8221 | 4.0 / 5.6 / 4.8 |
| 540297-493091 | 19.60 / 5.92 / 2.28 | 0.7596 / 0.7606 / 0.7592 | 4.0 / 2.4 / 2.4 |
| 588689 | 17.62 / 5.39 / 1.99 | 0.9188 / 0.9246 / 0.9248 | 7.2 / 7.2 / 8.0 |
| 624273-588549 | 22.70 / 7.69 / 3.72 | 0.7075 / 0.7147 / 0.7069 | 4.8 / 4.0 / 4.0 |
