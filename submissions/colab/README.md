# E03 Colab handoff

For a complete teammate handover, including the single copy-paste agent prompt and measured project state, read `TEAMMATE_HANDOVER.md` first.

## Files to use

- `e03_residual_runner.ipynb`: upload this notebook to Colab.
- `../artifacts/colab/e03_colab_input.zip`: upload this archive to Google Drive at `My Drive/amazon_ml_2026/e03_colab_input.zip`.
- `run_e03_colab.py`: invoked by the notebook; no manual command is required.

The archive SHA-256 is recorded in `../artifacts/colab/e03_colab_input.json`.

## Run

1. Open Colab using the account with the compute entitlement.
2. Upload `e03_residual_runner.ipynb` with **File → Upload notebook**.
3. Select **Runtime → Change runtime type → High-RAM → CPU**.
4. Upload `e03_colab_input.zip` to the exact Google Drive path above.
5. Run every notebook cell in order.
6. Leave the long inference cell running. It snapshots resumable delta files to `My Drive/amazon_ml_2026/e03_checkpoints/` every five minutes.
7. If the runtime is replaced, select High-RAM CPU again and rerun all cells. Indexes must rebuild on the new VM, after which inference resumes from the Drive snapshots.
8. On completion, download `My Drive/amazon_ml_2026/e03_delta_results.zip`.

Local measurements were about 2.43 hours to build both indexes and 5.72 hours for two-worker inference. Colab performance may differ. At least 28 GiB of free VM-local disk and 12 GiB of RAM are enforced before the long job starts.

## Finish locally

Place the downloaded result at `artifacts/colab/e03_delta_results.zip`. Extract its six files into `artifacts/e03_delta_colab/`, then run:

```powershell
$py = "C:\Users\Hindu\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"

& $py -m src.ber.e03_delta_assemble `
  --delta artifacts/e03_delta_colab/delta_0.tsv artifacts/e03_delta_colab/delta_1.tsv `
  --out output_v3 `
  --scores artifacts/e03_delta_output/scored_pairs.tsv
```

Do not submit `output_v3` until the full streaming check and the memory-bounded strict and official validators pass.
