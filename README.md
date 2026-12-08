# Dual-camera diagnosis

[Paper](report/paper.pdf)

This repository accompanies the DASE7506 final project on diagnosing synchronization offsets, calibration mismatches, and 2D keypoint faults in dual-camera pose data. It contains the synthetic observations, frozen settings, model-independent scoring code, and the original raw predictions for the formal 40-clip holdout.

## Grading quick start

From the repository root, use Python 3.10 or newer. The Python workflow uses the standard library. To reproduce the reported results, run one of the following commands in a fresh output directory. No account, network, GPU or checkpoint is needed for this replay.

**Linux and macOS**

```sh
python3 -X utf8 -B scripts/reproduce_public.py replay --out outputs/replay
```

**Windows PowerShell**

```powershell
py -3 -X utf8 -B scripts/reproduce_public.py replay --out outputs/replay
```

The command hashes the release files and the original formal-run code, joins reference labels to archived predictions, recomputes every cited tool measurement, and compares the scores, paired outcomes, and evidence to the archive. Its success record is `outputs/replay/verification.json`. Expected totals are rule **34/40**, fixed **32/40**, active **34/40**, with **224/224** cited measurements matching. Compared with fixed, active gets two additional clips correct and regresses on none. The original formal scoring retains one invalid fixed-model decision as a failure. The original `valid_run=false` is preserved in the success record.

To verify the two development sets reported in the abstract, run `python3 -X utf8 -B -m scripts.replay_development_archive` (or use `py -3` on Windows). It independently scores the [archived predictions](development_archive/) and reproduces all three **8/8** results per set and **88** matching tool citations in total.

To run the code tests, use `python3 -X utf8 -B -m unittest discover -s tests -v` (or `py -3` on Windows). The tests use the data and deterministic fixtures in this repository.

| Artifact | Location |
| --- | --- |
| Inference-only holdout observations | [`data/test/observations/manifest.json`](data/test/observations/manifest.json) and `cases/` |
| Holdout labels and generator settings, for scoring after inference | [`data/test/scoring/`](data/test/scoring/) |
| Original predictions and assessment | [`evidence/formal/`](evidence/formal/) |
| Portable original-run provenance and release file hashes | [`provenance.json`](evidence/formal/provenance.json) and [`sha256.json`](evidence/sha256.json) |
| Formal protocol and development-selected settings | [`config/formal.json`](config/formal.json) and [`config/selection.json`](config/selection.json) |

## Run fresh model inference

The project uses an unmodified, pretrained **Qwen3.5-9B Q4_K_M** checkpoint from `lmstudio-community/Qwen3.5-9B-GGUF`. The team did not train or fine-tune model weights. Obtain the identical GGUF from the pinned upstream revision. The download command verifies its size (5,627,044,256 bytes) and SHA-256 (`cd76ec205963b3b33350093e6904d9de16c4e666fd104e1f632d25c7f15f2a13`) before making it available to the inference command. To reuse an existing file, pass its path to `--model` and use `--verify-only`. [Pinned checkpoint download](https://huggingface.co/lmstudio-community/Qwen3.5-9B-GGUF/resolve/1379f25c6b505a3fc737bd7818cb09389cf807c1/Qwen3.5-9B-Q4_K_M.gguf) · [Published model metadata](https://huggingface.co/api/models/lmstudio-community/Qwen3.5-9B-GGUF/revision/1379f25c6b505a3fc737bd7818cb09389cf807c1?blobs=true)

The original formal run used `llama.cpp` b8185 (`2afcdb977`), Windows CUDA 12.4 x64, an RTX 4060 Laptop GPU, 25 GPU layers, an 8192-token context window, and greedy decoding with seed 7506. A clean Git checkout is required for a new formal freeze. The runner reads only observations before writing predictions. It scores those predictions in a second step, using the separately stored references. A fresh run records its own model identity, resources, predictions, and scores. Comparisons across hardware use the archived replay for the reference values. [Backend release](https://github.com/ggml-org/llama.cpp/releases/tag/b8185)

**Windows PowerShell with NVIDIA CUDA**

```powershell
py -3 -X utf8 -B scripts/reproduce_public.py prepare-model
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/setup_windows_backend.ps1
py -3 -X utf8 -B scripts/reproduce_public.py infer --server-exe .runtime/llama-b8185/llama-server.exe --out outputs/new-cuda
```

The setup script verifies the two official release archives. The inference command also checks that `llama-server.exe` has the original executable SHA-256 (`a41e1f09439d7ccdd5f43acd53aa410eedadf17961765fb11a145242759a8167`). [CUDA backend archive](https://github.com/ggml-org/llama.cpp/releases/download/b8185/llama-b8185-bin-win-cuda-12.4-x64.zip) · [CUDA runtime archive](https://github.com/ggml-org/llama.cpp/releases/download/b8185/cudart-llama-bin-win-cuda-12.4-x64.zip)

On Windows, place the checkout, model file and output on the same drive so the frozen run can record their relative paths.

**Linux with NVIDIA CUDA**

Install Git, CMake, a C/C++ compiler and the CUDA Toolkit. These commands build the same backend source revision with platform-specific binaries. The runner verifies the backend commit reported by the resulting executable.

```sh
python3 -X utf8 -B scripts/reproduce_public.py prepare-model
git clone --depth 1 --branch b8185 https://github.com/ggml-org/llama.cpp.git .runtime/llama.cpp
cmake -S .runtime/llama.cpp -B .runtime/llama-build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build .runtime/llama-build --config Release --target llama-server --parallel
python3 -X utf8 -B scripts/reproduce_public.py infer --server-exe .runtime/llama-build/bin/llama-server --allow-backend-variant --out outputs/new-cuda
```

For a CPU-only rerun, build b8185 with CUDA disabled and pass `--cpu` to `infer`. This records a CPU model identity with zero CUDA offload. Full inference on CPU can take substantially longer. The backend binds to local loopback during inference.

## Regenerate the synthetic dataset

The [dataset generator](pose_diagnostics/dataset.py) writes a manifest, observations and reference labels for a given seed. The archived settings record the seeds, motion scaling and camera arrangement for each split. To regenerate the formal holdout in a separate directory:

```sh
python3 -X utf8 -B -m pose_diagnostics.dataset generate --split test --seed 9717462242841587 --speed-scale 1.0 --rig-set standard --out outputs/rebuilt-test
python3 -X utf8 -B -m pose_diagnostics.dataset_validation --data outputs/rebuilt-test --development data/development
```

The same commands run in PowerShell with `py -3` in place of `python3`.

## Build the paper

The report uses the IEEEtran v1.8b LaTeX class in conference mode. With TeX Live and IEEEtran installed, build the PDF from `report/`:

```sh
mkdir -p ../outputs/paper
pdflatex -interaction=nonstopmode -halt-on-error "-output-directory=../outputs/paper" paper.tex
pdflatex -interaction=nonstopmode -halt-on-error "-output-directory=../outputs/paper" paper.tex
```
