# Foundry

Can a local language model improve TabPFN fine-tuning by choosing which labeled examples to train on next? Foundry compares three ways to select training data under the same budget of gradient updates.

**A simple class-based rule achieved the highest mean test macro F1 (0.71821).** Random selection scored 0.71732, pretrained TabPFN scored 0.71591 and Qwen3 1.7B scored 0.71504. The agent took longer and did not beat either selection alternative on average.

## Held-out results

| Test macro F1 | Pretrained | Random | Rule-based | Qwen3 1.7B |
|---|---:|---:|---:|---:|
| Student Dropout | 0.44204 | 0.44756 ± 0.00455 | **0.45261 ± 0.00434** | 0.43832 ± 0.00159 |
| Bank Marketing | **0.55575** | **0.55575 ± 0.00000** | 0.55439 ± 0.00118 | **0.55575 ± 0.00000** |
| Dry Bean | **0.93932** | 0.93914 ± 0.00081 | 0.93797 ± 0.00062 | 0.93890 ± 0.00124 |
| HTRU2 | 0.92653 | 0.92682 ± 0.00025 | **0.92786 ± 0.00116** | 0.92720 ± 0.00116 |
| **Four-dataset mean** | 0.71591 | 0.71732 ± 0.00095 | **0.71821 ± 0.00146** | 0.71504 ± 0.00012 |

Each entry shows the mean ± sample standard deviation across three seeds. The last row weights datasets equally within each seed. The fixed pretrained model ran once per dataset. [All four metrics](results/README.md) · [Individual checkpoints](results/test.csv) · [Round history](results/rounds.csv)

![Change in test macro F1 from pretrained TabPFN for each strategy and dataset](docs/figures/test-gains.svg)

Student Dropout accounts for most of the rule's advantage. On Dry Bean, all three strategies fell below pretrained performance. Bank Marketing highlights why accuracy alone can mislead. The pretrained model classified 89.2% of cases correctly but identified only 5 of 52 subscribers.

## How it works

![Five rounds of training and development feedback followed by validation selection and a held-out test](docs/figures/architecture.svg)

[Preparation](prepare_datasets.py) stratifies each UCI dataset once with seed 42. Identical feature rows stay together after exclusions. All strategies draw from the same training pool. Each round selects 256 distinct rows, with at least two per class. Rows can recur across rounds.

| Selector | How it spends the 256 rows |
|---|---|
| Random | Sample uniformly without replacement, subject to class coverage. |
| Rule-based | Reserve half for classes whose development F1 falls below macro F1. Divide that quota equally, then fill remaining slots at random. |
| Qwen3 1.7B | Review development errors and previous allocations. Assign quotas to nearest-neighbour search, class balancing, feature filtering or random sampling. Python validates the plan and retrieves training rows locally. |

[The benchmark](benchmark.py) starts each strategy from identical TabPFN v2 weights for seeds 42, 123 and 456. Each of five rounds carries the weights forward and takes ten AdamW steps with a fresh optimizer. Development feedback guides subsequent selections. Qwen never receives validation or test results.

[Final evaluation](evaluate.py) freezes the highest validation macro F1 checkpoint for every dataset, strategy and seed. Earlier rounds win exact ties. The 36 selected checkpoints and four baselines use the same four-estimator inference settings and labeled context within each dataset, capped at 3,000 training rows. No weights or thresholds change during testing.

## Learning curves and cost

![Validation macro F1 across five rounds with a separate scale for each dataset](docs/figures/learning-curves.svg)

Equal update counts still left a substantial difference in runtime. Over five rounds, Qwen spent **59.7 seconds selecting data** on average, compared with under 0.1 seconds for each alternative. Training averaged 21–23 seconds per strategy. The timings cover accepted runs on an 8 GB M2 MacBook Air and exclude evaluation. [Protocol, resource measurements and retries](docs/experiments.md#multi-dataset-benchmark)

![Average training and selection time per five-round run on Apple M2](docs/figures/cost.svg)

## Reproduce the figures

The published CSV files are sufficient. This path uses Python 3.12 and skips model installation.

```bash
git clone https://github.com/KavinSivaharan/Foundry.git
cd Foundry
python3.12 -m venv work/venv
source work/venv/bin/activate
python -m pip install -r requirements-figures.txt
python scripts/plot_results.py
```

This regenerates three vector plots in `docs/figures/` and a printable PDF in `work/figures.pdf`.

## Reproduce the benchmark

Use the environment above and install [Ollama](https://ollama.com/). The reference run used Python 3.12.11, PyTorch 2.16.0, TabPFN 10.5.0 and Ollama 0.40.26. Allow about 5 GiB for checkpoints plus space for dependencies, downloads and predictions. Initial downloads require internet access. All selection, training and scoring run locally.

Start a single Ollama server in a separate terminal.

```bash
OLLAMA_NO_CLOUD=1 OLLAMA_NUM_PARALLEL=1 OLLAMA_CONTEXT_LENGTH=3072 \
  OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 ollama serve
```

In the activated environment, run from the repository root. The smoke test fetches and verifies the pinned TabPFN checkpoint. The test suite uses the download cache and can fetch missing UCI sources for all seven registered datasets.

```bash
python -m pip install -r requirements-baseline.txt
ollama pull qwen3:1.7b
python prepare_datasets.py students bank beans htru2
python baseline.py students --smoke
python -m unittest discover -v
python benchmark.py --device mps
python evaluate.py --device mps
python scripts/plot_results.py --results work/final/results --output work/figures
```

Run one benchmark process at a time. Repeat the same command to resume. If you already have the completed benchmark and its prepared data, run only the last two commands. Evaluation verifies the saved checkpoints and reuses matching test predictions. The local outputs in `work/` stay outside Git. See [experiment details](docs/experiments.md#final-evaluation) for the checks and file formats.

## Limitations

Four datasets, one split each and three training seeds give limited evidence about generalization. The standard deviations describe seed variation on those fixed splits. They cannot establish statistical superiority. Grouping identical inputs cannot rule out repeated individuals. Public benchmark overlap with pretraining is unknown. Model versions, hardware and local generation can affect repeat runs.

Built with PriorLabs-TabPFN. See the [TabPFN v2 weight license](https://huggingface.co/Prior-Labs/TabPFN-v2-clf/blob/main/LICENSE.txt) and [UCI sources, attribution and feature exclusions](docs/DATASETS.md). This repository distributes code and benchmark summaries. Raw records, predictions and model weights stay local.
