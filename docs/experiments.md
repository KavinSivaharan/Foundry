# Experimental protocol

The [README](../README.md) shows how to reproduce the full benchmark. Run commands here from the project root. The standalone scripts below document the earlier development stages. The benchmark runs the selection and fine-tuning loop directly and does not use the pilot checkpoints.

- [Datasets and splits](DATASETS.md)
- [Multi-dataset benchmark](#multi-dataset-benchmark)
- [Final evaluation](#final-evaluation)

## Pretrained baseline

**Built with PriorLabs-TabPFN.** For local inference on an 8 GB M2, [baseline.py](../baseline.py) uses the compact [TabPFN v2 base classifier](https://huggingface.co/Prior-Labs/TabPFN-v2-clf) under the [Prior Labs License](https://huggingface.co/Prior-Labs/TabPFN-v2-clf/blob/main/LICENSE.txt). The [original compatibility screen](DATASETS.md#historical-compatibility-review) considered 3.5. Compare any later adaptation against a baseline from the same starting checkpoint.

With prepared splits already present, run from the repository root. Use the Python 3.12 environment from the [setup instructions](../README.md#reproduce-the-figures).

```bash
work/venv/bin/python -m pip install -r requirements-baseline.txt
work/venv/bin/python -m unittest -v tests.test_baseline
work/venv/bin/python baseline.py students --smoke
work/venv/bin/python baseline.py students
```

Replace `students` with a prepared registry key. The first run fetches the pinned 29 MB checkpoint into `work/models/` and checks its SHA-256. The smoke run uses a stratified sample of up to 256 training rows and the first 32 development rows. The full run uses every training row as labeled context. TabPFN's `fit` sets up preprocessing and context without updating weights. The script uses seed 42, four estimators, one preprocessing worker and memory-saving inference. Automatic device selection prefers CUDA, then Apple MPS, then CPU. Override with `--device` if needed.

The script reads categorical positions from the prepared schema. It computes class probabilities before reading development labels. Validation and test files stay closed. The initial standalone run used Student Dropout. HTRU2 exceeds the [v2 training size recommendation](https://docs.priorlabs.ai/models) of 10,000 rows. For such inputs the script warns and requests full context, which can require more memory than this Mac has.

Each run writes to `work/baseline/<key>/smoke/` or `work/baseline/<key>/development/` under Git's existing ignore rule. Rerunning the same mode replaces its local results.

- `predictions.csv` records the zero-based development row, actual and predicted labels, confidence (the largest class probability) and the probability for every class. Confidence is a model score without a calibration guarantee.
- `metrics.json` records the setup, accuracy, macro precision, macro recall, macro F1 and per-class precision, recall, F1 and support. Each macro metric averages the corresponding class scores equally. Undefined scores count as zero.

## Automated failure analysis

Run [failure_analysis.py](../failure_analysis.py) from the repository root after saving a full development baseline for the selected registry key. It uses the existing pandas and PyYAML dependencies. The unit tests use synthetic data.

```bash
work/venv/bin/python -m unittest -v tests.test_failure_analysis
work/venv/bin/python failure_analysis.py students
```

The script matches each prediction to the prepared development features by zero-based `development_index`. It checks row coverage, actual labels, feature names and class scores before writing `work/baseline/<key>/development/failure_report.json` beside the predictions. It reads only the prepared schema, development files, registry and saved predictions. No model is loaded. The report stays local and is replaced on each run.

The report includes every error in descending confidence order. Its `rules` field records the descriptive cutoffs used in the terminal summary.

- A class is flagged when its F1 falls below the unweighted mean of class F1 scores. A confusion direction (actual → predicted) is frequent if it occurs at least five times and accounts for at least 10% of all errors. A prediction is high confidence at 80% or above.
- Within each **true class**, compare correct and missed rows. For numerical features the report gives counts, means and quartiles. The mean gap is the missed mean minus the correct mean, divided by the standard deviation across that class. For each categorical value the report gives counts, shares and the missed share minus the correct share. Undefined comparisons are `null`.
- The summary skips feature comparisons if either group has fewer than 10 rows and omits category values with fewer than 10 combined observations in that class. The JSON retains these entries with `small_comparison` and `small_level` flags. These differences describe associations and can reflect small samples or correlated inputs.

## Compare training data selection strategies

[select_data.py](../select_data.py) builds three equal-size subsets from the same training pool. Supply any registry key with a complete development failure report. The script checks the report against saved predictions and development features. Development examples can guide a search, but the output always comes from zero-based training positions. No TabPFN inference or weight updates occur.

Use the dataset preparation environment with `requirements.txt` installed. Start [Ollama](https://ollama.com/) locally. For a local-only server, run `OLLAMA_NO_CLOUD=1 ollama serve` in a separate terminal. Pull [Qwen3 1.7B](https://ollama.com/library/qwen3:1.7b) once. Selection then runs on the Mac without internet access or an API key. The unit tests use synthetic fixtures and a simulated Ollama response.

```bash
ollama pull qwen3:1.7b
work/venv/bin/python -m unittest -v tests.test_select_data
work/venv/bin/python select_data.py students --size 256
```

The default budget is 256 training rows per strategy. Each starts with seed 42, samples without replacement, then shuffles the result. Different strategies can select the same row.

| Strategy | Allocation |
|---|---|
| Random | Draw uniformly from the full training pool. |
| Rule-based | Reserve half, rounded down, for classes with F1 below macro F1. Divide that quota equally, breaking ties in report order and capping each share at its available count. Draw the rest uniformly from unused rows. Without a weak class, sample everything randomly. |
| Agent-driven | Qwen chooses a verified failure pattern, gives a rationale and assigns relative weights to distinct tool calls. Convert the weights to whole rows by largest remainder, with ties in call order. |

Qwen receives aggregate class and confusion statistics, supported feature contrasts and an action menu through the loopback-only [Ollama chat endpoint](https://docs.ollama.com/api/chat). Thinking is disabled, context is limited to 3,072 tokens and `keep_alive` is zero to unload after each response. Python checks the [structured JSON](https://docs.ollama.com/capabilities/structured-outputs), priority, weights, targeted action, available rows and final size. An infeasible plan gets up to two revisions. A failed run stops before replacing any subsets. Treat the model's written explanation as a hypothesis. Its factual claims may need checking against the report.

[The four tools](../selection_tools.py) operate on unused training rows in the requested order.

- **Nearest neighbour** ranks rows of the requested class by distance to the closest missed development example of that true class. Every categorical mismatch contributes one. Each numerical difference is divided by the training range and capped at one. Constant numerical features are skipped. Training order breaks ties after rounding distances to 12 decimal places.
- **Class balancing** draws uniformly from the specified class.
- **Feature filtering** draws from a class under a specified condition. For sufficiently large comparisons, offer the largest absolute standardized mean gap with differing medians and the largest positive categorical share gap among supported levels. Numeric cutoffs use the missed median on the side of the shift.
- **Random sampling** draws uniformly across all remaining classes.

Under `work/curated/<key>/`, each of `random/`, `rule_based/` and `agent_driven/` contains aligned `X.csv`, `y.csv` and `provenance.csv` files. Provenance identifies the training position and action for every row. The agent folder also contains `agent_decisions.json` with the evidence, model settings, rejected plans, chosen priority, explanation, weights and quotas.

`comparison.json` records class counts, pairwise overlap and elapsed seconds. Timings cover planning, selection and row checks, including model loading and generation for the agent. They exclude shared input checks, model download and file writes. Rerunning replaces these local results. Equal row counts control sample size, while selection costs vary. Step 5 alone cannot establish a performance gain.

## Controlled TabPFN v2 fine-tuning

[finetune.py](../finetune.py) uses the baseline Python environment, the local SHA-256-verified v2 classifier checkpoint, and the three 256-row subsets from selection. The updated Qwen prompt aims to maximize macro F1 across all classes while limiting regressions. Rerun selection with the updated prompt before the experiment if the existing subsets came from the previous version. No Ollama process is needed during training.

```bash
work/venv/bin/python -m unittest -v tests.test_finetune
work/venv/bin/python finetune.py students --smoke
work/venv/bin/python finetune.py students
```

The smoke run uses 64 stratified rows from the random subset, takes one optimizer step and reloads the checkpoint without opening validation. It saves separately under `work/finetuning/<key>/smoke/`. A full run uses the original pretrained checkpoint for each strategy. The script checks all training positions, features and labels against the prepared training split. Subsets must contain all classes. Each fit and evaluation runs sequentially in a fresh process. The default device is Apple MPS. Use `--device cpu` or `--device cuda` on other hardware.

**Training protocol.** The [Prior Labs fine-tuning classifier](https://docs.priorlabs.ai/capabilities/fine-tuning) uses gradient descent on the v2 transformer. Each epoch uses one estimator and all 256 selected rows, repartitioned into 192 labeled context rows and 64 query rows for cross-entropy loss. Each run uses seed 42, ten AdamW updates, learning rate 0.00001, weight decay 0.01, gradient clipping at 1.0 and activation checkpointing. There is no internal validation split, early stopping, learning-rate schedule or checkpoint selection. A skipped update, non-finite loss, missing gradient or unchanged weights prevents a successful comparison.

**Evaluation protocol.** After all three fits finish, reload each checkpoint and the original baseline using the same four-estimator classifier. All four receive the same labeled context in the same order. Use the full prepared training split up to 3,000 rows, then a common seed-42 stratified sample for larger datasets. Evaluate once on the full validation split. The runner checks parameter, context and validation fingerprints. Macro precision and macro F1 give each class equal weight. The test split remains untouched.

Under `work/finetuning/<key>/full/`, each strategy folder contains `tabpfn-v2.ckpt` and `training.json` with training indices, losses, parameter changes, elapsed fit time and memory. Training time covers the trainer's fit through device synchronization. Peak RSS is the worker process's resident high-water mark through fit. The MPS figure is the largest driver allocation observed at optimizer step boundaries. These measures overlap on unified memory hardware. Each model folder, including `baseline/`, contains `validation.json` and `validation_predictions.csv`. The combined `comparison.json` summarizes the run. Rerunning replaces local outputs.

**Student Dropout pilot.** Qwen and the rule selected the same 256 training positions in the same order. Their independent runs produced identical final weights and validation predictions. This single-seed comparison has two distinct curated subsets and cannot distinguish agent selection from the rule on this dataset.

## Five rounds of autonomous fine-tuning

[iterate.py](../iterate.py) starts from the original local TabPFN v2 checkpoint and the prepared training and development data. Start local Ollama with Qwen3 1.7B installed as in the selection instructions. Use the same environment as for controlled fine-tuning. No new dependencies or API keys are required.

```bash
work/venv/bin/python -m unittest -v tests.test_iterate tests.test_finetune tests.test_select_data
work/venv/bin/python iterate.py students
```

Replace `students` with a prepared registry key. MPS is the default. The runner uses a single worker for one round at a time and releases it before the next Qwen request. Each round follows the same protocol.

1. Generate a new selection for each strategy using the same sampling seed for all strategies in a round. The seeds advance from 42 to 46. Each selection contains 256 distinct training positions. Rows can recur across rounds or strategies. Random sampling ignores the scores. The rule updates its below-average class list from its own latest development report.
2. Qwen receives its own development failure summary and a history of tool allocations, macro F1 and class F1 starting with the pretrained baseline. The context limit is 3,072 tokens for up to four classes and 6,144 for larger class menus. The prompt flags classes below macro F1 for two consecutive measurements and F1 decreases since the last measurement. Qwen chooses the priority, tools and weights. Python verifies the actions, quotas, class coverage and training provenance. Treat the free-text rationale as a model output that can contain errors.
3. Train sequentially with the controlled fine-tuning settings. All three start from the same pretrained weights in round one. Later rounds load the last checkpoint from the same strategy. AdamW starts fresh every round. Each strategy gets ten gradient updates per round and 50 in total, with training seed 42. Planning time varies by strategy.
4. Evaluate every new checkpoint on the full development split using the same labeled training context. Regenerate the failure report from these predictions for the next selection. Check the weight fingerprints, training budgets, context and evaluation rows.

After all five rounds finish, evaluate the baseline and 15 frozen checkpoints on validation. Choose the highest validation macro F1 per strategy, breaking exact ties in favor of the earlier round. Qwen never receives validation scores. The test split stays closed during checkpoint selection. A best-of-five validation score is a checkpoint selection result and can overestimate performance on new data.

The Git-ignored directory `work/iterative/<key>/` contains the baseline, `development_history.json` and the final `comparison.json` with scores and best checkpoint paths. Each `round_<number>/<strategy>/` holds the selected data and provenance, `decisions.json`, `training.json`, `tabpfn-v2.ckpt`, development and validation predictions and metrics, and the development failure report. Rerunning replaces the local results for that dataset.

### Student Dropout validation pilot

The original checkpoint scored 0.48624 on development and 0.45251 on validation. Each cell below shows development and validation macro F1, in that order. Bold marks the best validation score per strategy.

| Round | Random | Rule-based | Qwen3 1.7B |
|---|---|---|---|
| 1 | 0.48667 / 0.45453 | 0.47158 / 0.44718 | 0.48174 / **0.45112** |
| 2 | 0.49095 / **0.45973** | 0.49156 / 0.45383 | 0.46886 / 0.44605 |
| 3 | 0.48166 / 0.45907 | 0.48538 / 0.45735 | 0.47970 / 0.44871 |
| 4 | 0.48298 / 0.45930 | 0.49090 / **0.46063** | 0.48197 / 0.44854 |
| 5 | 0.48053 / 0.45818 | 0.47992 / 0.45805 | 0.47896 / 0.44882 |

The rule reserved 128 rows for Enrolled every round. Qwen targeted Dropout in four rounds. After Enrolled development F1 fell to 0.09302, Qwen targeted that class in round three, selecting 191 Enrolled rows in total. It returned to Dropout in rounds four and five. Its explanations in rounds one and four incorrectly attributed the lowest F1 to Dropout. Enrolled had the lowest F1 at every decision point.

The best rule-based and random checkpoints each classified 405 of 664 validation students correctly, including 6 of 119 Enrolled students. Different false positive counts account for the small macro F1 gap. This single run does not establish a reliable advantage for either strategy.

## Multi-dataset benchmark

[benchmark.py](../benchmark.py) runs the five-round loop for Student Dropout, Bank Marketing, Dry Bean and HTRU2. It uses the existing prepared files, local TabPFN v2 checkpoint and local Qwen3 1.7B through Ollama. Start Ollama as in the selection instructions. Install the dependencies in `requirements-baseline.txt`.

```bash
work/venv/bin/python -m unittest -v tests.test_benchmark tests.test_iterate tests.test_finetune tests.test_select_data
work/venv/bin/python benchmark.py
```

The default device is MPS. The reference run used Ollama 0.40.26 with Qwen3 1.7B model layer SHA-256 `3d0b790534fe4b79525fc3692950408dca41171676ed7e21db57af5c65ef6ab6`. Check the local model version when reproducing a run as the Ollama tag can change. Run one instance at a time. Rerun the same command after an interruption. The benchmark checks input and configuration fingerprints, skips finished dataset and seed pairs and continues an incomplete experiment from saved selections, training checkpoints and evaluations. A JSON marker is committed by an atomic rename after each stage. Keep the output tree together. If a protocol changes or an artifact is damaged, move the affected dataset directory aside before restarting it.

- Keep the prepared splits fixed. Compute one pretrained development and validation baseline per dataset. Every score uses four estimators, inference seed 42 and the same training context as controlled fine-tuning. The two larger datasets use the fixed 3,000-row stratified context. The selection tools can use their entire training pools.
- For each of seeds 42, 123 and 456, start three independent weight sequences from the same checkpoint. Use the seed for Python, NumPy, PyTorch and TabPFN training. Sampling uses the seed plus the zero-based round index. Keep the Qwen decoding settings fixed. Qwen sees its own development history within one seed. No validation results enter its prompt.
- Require at least two selected positions per class. A singleton prevents a stratified context/query split and can cause TabPFN to skip updates. For all strategies, retry an ineligible draw with the same tool quotas and deterministic retry seeds, up to 32 total draws. The decision records the retry seed when used. A skipped optimizer update still fails the fit.
- If the iterative agent proposes three infeasible plans, ask Qwen for up to two new proposals using its last priority, class balancing, nearest neighbours where available, and random sampling. Save rejected proposals alongside each successful plan. Stop if no valid allocation is found.
- Use five rounds, 256 training rows per round, ten AdamW steps per round and a fresh optimizer each round. Rotate execution order across seeds to share the first fit's startup cost. Only one strategy runs at a time. After each seed's five selections are final, score its 15 checkpoints on validation. The test split stays closed during checkpoint selection.
- Pick the highest validation macro F1 within each dataset, seed and strategy. Break exact ties by earliest round. Report the mean and sample standard deviation across the three selected checkpoints. Accuracy and class recalls come from those same checkpoints. Gain is the absolute difference from the pretrained validation macro F1. The overall score weights all four datasets equally.
- Sum training time across all five rounds per seed, including rounds after the chosen checkpoint. Count selection time separately. Record the maximum process RSS observed through training and the largest MPS driver allocation sampled at update boundaries. The three fits share a worker within a round, so RSS includes earlier activity in that worker. These memory readings overlap. Equal training budgets do not imply equal elapsed time.

Under `work/benchmark/<key>/`, `protocol.json` records the configuration and input hashes. The `baseline/` directory is shared across seeds. Each `seed_<seed>/` has the five-round directory structure, with selections, Qwen reasoning, weight checkpoints, predictions, resource readings and `comparison.json`. The combined `work/benchmark/summary.json` contains the per-seed winners, agent history, aggregate metrics and class recall statistics. Git ignores these files. Allow roughly 5 GiB for all 180 checkpoints plus local predictions and reports.

### Validation results on the M2 MacBook Air

Validation macro F1 is shown as mean ± sample standard deviation. The baseline uses fixed inference, so its score is shared across seeds.

| Dataset | Pretrained | Random | Rule-based | Qwen3 1.7B |
|---|---:|---:|---:|---:|
| Student Dropout | 0.45251 | 0.46010 ± 0.00092 | 0.46101 ± 0.00217 | 0.45388 ± 0.00658 |
| Bank Marketing | 0.58850 | 0.59017 ± 0.00000 | 0.59494 ± 0.00558 | 0.58629 ± 0.00533 |
| Dry Bean | 0.94398 | 0.94324 ± 0.00054 | 0.94210 ± 0.00032 | 0.94193 ± 0.00081 |
| HTRU2 | 0.94405 | 0.94509 ± 0.00116 | 0.94523 ± 0.00104 | 0.94467 ± 0.00072 |
| Equal-weight mean | 0.73226 | 0.73465 | 0.73582 | 0.73170 |

The rule led on Student Dropout, Bank Marketing and HTRU2. On Dry Bean the pretrained model led, followed by random selection. The rule’s 0.00117 lead over random in the four-dataset average is small. Choosing checkpoints on the reporting split makes these validation results optimistic. Three seeds on fixed splits cannot establish a general advantage.

Means below weight the 12 dataset and seed pairs equally. Times cover all five accepted rounds. Memory columns show the largest observed values across those runs.

| Strategy | F1 change | Accuracy | Fit (s) | Selection (s) | Peak RSS (MiB) | MPS driver (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| Random | +0.00239 | 85.54% | 21.60 | 0.005 | 803 | 1321 |
| Rule-based | +0.00356 | 85.51% | 23.18 | 0.011 | 781 | 1319 |
| Qwen | -0.00056 | 85.56% | 21.38 | 59.671 | 803 | 1321 |

Qwen targeted Dropout in 12 of 15 Student Dropout decisions and Enrolled in three. On Bank Marketing it repeated the same allocation in all 15 decisions. It targeted SIRA ten times and BARBUNYA five times on Dry Bean. On HTRU2 it always targeted class 1, using three different allocations.

**Recovery during this run.** On Dry Bean seed 123, a singleton class caused four skipped updates in round four. That partial fit was discarded. The coverage check above was added and verified against earlier selections. Two agent draws required retries, in rounds four and five. In round five the agent also had to revise an infeasible feature quota using the narrower menu. Timings exclude the discarded fit and the abandoned planning attempt. The final 180 checkpoints each have exactly ten updates.

## Final evaluation

Run [evaluate.py](../evaluate.py) only after the entire benchmark is complete. The evaluation requires the saved checkpoints and model weights. It runs without Ollama or a training loop.

```bash
work/venv/bin/python evaluate.py --device mps
```

1. Check the prepared inputs, local package versions and benchmark settings against each run's protocol. Verify the complete set of rounds, recompute the validation winners with the original tie rule and compare each selected model's parameters to the fingerprint saved at validation. Freeze all 36 winners and four baseline entries in `work/final/selection.json` before loading any test data.
2. Check test counts, columns and disjointness from all earlier splits. Use the original inference settings, including the identical labeled training context, and check both the context and parameter fingerprints again. The pretrained baseline is deterministic under this protocol and is evaluated once per dataset. Fitting the inference classifier only sets up the context.
3. Use the highest-probability class without threshold tuning. Compute precision, recall and F1 separately for each class, then take each metric's unweighted mean over classes. Undefined scores count as zero. Accuracy is the fraction of correct predictions. Each dataset mean uses the three validation-selected checkpoints for that strategy. For the overall comparison, average the four datasets within each seed, then report the mean and sample standard deviation over those three values. The baseline has no seed SD.
4. Keep labels, probabilities and per-class diagnostics in `work/final/`. On a repeat run, check the frozen manifest, split, context, model and prediction fingerprints before reusing a result. Evaluation stops if the manifest changes. Use separate working directories for separate studies.

By default, the three small tables go to `work/final/results/`. The reference run used `--output results` to publish the following files.

| File | Contents |
|---|---|
| [test.csv](../results/test.csv) | 40 evaluations with parameter fingerprints, selected rounds, validation F1 and test metrics. The baseline uses round zero and has no training seed. |
| [summary.csv](../results/summary.csv) | Per-dataset and equal-weight overall means, sample SDs and absolute macro F1 changes from pretrained. Blank baseline SDs mean a single measurement. |
| [rounds.csv](../results/rounds.csv) | 180 development and validation scores with selection and training time in seconds. No test learning curves are computed. |

The [figures](../scripts/plot_results.py) can be regenerated from these tables alone. Every fine-tuned model has the same training budget within a dataset and seed. Different planning costs, data reuse across rounds, and different amounts of development feedback make the methods unequal in total compute. Timings omit shared input checks, inference and report writing. The aggregate memory values in the validation section describe training only.
