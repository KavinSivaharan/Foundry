# Foundry dataset shortlist

**Steps 1–6 · Discovery, preparation, pretrained baseline, failure analysis, selection and controlled fine-tuning**

Start with **[UCI 697, student outcomes](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success)** at enrollment. Its 4,424 records have three outcomes, 18 usable mixed inputs and no repeated input vectors after exclusions. Even the smallest class has 794 examples. This gives Foundry a concrete question to investigate later. Can targeted selection help distinguish students who remain enrolled from those who drop out, while preserving performance on graduates?

All seven sources were downloaded without keys. The audit covered **61,730 labeled rows**. All seven datasets have been [prepared locally](#prepare-datasets). The first [pretrained baseline](#pretrained-baseline) run used Student Dropout. The rankings reflect data quality, likely scope for informative errors, domain coverage and compute needs. They do not estimate accuracy or gains.

## Ranked comparison

Raw and retained counts exclude the target. **N + C** counts numerical and categorical inputs in the prepared view. The imbalance ratio divides the largest class by the smallest. AP means average precision for the specified positive class.

| Rank | Task and source | Rows | Raw → retained | N + C | Classes | Ratio | Primary metric | Relative compute |
|---|---|---:|---:|---:|---:|---:|---|---|
| 1 | [Student outcomes · 697](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success) | 4,424 | 36 → 18 | 4 + 14 | 3 | 2.78 | Macro F1 | Low |
| 2 | [Bank Marketing · 222](https://archive.ics.uci.edu/dataset/222/bank+marketing) · bank.csv | 4,521 | 16 → 11 | 4 + 7 | 2 | 7.68 | AP | Low |
| 3 | [Dry Bean · 602](https://archive.ics.uci.edu/dataset/602/dry+bean+dataset) | 13,611 | 16 → 16 | 16 + 0 | 7 | 6.79 | Macro F1 | High |
| 4 | [HTRU2 · 372](https://archive.ics.uci.edu/dataset/372/htru2) | 17,898 | 8 → 8 | 8 + 0 | 2 | 9.92 | AP | Medium–high |
| 5 | [Spambase · 94](https://archive.ics.uci.edu/dataset/94/spambase) | 4,601 | 57 → 53 | 53 + 0 | 2 | 1.54 | AP | Medium |
| 6 | [Optical Digits · 80](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) | 5,620 | 64 → 62 | 62 + 0 | 10 | 1.03 | Accuracy | Medium |
| 7 | [Phishing Websites · 327](https://archive.ics.uci.edu/dataset/327/phishing+websites) | 11,055 | 30 → 25 | 0 + 25 | 2 | 1.26 | Macro F1 | High |

**Recommended final suite.** Use ranks 1–5 as the five core tasks, covering education, marketing, agriculture, astronomy and email. Include rank 6 as a balanced, writer-independent control for regressions. Include rank 7 as an all-categorical diagnostic and report it separately because repeated inputs dominate. If the MVP influences method design, identify it as development evidence and show the core comparison both with and without it. Keep results per dataset. A raw average of accuracy, AP and macro F1 would obscure the difference between their scales.

**What the metrics measure.** Macro F1 weights each class equally, including the smaller varieties and the Enrolled class. AP measures the order of positive cases without choosing a threshold and is useful when the positive class is scarce. Report its positive prevalence for context. Accuracy is interpretable for the near-uniform digits. For future comparisons, also report per-class recall and a common secondary measure such as log loss so aggregate gains cannot hide losses elsewhere.

## Verification results

The generated report at `work/inspection.json` contains class percentages, distinct values per column, the retained input names, source digests and all automatic flags. [The registry](datasets.yaml) contains the exact exclusions and expected counts. The script keeps all source rows. It measures both the original table and a view with the proposed columns removed.

| Task | Extra full rows, raw | Extra full rows, retained | Distinct retained inputs | Extra retained inputs | Conflicting groups / rows | Largest group |
|---|---:|---:|---:|---:|---:|---:|
| Students | 0 | 0 | 4,424 | 0 | 0 / 0 | 1 |
| Bank | 0 | 20 | 4,497 | 24 | 4 / 9 | 3 |
| Beans | 68 | 68 | 13,543 | 68 | 0 / 0 | 2 |
| HTRU2 | 0 | 0 | 17,898 | 0 | 0 / 0 | 1 |
| Spam | 391 | 424 | 4,173 | 428 | 4 / 11 | 80 |
| Digits | 0 | 0 | 5,620 | 0 | 0 / 0 | 1 |
| Websites | 5,206 | 6,965 | 3,976 | 7,079 | 114 / 1,203 | 67 |

- A **full row** includes its label. An **input** excludes it. Extra counts omit the first occurrence. A conflicting group has identical retained inputs and multiple labels. Distinct people or observations can legitimately share a profile. Keep those labels and group the records when splitting.
- **Missingness.** The CSV parser found zero target nulls and zero input nulls in every source, including checks for empty fields, standard NA tokens and question marks. Students and Bank have coded unknowns detailed below. Counts of label values match row totals. This establishes label availability, not independent verification of the original annotations.
- **IDs and direct answers.** No explicit record identifier was found. The name check flagged `google_index`, a binary status flag. Near-unique fields (at least 98% distinct) were 13 bean shape measurements and six HTRU2 statistics. Their definitions support keeping them. No column was a direct label copy, an exact single-column class lookup below the uniqueness cutoff, a unique monotone sequence or a numerical feature with completely disjoint class ranges. Row numbers must never become features. These screens cannot rule out combinations of proxies, common sources, near-duplicates or contamination of an existing checkpoint.
- **Type convention.** Use semantic types. Counts, scores, ranks and measurements are numerical. Nominal codes and binary flags are categorical even if stored as integers. The script validates numerical columns and records category cardinalities. Categories and exclusions come from the source documentation and the proposed prediction time.

## Dataset notes and citations

All seven UCI records list **[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)**. Each entry links the relevant UCI record, dataset DOI and download. Research use is free. When sharing or adapting data, preserve attribution and notices, link the source and license, describe changes, and impose no additional restrictions. The repository contains aggregate findings and code only. Treat sensitive attributes as research data and avoid attempts to identify individuals.

### 1. Predict Students' Dropout and Academic Success

[UCI 697](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success) · [Realinho et al., 2021](https://doi.org/10.24432/C5MC89) · [CSV](https://archive.ics.uci.edu/static/public/697/data.csv) · CC BY 4.0 · key `students`. The authors request citation of [Martins et al., 2021](https://doi.org/10.1007/978-3-030-72657-7_16).

**Question and labels.** Predict the student's status at the normal end of the course using information available at enrollment. The target `Target` contains Graduate 2,209 (49.93%), Dropout 1,421 (32.12%) and Enrolled 794 (17.95%). Enrolled is a recorded outcome. Merging it with dropout would change the question.

**Inputs and risks.** From 19 numerical and 17 categorical inputs, exclude all 12 first- and second-semester measures. Also exclude debtor, fee and scholarship status and the three macroeconomic fields because their precise availability at enrollment is uncertain. Retain application order as an ordered number, prior and admission grades, age and 14 categories. Course codes are nominal. The [UCI codebook](https://archive.ics.uci.edu/api/dataset?id=697) identifies qualification code 34 as unknown (mother 130, father 112) and occupation code 99 as blank (mother 17, father 19). These 278 cells affect 148 rows. Keep each as an explicit category.

**Split and value.** Stratify by all three outcomes within this institution. Audit by course and examine sensitive attributes for uneven errors. There is no reliable calendar cohort or person key, so a split cannot prove performance at another institution or in a future year. Low relative cost and 794 cases in the smallest class make macro F1 and class-level errors informative for the MVP.

### 2. Bank Marketing

[UCI 222](https://archive.ics.uci.edu/dataset/222/bank+marketing) · [Moro, Rita and Cortez, 2014](https://doi.org/10.24432/C5K306) · [ZIP](https://archive.ics.uci.edu/static/public/222/bank+marketing.zip) · CC BY 4.0 · key `bank`. Read `bank.zip` inside the archive, then semicolon-delimited `bank.csv`. Its notes request [Moro, Laureano and Cortez, 2011](https://hdl.handle.net/1822/14838).

**Question and labels.** Predict term-deposit subscription before the current marketing campaign. The official smaller sample contains `y` values no 4,000 (88.48%) and yes 521 (11.52%). Use AP for yes. The 45,211-row full file overlaps this sample and must never serve as independent evaluation data.

**Inputs and risks.** Start with seven numerical and nine categorical columns. Remove `duration` because it becomes known after the call. Remove `contact`, `day`, `month` and `campaign` to avoid using the current campaign's realized contact details. Keep the previous campaign outcome. Literal `unknown` occurs in job 38, education 187, contact 1,324 and poutcome 3,705 times. The last coincides exactly with `pdays = -1`, a no-previous-contact code. Preserve these meanings.

**Split and value.** Stratify by subscription, grouping on all 11 retained inputs. Repeated profiles include four conflicting groups. No client ID or complete timestamp is available, so separate customers or future campaigns cannot be guaranteed. This small mixed table tests minority ranking cheaply. The 10% test partition has only 52 positives, so small changes need uncertainty estimates.

### 3. Dry Bean

[UCI 602](https://archive.ics.uci.edu/dataset/602/dry+bean+dataset) · [Dataset DOI](https://doi.org/10.24432/C50S4B) · [CSV](https://archive.ics.uci.edu/static/public/602/data.csv) · CC BY 4.0 · key `beans`. Credit [Köklü and Özkan, 2020](https://doi.org/10.1016/j.compag.2020.105507) as requested in the archive.

**Question and labels.** Identify a registered bean variety from 16 numerical measurements of a grain. `Class` counts are DERMASON 3,546, SIRA 2,636, SEKER 2,027, HOROZ 1,928, CALI 1,630, BARBUNYA 1,322 and BOMBAY 522. BOMBAY has only 3.84% of records. There are no categorical inputs or nulls.

**Split and value.** The file has exactly seven contiguous class runs. Shuffle and stratify by variety while keeping identical shapes together. The 68 repeated records agree on labels. Some ratios derive from other dimensions, which creates redundancy. No batch or farm key is supplied. Macro F1 exposes confusion between small and large classes. Seven classes and 13,611 rows put this toward the expensive end of the shortlist.

### 4. HTRU2

[UCI 372](https://archive.ics.uci.edu/dataset/372/htru2) · [Lyon, 2015](https://doi.org/10.24432/C5DK6R) · [CSV](https://archive.ics.uci.edu/static/public/372/data.csv) · CC BY 4.0 · key `htru2`. Also cite [Lyon et al., 2016](https://doi.org/10.1093/mnras/stw656) and the [original deposit](https://doi.org/10.6084/m9.figshare.3080389.v1).

**Question and labels.** Rank human-reviewed radio candidates by likelihood of being pulsars. The target `class` has 16,259 negatives (0, 90.84%) and 1,639 positives (1, 9.16%). All eight inputs are numerical pulse-profile or dispersion-curve statistics. There are no nulls or repeated inputs.

**Split and value.** Stratify by class. Source, pointing and sky coordinates are absent, so distinct rows might share an astronomical source. Claims should stay within this survey. Use AP for 1. This is the strongest class imbalance in the suite with enough positives for useful error analysis. The long context increases cost even though the table is narrow.

### 5. Spambase

[UCI 94](https://archive.ics.uci.edu/dataset/94/spambase) · [Hopkins et al., 1999](https://doi.org/10.24432/C53G6X) · [CSV](https://archive.ics.uci.edu/static/public/94/data.csv) · CC BY 4.0 · key `spam`.

**Question and labels.** Detect unsolicited email using word frequencies, character frequencies and capitalization. `Class` is 0 for 2,788 non-spam messages (60.60%) and 1 for 1,813 spam messages (39.40%). Use AP for 1. All 57 raw inputs are numerical with zero nulls.

**Split and value.** UCI identifies personal vocabulary in the non-spam collection. Exclude the `word_freq_` fields for `george`, `650`, `hp` and `hpl` to reduce recipient and employer cues. Source bias can persist. There are only two contiguous class runs. Shuffle and stratify while grouping on all 53 retained inputs. Sender and thread isolation are unavailable. A profile can recur 80 times, so examine equal-profile weighting as a sensitivity check. Moderate width and repeated patterns make this a useful test of whether gains generalize beyond common messages.

### 6. Optical Recognition of Handwritten Digits

[UCI 80](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) · [Alpaydin and Kaynak, 1998](https://doi.org/10.24432/C50P49) · [ZIP](https://archive.ics.uci.edu/static/public/80/optical+recognition+of+handwritten+digits.zip) · CC BY 4.0 · key `digits`.

**Question and labels.** Predict the digit using 64 numerical block counts, with no raw image handling. The final column is `class` using [UCI's CSV headers](https://archive.ics.uci.edu/static/public/80/data.csv). Counts for digits 0 through 9 in order are 554, 571, 557, 572, 568, 558, 558, 566, 554 and 562. No nulls or repeated vectors were found. Drop the two constant columns `Attribute1` and `Attribute40`.

**Split and value.** Keep all 1,797 rows of `optdigits.tes` for the outer test with 13 different writers. Use only the 3,823 rows of `optdigits.tra` from 30 writers for stratified development partitions. No retained vector spans the files. Inner partitions cannot guarantee writer isolation. Use accuracy for this balanced control. Gains may be hard to detect, but deterioration on unseen writers is informative. Width and ten classes imply moderate relative cost.

### 7. Phishing Websites

[UCI 327](https://archive.ics.uci.edu/dataset/327/phishing+websites) · [Mohammad and McCluskey, 2012](https://doi.org/10.24432/C51W2X) · [CSV](https://archive.ics.uci.edu/static/public/327/data.csv) · [Feature definitions in UCI archive](https://archive.ics.uci.edu/static/public/327/phishing+websites.zip) · CC BY 4.0 · key `websites`.

**Question and labels.** Distinguish archived phishing and legitimate sites. The target `result` has −1 for 4,898 rows (44.31%) and +1 for 6,157 (55.69%). The archive declares these codes but does not explicitly assign their meanings in the ARFF header. Retain both codes and use symmetric macro F1. Published accounts disagree on polarity ([one mapping](https://inass.org/wp-content/uploads/2026/05/2026083133-3.pdf#page=4), [opposite counts](https://eudl.eu/pdf/10.1007/978-3-030-00557-3_46#page=3)). Avoid class-specific claims until confirmed.

**Inputs and risks.** All 30 columns are coded categories, 22 binary and eight ternary, without nulls. Zero is a valid code where present. The feature notes reference threat reports that can overlap with labeling sources. Remove `statistical_report`, `google_index`, `page_rank`, `web_traffic` and `links_pointing_to_page` because their collection time and independence are uncertain. Remaining signals are historical snapshots.

**Split and value.** Group on the 25 retained codes and stratify by label. The 3,976 distinct profiles include 114 groups with conflicting labels. Keep the conflicts and report an equal-profile sensitivity check. Domain and time separation cannot be verified. This is a high-cost diagnostic for repeated categorical patterns. A change in the mix of common profiles could otherwise masquerade as improvement.

## TabPFN 3.5 compatibility review

**Scope.** The review targets the downloadable **TabPFN-3.5** checkpoint in [Python package 10.5.0](https://pypi.org/project/tabpfn/10.5.0/). I inspected the published package source and matching GitHub release. [Prior Labs lists TabPFN-4 as its hosted default](https://docs.priorlabs.ai/models) and 3.5 for local weights. The latter is relevant to an experiment that updates weights.

| Check | Evidence and consequence |
|---|---|
| Model envelope | The [model table](https://docs.priorlabs.ai/models) gives 1,000,000 training rows, 20,000 columns, a recommendation of at most 6,000 columns and native support through 160 classes. Row and column maxima trade off. The seven views span 4,424–17,898 rows, 8–62 retained columns and 2–10 classes. All fit these dimensions. |
| Fine-tuning behavior | The [classifier wrapper](https://github.com/PriorLabs/TabPFN/blob/v10.5.0/src/tabpfn/finetuning/finetuned_classifier.py#L142-L174) defaults to CUDA, 30 epochs, 2 training estimators, 10% internal validation, a 20% query fraction and 50,000 context-plus-query rows. The [training loop](https://github.com/PriorLabs/TabPFN/blob/v10.5.0/src/tabpfn/finetuning/finetuned_base.py#L968-L984) clips that chunk size to the available training rows. A chunk size is a configurable memory and computation choice. It does not certify how large a training job fits on a device. |
| Class coverage | The [implementation](https://github.com/PriorLabs/TabPFN/blob/v10.5.0/src/tabpfn/finetuning/finetuned_classifier.py#L238-L260) skips a batch when a query label is absent from its context. Targeted selection can create this problem even when the entire dataset is well populated. Check coverage and count actual updates in any later comparison. |
| Features and labels | None of these tables requires free-text or datetime expansion, which the [fine-tuning guide](https://docs.priorlabs.ai/capabilities/fine-tuning) excludes. Treat coded categories explicitly. The wrapper passes extra classifier arguments through to the estimator. The [preprocessing code](https://github.com/PriorLabs/TabPFN/blob/v10.5.0/src/tabpfn/finetuning/data_util.py) carries categorical indices. Keep the column order fixed and derive any learned mapping from training data only. Preserve the original target mapping if using contiguous class indices. |
| Selection metrics | The [wrapper's validation options](https://github.com/PriorLabs/TabPFN/blob/v10.5.0/src/tabpfn/finetuning/finetuned_classifier.py#L309-L338) are ROC AUC and log loss. AP, accuracy and macro F1 above are proposed external endpoints. Use a common internal criterion such as log loss for both methods, and supply explicit group-safe validation data. |
| Hardware | The [guide](https://docs.priorlabs.ai/capabilities/fine-tuning) strongly recommends a GPU. The [official example](https://github.com/PriorLabs/TabPFN/blob/v10.5.0/examples/finetune_classifier.py) recommends 80 GB CUDA VRAM for its 100k-example workload. It establishes no minimum for these smaller tables. Compute ratings in this report use relative row count, width and class count at comparable settings. They are unmeasured. The 8 GB M2 Mac ran discovery successfully. Full fine-tuning on it remains unverified. |
| Access | The dataset URLs require no keys. Local model weights have a separate sign-in and license acceptance process. The [weight license](https://huggingface.co/Prior-Labs/tabpfn_3_5/blob/main/LICENSE) covers non-commercial, non-production use and fine-tuned derivatives. Check eligibility, output-use restrictions and redistribution terms before any future work. The license restricts using outputs to train a competing model. No model account, acceptance or weights were needed here. |

## Prepare datasets

From the repository root, use Python 3.12 and the existing dependencies. Run the first two commands only when setting up the environment.

```bash
python3.12 -m venv work/venv
work/venv/bin/python -m pip install -r requirements.txt
work/venv/bin/python prepare_datasets.py students
work/venv/bin/python prepare_datasets.py
work/venv/bin/python -m unittest -v test_prepare_datasets
```

[prepare_datasets.py](prepare_datasets.py) accepts one or more registry keys and defaults to all seven. It reuses the inspection script's checksum-verified downloads in `work/cache/`. Add `--offline` to require cached files. The integration test uses that cache and downloads any missing sources.

The script removes the target and excluded columns before identifying identical inputs. Each group stays together, including rows with conflicting labels. Seed 42 shuffles groups of equal size. Larger groups go first. For each group the script favors the split furthest below its expected counts for the labels in that group. It rounds split sizes by largest remainder, shuffles the assigned rows and checks complete coverage, class presence and input isolation. Grouping cannot prove that different profiles belong to different individuals.

| Registry key | Train (60%) | Development (15%) | Validation (15%) | Test (10%) |
|---|---:|---:|---:|---:|
| students | 2,654 | 664 | 664 | 442 |
| bank | 2,713 | 678 | 678 | 452 |
| beans | 8,166 | 2,042 | 2,042 | 1,361 |
| htru2 | 10,739 | 2,685 | 2,684 | 1,790 |
| spam | 2,761 | 690 | 690 | 460 |
| digits (official test) | 2,549 | 637 | 637 | 1,797 |
| websites | 6,633 | 1,658 | 1,658 | 1,106 |

**Optical Digits is the exception.** All 1,797 rows in `optdigits.tes` stay in their original order as a writer-independent test set (31.98% of all rows). Only the 3,823 rows in `optdigits.tra` are stratified in the relative proportions 60:15:15.

Each dataset has a Git-ignored directory at `work/prepared/<key>/`. Each of `train/`, `development/`, `validation/` and `test/` contains an `X.csv` of retained inputs and a matching single-column `y.csv` of original labels in the same row order. The dataset's `metadata.json` lists numerical and categorical names, the target, source digest, seed, row counts and label distributions. Numeric category codes keep their original values. No scaling, imputation or encoding is applied.

Use training rows for fitting, development rows for failure analysis and validation rows for independent selection. Reserve test rows for the final comparison. The [integration tests](test_prepare_datasets.py) reload every saved split to check input and label alignment, exclusions, class proportions, repeated profiles and the published test boundary.

For a later budget-matched comparison, keep the starting checkpoint, partitions, context lengths, preprocessing and evaluation opportunities common across methods. Record the cost of failure discovery, curation, validation and any agent calls alongside actual optimizer updates. Count rejected or skipped work. Comparing only epoch counts can hide extra computation. Preserve an untouched reference to detect a strategy that merely loses less accuracy.

## Pretrained baseline

**Built with PriorLabs-TabPFN.** For local inference on an 8 GB M2, [baseline.py](baseline.py) uses the compact [TabPFN v2 base classifier](https://huggingface.co/Prior-Labs/TabPFN-v2-clf) under the [Prior Labs License](https://huggingface.co/Prior-Labs/TabPFN-v2-clf/blob/main/LICENSE.txt). The separate 3.5 review above concerns future work. Compare any later adaptation against a baseline from the same starting checkpoint.

With the Step 2 files already present, run from the repository root. Use the Python 3.12 environment created above.

```bash
work/venv/bin/python -m pip install -r requirements-baseline.txt
work/venv/bin/python -m unittest -v test_baseline
work/venv/bin/python baseline.py students --smoke
work/venv/bin/python baseline.py students
```

Replace `students` with a prepared registry key. The first run fetches the pinned 29 MB checkpoint into `work/models/` and checks its SHA-256. The smoke run uses a stratified sample of up to 256 training rows and the first 32 development rows. The full run uses every training row as labeled context. TabPFN's `fit` sets up preprocessing and context without updating weights. The script uses seed 42, four estimators, one preprocessing worker and memory-saving inference. Automatic device selection prefers CUDA, then Apple MPS, then CPU. Override with `--device` if needed.

The script reads categorical positions from the prepared schema. It computes class probabilities before reading development labels. Validation and test files stay closed. Only Student Dropout has been run. HTRU2 exceeds the [v2 training size recommendation](https://docs.priorlabs.ai/models) of 10,000 rows. For such inputs the script warns and requests full context, which can require more memory than this Mac has.

Each run writes to `work/baseline/<key>/smoke/` or `work/baseline/<key>/development/` under Git's existing ignore rule. Rerunning the same mode replaces its local results.

- `predictions.csv` records the zero-based development row, actual and predicted labels, confidence (the largest class probability) and the probability for every class. Confidence is a model score without a calibration guarantee.
- `metrics.json` records the setup, accuracy, macro precision, macro recall, macro F1 and per-class precision, recall, F1 and support. Each macro metric averages the corresponding class scores equally. Undefined scores count as zero.

## Automated failure analysis

Run [failure_analysis.py](failure_analysis.py) from the repository root after saving a full development baseline for the selected registry key. It uses the existing pandas and PyYAML dependencies. The unit tests use synthetic data.

```bash
work/venv/bin/python -m unittest -v test_failure_analysis
work/venv/bin/python failure_analysis.py students
```

The script matches each prediction to the prepared development features by zero-based `development_index`. It checks row coverage, actual labels, feature names and class scores before writing `work/baseline/<key>/development/failure_report.json` beside the predictions. It reads only the prepared schema, development files, registry and saved predictions. No model is loaded. The report stays local and is replaced on each run.

The report includes every error in descending confidence order. Its `rules` field records the descriptive cutoffs used in the terminal summary.

- A class is flagged when its F1 falls below the unweighted mean of class F1 scores. A confusion direction (actual → predicted) is frequent if it occurs at least five times and accounts for at least 10% of all errors. A prediction is high confidence at 80% or above.
- Within each **true class**, compare correct and missed rows. For numerical features the report gives counts, means and quartiles. The mean gap is the missed mean minus the correct mean, divided by the standard deviation across that class. For each categorical value the report gives counts, shares and the missed share minus the correct share. Undefined comparisons are `null`.
- The summary skips feature comparisons if either group has fewer than 10 rows and omits category values with fewer than 10 combined observations in that class. The JSON retains these entries with `small_comparison` and `small_level` flags. These differences describe associations and can reflect small samples or correlated inputs.

## Compare training data selection strategies

[select_data.py](select_data.py) builds three equal-size subsets from the same training pool. Supply any registry key with a complete development failure report. The script checks the report against saved predictions and development features. Development examples can guide a search, but the output always comes from zero-based training positions. No TabPFN inference or weight updates occur.

Use the Step 2 Python environment with `requirements.txt` installed. Start [Ollama](https://ollama.com/) locally. For a local-only server, run `OLLAMA_NO_CLOUD=1 ollama serve` in a separate terminal. Pull [Qwen3 1.7B](https://ollama.com/library/qwen3:1.7b) once. Selection then runs on the Mac without internet access or an API key. The unit tests use synthetic fixtures and a simulated Ollama response.

```bash
ollama pull qwen3:1.7b
work/venv/bin/python -m unittest -v test_select_data
work/venv/bin/python select_data.py students --size 256
```

The default budget is 256 training rows per strategy. Each starts with seed 42, samples without replacement, then shuffles the result. Different strategies can select the same row.

| Strategy | Allocation |
|---|---|
| Random | Draw uniformly from the full training pool. |
| Rule-based | Reserve half, rounded down, for classes with F1 below macro F1. Divide that quota equally, breaking ties in report order and capping each share at its available count. Draw the rest uniformly from unused rows. Without a weak class, sample everything randomly. |
| Agent-driven | Qwen chooses a verified failure pattern, gives a rationale and assigns relative weights to distinct tool calls. Convert the weights to whole rows by largest remainder, with ties in call order. |

Qwen receives aggregate class and confusion statistics, supported feature contrasts and an action menu through the loopback-only [Ollama chat endpoint](https://docs.ollama.com/api/chat). Thinking is disabled, context is limited to 3,072 tokens and `keep_alive` is zero to unload after each response. Python checks the [structured JSON](https://docs.ollama.com/capabilities/structured-outputs), priority, weights, targeted action, available rows and final size. An infeasible plan gets up to two revisions. A failed run stops before replacing any subsets. Treat the model's written explanation as a hypothesis. Its factual claims may need checking against the report.

[The four tools](selection_tools.py) operate on unused training rows in the requested order.

- **Nearest neighbour** ranks rows of the requested class by distance to the closest missed development example of that true class. Every categorical mismatch contributes one. Each numerical difference is divided by the training range and capped at one. Constant numerical features are skipped. Training order breaks ties after rounding distances to 12 decimal places.
- **Class balancing** draws uniformly from the specified class.
- **Feature filtering** draws from a class under a specified condition. For sufficiently large comparisons, offer the largest absolute standardized mean gap with differing medians and the largest positive categorical share gap among supported levels. Numeric cutoffs use the missed median on the side of the shift.
- **Random sampling** draws uniformly across all remaining classes.

Under `work/curated/<key>/`, each of `random/`, `rule_based/` and `agent_driven/` contains aligned `X.csv`, `y.csv` and `provenance.csv` files. Provenance identifies the training position and action for every row. The agent folder also contains `agent_decisions.json` with the evidence, model settings, rejected plans, chosen priority, explanation, weights and quotas.

`comparison.json` records class counts, pairwise overlap and elapsed seconds. Timings cover planning, selection and row checks, including model loading and generation for the agent. They exclude shared input checks, model download and file writes. Rerunning replaces these local results. Equal row counts control sample size, while selection costs vary. Step 5 alone cannot establish a performance gain.

## Controlled TabPFN v2 fine-tuning

[finetune.py](finetune.py) uses the Python environment from Step 3, the local SHA-256-verified v2 classifier checkpoint, and the three 256-row subsets from Step 5. The updated Qwen prompt aims to maximize macro F1 across all classes while limiting regressions. Rerun selection with the updated prompt before the experiment if the existing subsets came from the previous version. No Ollama process is needed during training.

```bash
work/venv/bin/python -m unittest -v test_finetune
work/venv/bin/python finetune.py students --smoke
work/venv/bin/python finetune.py students
```

The smoke run uses 64 stratified rows from the random subset, takes one optimizer step and reloads the checkpoint without opening validation. It saves separately under `work/finetuning/<key>/smoke/`. A full run uses the original pretrained checkpoint for each strategy. The script checks all training positions, features and labels against the prepared training split. Subsets must contain all classes. Each fit and evaluation runs sequentially in a fresh process. The default device is Apple MPS. Use `--device cpu` or `--device cuda` on other hardware.

**Training protocol.** The [Prior Labs fine-tuning classifier](https://docs.priorlabs.ai/capabilities/fine-tuning) uses gradient descent on the v2 transformer. Each epoch uses one estimator and all 256 selected rows, repartitioned into 192 labeled context rows and 64 query rows for cross-entropy loss. Each run uses seed 42, ten AdamW updates, learning rate 0.00001, weight decay 0.01, gradient clipping at 1.0 and activation checkpointing. There is no internal validation split, early stopping, learning-rate schedule or checkpoint selection. A skipped update, non-finite loss, missing gradient or unchanged weights prevents a successful comparison.

**Evaluation protocol.** After all three fits finish, reload each checkpoint and the original baseline using the same four-estimator classifier. All four receive the same labeled context in the same order. Use the full prepared training split up to 3,000 rows, then a common seed-42 stratified sample for larger datasets. Evaluate once on the full validation split. The runner checks parameter, context and validation fingerprints. Macro precision and macro F1 give each class equal weight. The test split remains untouched.

Under `work/finetuning/<key>/full/`, each strategy folder contains `tabpfn-v2.ckpt` and `training.json` with training indices, losses, parameter changes, elapsed fit time and memory. Training time covers the trainer's fit through device synchronization. Peak RSS is the worker process's resident high-water mark through fit. The MPS figure is the largest driver allocation observed at optimizer step boundaries. These measures overlap on unified memory hardware. Each model folder, including `baseline/`, contains `validation.json` and `validation_predictions.csv`. The combined `comparison.json` summarizes the run. Rerunning replaces local outputs.

**Student Dropout pilot.** Qwen and the rule selected the same 256 training positions in the same order. Their independent runs produced identical final weights and validation predictions. This single-seed comparison has two distinct curated subsets and cannot distinguish agent selection from the rule on this dataset.

## Five rounds of autonomous fine-tuning

[iterate.py](iterate.py) starts from the original local TabPFN v2 checkpoint and the prepared training and development data. Start local Ollama with Qwen3 1.7B installed as in Step 5. Use the Step 6 environment. No new dependencies or API keys are required.

```bash
work/venv/bin/python -m unittest -v test_iterate test_finetune test_select_data
work/venv/bin/python iterate.py students
```

Replace `students` with a prepared registry key. MPS is the default. The runner uses a single worker for one round at a time and releases it before the next Qwen request. Each round follows the same protocol.

1. Generate a new selection for each strategy using the same sampling seed for all strategies in a round. The seeds advance from 42 to 46. Each selection contains 256 distinct training positions. Rows can recur across rounds or strategies. Random sampling ignores the scores. The rule updates its below-average class list from its own latest development report.
2. Qwen receives its own development failure summary and a history of tool allocations, macro F1 and class F1 starting with the pretrained baseline. The context limit is 3,072 tokens for up to four classes and 6,144 for larger class menus. The prompt flags classes below macro F1 for two consecutive measurements and F1 decreases since the last measurement. Qwen chooses the priority, tools and weights. Python verifies the actions, quotas, class coverage and training provenance. Treat the free-text rationale as a model output that can contain errors.
3. Train sequentially with the Step 6 settings. All three start from the same pretrained weights in round one. Later rounds load the last checkpoint from the same strategy. AdamW starts fresh every round. Each strategy gets ten gradient updates per round and 50 in total, with training seed 42. Planning time varies by strategy.
4. Evaluate every new checkpoint on the full development split using the same labeled training context. Regenerate the failure report from these predictions for the next selection. Check the weight fingerprints, training budgets, context and evaluation rows.

After all five rounds finish, evaluate the baseline and 15 frozen checkpoints on validation. Choose the highest validation macro F1 per strategy, breaking exact ties in favor of the earlier round. Qwen never receives validation scores. The test split stays closed. A best-of-five validation score is a checkpoint selection result and can overestimate performance on new data.

The Git-ignored directory `work/iterative/<key>/` contains the baseline, `development_history.json` and the final `comparison.json` with scores and best checkpoint paths. Each `round_<number>/<strategy>/` holds the selected data and provenance, `decisions.json`, `training.json`, `tabpfn-v2.ckpt`, development and validation predictions and metrics, and the development failure report. Rerunning replaces the local results for that dataset.

### Student Dropout results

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

[benchmark.py](benchmark.py) runs the Step 7 loop for Student Dropout, Bank Marketing, Dry Bean and HTRU2. It uses the existing prepared files, local TabPFN v2 checkpoint and local Qwen3 1.7B through Ollama. Start Ollama as in Step 5. Use the Step 6 Python environment.

```bash
work/venv/bin/python -m unittest -v test_benchmark test_iterate test_finetune test_select_data
work/venv/bin/python benchmark.py
```

The default device is MPS. Run one instance at a time. Rerun the same command after an interruption. The benchmark checks input and configuration fingerprints, skips finished dataset and seed pairs and continues an incomplete experiment from saved selections, training checkpoints and evaluations. A JSON marker is committed by an atomic rename after each stage. Keep the output tree together. If a protocol changes or an artifact is damaged, move the affected dataset directory aside before restarting it.

- Keep the prepared splits fixed. Compute one pretrained development and validation baseline per dataset. Every score uses four estimators, inference seed 42 and the same training context as Step 6. The two larger datasets use the fixed 3,000-row stratified context. The selection tools can use their entire training pools.
- For each of seeds 42, 123 and 456, start three independent weight sequences from the same checkpoint. Use the seed for Python, NumPy, PyTorch and TabPFN training. Sampling uses the seed plus the zero-based round index. Keep the Qwen decoding settings fixed. Qwen sees its own development history within one seed. No validation results enter its prompt.
- Require at least two selected positions per class. A singleton prevents a stratified context/query split and can cause TabPFN to skip updates. For all strategies, retry an ineligible draw with the same tool quotas and deterministic retry seeds, up to 32 total draws. The decision records the retry seed when used. A skipped optimizer update still fails the fit.
- If the iterative agent proposes three infeasible plans, ask Qwen for up to two new proposals using its last priority, class balancing, nearest neighbours where available, and random sampling. Save rejected proposals alongside each successful plan. Stop if no valid allocation is found.
- Use five rounds, 256 training rows per round, ten AdamW steps per round and a fresh optimizer each round. Rotate execution order across seeds to share the first fit's startup cost. Only one strategy runs at a time. After each seed's five selections are final, score its 15 checkpoints on validation. The test split stays closed.
- Pick the highest validation macro F1 within each dataset, seed and strategy. Break exact ties by earliest round. Report the mean and sample standard deviation across the three selected checkpoints. Accuracy and class recalls come from those same checkpoints. Gain is the absolute difference from the pretrained validation macro F1. The overall score weights all four datasets equally.
- Sum training time across all five rounds per seed, including rounds after the chosen checkpoint. Count selection time separately. Record the maximum process RSS observed through training and the largest MPS driver allocation sampled at update boundaries. The three fits share a worker within a round, so RSS includes earlier activity in that worker. These memory readings overlap. Equal training budgets do not imply equal elapsed time.

Under `work/benchmark/<key>/`, `protocol.json` records the configuration and input hashes. The `baseline/` directory is shared across seeds. Each `seed_<seed>/` has the Step 7 directory structure, with selections, Qwen reasoning, weight checkpoints, predictions, resource readings and `comparison.json`. The combined `work/benchmark/summary.json` contains the per-seed winners, agent history, aggregate metrics and class recall statistics. Git ignores these files. Allow roughly 5 GiB for all 180 checkpoints plus local predictions and reports.

### Results on the M2 MacBook Air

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

## Reproduce discovery

Use Python 3.12. Run the following from a fresh copy of this folder. The commands write downloads and reports under `work/`, which Git ignores.

```bash
python3.12 -m venv work/venv
work/venv/bin/python -m pip install -r requirements.txt
work/venv/bin/python inspect_datasets.py --cache work/cache --output work/inspection.json
work/venv/bin/python inspect_datasets.py --offline --cache work/cache --output work/recheck.json
```

Append one or more keys such as `students bank` to inspect a subset. The script reads the registry beside it unless given `--registry`. Each `source` is an HTTPS GET with a SHA-256 digest. ZIP members are read in memory. A changed download, incomplete target or changed expected measurement fails the run without replacing the report. A cache miss with `--offline` also fails. For a fresh download, specify an empty cache directory.

The registry's `categorical` list applies to the original predictors. Remove `exclude` to obtain the prepared view. Other predictors count as numerical. `special_values` describes coded unknowns or structural categories, with no automatic imputation. Each `verified` block records source and retained dimensions, missingness, duplicate statistics and an envelope check. Label keys are strings, preserving case and signs.

**Cross-checks.** The digits archive concatenated in train/test order exactly matched the UCI CSV. Spambase, HTRU2 and the website CSV also matched the corresponding source-file values. The student and bean exports showed minor numeric precision differences across formats. The pinned CSV is authoritative for these counts. Original student semester grades, where the differences occurred, are excluded from the enrollment view. The maximum absolute numerical discrepancies were below 0.000000005 for Students and 0.00000005 for Dry Bean. Both sets of labels matched exactly. An independent check with Python’s CSV reader reproduced every label count and both duplicate tables across all seven sources. A cached offline rerun produced a byte-identical JSON report. No row-level data is redistributed.
