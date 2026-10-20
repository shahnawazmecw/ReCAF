# ReCAF: reliability- and cost-aware evidential fusion for intrusion detection

Code for the paper "Reliability-aware evidential fusion of network, host and IoT telemetry for intrusion detection
under faulty and tampered sources". It reproduces every table and figure of the paper from the public TON_IoT data.

## 1. Setup

Python 3.12 on a CPU is enough (no GPU needed). About 16 GB of RAM is recommended.

```
pip install -r requirements.txt
```

## 2. Data

Download the **processed** TON_IoT data sets from https://research.unsw.edu.au/projects/toniot-datasets and unpack them
so that the following folders exist:

```
datasets/TON_IoT/Processed/Processed_datasets/Processed_Network_dataset/*.csv
datasets/TON_IoT/Processed/Processed_datasets/Processed_Windows_dataset/*.csv
datasets/TON_IoT/Processed/Processed_datasets/Processed_Linux_dataset/*.csv
datasets/TON_IoT/Processed/Processed_datasets/Processed_IoT_dataset/*.csv
```

All intermediate files are written to `work/ton/`.

## 3. Run order (from the `code/` folder)

| Step | Command | What it does |
|---|---|---|
| 1 | `python ton_timeline.py` | Checks that the four sources share one clock (Section 5.1). |
| 2 | `python build_windows.py` | Builds the 60-s window features and labels of every source. |
| 3 | `python exp_main.py <seed> 5` | Trains the per-source evidential detectors and the six re-implemented baselines, and evaluates them with the classic fusion rules on the 19 scenarios. Run for seeds 0–4. |
| 4 | `python exp_v3.py <seed> 5` | Tunes the ReCAF variants on the validation scenarios with the robust criterion and evaluates them on the test scenarios (files `*_v5_*`). Run for seeds 0–4. |
| 5 | `python exp_cost.py <seed> 5` | Cost-aware sequential acquisition and latency (Table 8, Fig. 4). |
| 6 | `python exp_extra.py <seed> 5` | Fault types not used for tuning (Table 9). |
| 7 | `python summarize_main.py 5 ReCAF_v2` | Mean ± std over seeds and paired Wilcoxon tests. |

Each run of step 3 takes about 1–1.5 h on a 12-core CPU; models are checkpointed after every source and every
baseline, so an interrupted run resumes where it stopped.

## 4. Paper tables and figures (from the `paper/` folder)

```
python results_tables.py      # Tables 4-9, Figures 2-4 and all numbers in Sections 6-8
python make_fig_arch.py       # Figure 1
python build_paper.py         # manuscript (.docx); needs Microsoft Office's MML2OMML.XSL for the equations
```

## 5. Files

| File | Content |
|---|---|
| `code/common.py` | Sources, classes, window labels, chronological split, temporal context. |
| `code/evidential.py` | Evidential detectors (EDL head on gradient-boosted tree log-probabilities). |
| `code/recaf.py` | ReCAF: input health, consensus trust with one-sided CUSUM, gated fusion, class-wise weights, sequential acquisition. |
| `code/paper_baselines.py` | Re-implementations of the six comparison papers (B1–B6). |
| `code/exp_recaf.py` | Classic fusion rules and fault injection (stuck, noise, replay). |

## License

MIT (see `LICENSE`). TON_IoT is subject to its own licence and citation requirements.
