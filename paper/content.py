"""Manuscript text. Blocks: ('title'|'h1'|'h2'|'p'|'eq'|'fig'|'table'|'pending'|'list', ...).
Citations: {key} or {key1,key2} (see refs.py); numbered in order of first appearance.
Sections 6-8 are filled once the 5-seed results are final (results_tables.py)."""

import results_text as _R

TITLE = ('Reliability-aware evidential fusion of network, host and IoT telemetry for intrusion detection '
         'under faulty and tampered sources')
AUTHORS = '[Author names and affiliations]'

ABSTRACT = (
    'Intrusion detection in IoT deployments increasingly fuses network flows, host logs and device readings. '
    'Fusion raises detection accuracy, but it also lets a '
    'single stuck, noisy or deliberately replayed source corrupt the decision, and existing detectors give no signal '
    'that this is happening. We propose ReCAF, a reliability- and cost-aware evidential fusion framework. Each source '
    'is modelled by an evidential detector that outputs Dirichlet evidence and an uncertainty. A consensus '
    'trust layer compares every source with the leave-one-out opinion of the others, accumulates sustained '
    'disagreement with a one-sided CUSUM statistic, combines it with input-health checks, and gates a source out of '
    'the fusion while the alarm lasts; class-wise source weights are learned with random source drop-out. The same '
    'statistics yield per-source fault flags, and a sequential acquisition rule queries costly sources only while the '
    'fused uncertainty is high. We evaluate ReCAF on time-aligned network, Windows, Linux and IoT telemetry of '
    'TON_IoT with a chronological split, 19 fault and tampering scenarios and six recent intrusion detectors '
    're-implemented as baselines. ' + _R.ABSTRACT_RESULTS)

KEYWORDS = ['Information fusion', 'Intrusion detection', 'Evidential deep learning', 'Sensor faults',
            'Data tampering', 'Internet of Things']

HIGHLIGHTS = [
    'Evidential fusion of network, Windows, Linux and IoT telemetry detects intrusions',
    'CUSUM consensus trust gates stuck, noisy or replayed sources out of the fusion',
    'Per-source fault flags separate a broken or tampered sensor from an attack',
    'Six recent IDS re-implemented and compared on 19 fault and tampering scenarios',
    'Validation-only tuning with a robust (mean + worst-case) selection criterion',
]

BLOCKS = [
    # ------------------------------------------------------------------ 1
    ('h1', '1. Introduction'),
    ('p', 'Intrusion detection systems (IDS) for the Internet of Things (IoT) and cyber–physical systems (CPS) have '
          'moved from single-stream classifiers of network flows towards systems that observe a deployment from '
          'several vantage points at once {abshari2026,ahmad2026}. A typical edge site produces network flow records, '
          'Windows and Linux host telemetry (process, memory and disk counters, event logs) and readings from IoT '
          'and industrial IoT (IIoT) devices. These sources see different parts of an attack: a port scan is obvious '
          'in the flow records but nearly invisible to a host, whereas a password or backdoor attack leaves traces in '
          'host counters long before the traffic looks abnormal. Combining the sources is an information '
          'fusion problem, and the recent literature reports that multi-view or multi-source models detect more '
          'attacks than any single view {gao2026,anusha2026,zhang2026}.'),
    ('p', 'Fusion also introduces a dependency that single-source detectors do not have: the fused decision is only '
          'as trustworthy as the sources feeding it. In operational IoT deployments sources fail routinely. A sensor '
          'or log shipper can freeze and keep reporting its last value, a counter can become noisy after a firmware '
          'update, and an attacker who controls a device or a collector can replay recorded benign telemetry to mask '
          'an attack in progress {shao2025,chen2026,tightiz2026}. A fusion rule that trusts every source equally '
          'turns such a failure into a missed attack or a false alarm, and it gives the operator no hint that the '
          'problem lies with a source and not with the monitored network. In the experiments reported here, '
          'standard late fusion loses roughly one third of its macro-F1 when two sources replay benign telemetry, '
          'and recent IDS architectures that concatenate all sources degrade in the same way.'),
    ('p', 'Most published IDS models are designed and evaluated on a single, clean data stream. Recent work improves '
          'accuracy with new architectures such as Kolmogorov–Arnold networks {alotaibi2027,ghorbani2025}, '
          'temporal convolutional networks for edge deployment {akhi2026}, hierarchical local–global detection '
          '{gao2026} or federated training {rahaman2026,dey2026,fahim2025}, and some explicitly address concept '
          'drift {ridoy2026,yang2025} or the energy cost of detection {jamshidi2025}. Imputation-based detectors '
          'handle missing values {li2026imadp}, and evidential or uncertainty-aware fusion has been proposed for '
          'multi-view classification {han2023}. What is missing is a fusion layer that (i) keeps a running, '
          'label-free estimate of how trustworthy each source is, (ii) removes a source while it is faulty or '
          'tampered and restores it afterwards, (iii) reports which source is at fault, so that a sensor failure is '
          'not confused with an attack, and (iv) does all of this at a cost that an edge deployment can afford.'),
    ('p', 'This paper addresses that gap with ReCAF (Reliability- and Cost-Aware evidential Fusion). The main '
          'contributions are as follows.'),
    ('list', [
        'A source-level evidential fusion framework for intrusion detection over time-aligned network, Windows, '
        'Linux and IoT telemetry, in which every source contributes Dirichlet evidence with an explicit uncertainty '
        '{sensoy2018,josang2016} and the fusion weights are learned per class with random source drop-out, so that '
        'the fused model remains valid when any subset of sources is missing or switched off.',
        'A label-free consensus trust mechanism that compares each source with the leave-one-out opinion of the '
        'others, accumulates sustained disagreement with a one-sided CUSUM statistic {page1954}, combines it with '
        'input-health checks for out-of-range and frozen telemetry, and gates the source out with hysteresis. An '
        'asymmetric agreement rule keeps a source that alone reports an attack from being treated as faulty.',
        'Per-source fault flags that separate a stuck, noisy or replayed source from an attack, and a cost-aware '
        'sequential acquisition rule that queries expensive sources only while the fused uncertainty is high.',
        'A reproducible evaluation on TON_IoT {moustafa2021,alsaedi2020,booij2022} with a chronological, gap-separated '
        'split, 19 fault and tampering scenarios applied identically to every method, classic fusion rules '
        '{kittler1998,wolpert1992,dempster1967}, and six recent IDS from IEEE and Elsevier venues re-implemented on '
        'the same windows {gao2026,alotaibi2027,ridoy2026,yang2025,akhi2026,jamshidi2025}. All hyper-parameters are '
        'chosen on validation scenarios only, with a criterion that penalises the worst case, and results are '
        'reported over five seeds with paired significance tests.',
    ]),
    ('p', 'The remainder of the paper is organised as follows. Section 2 reviews related work. Section 3 states the '
          'problem. Section 4 describes ReCAF. Section 5 details the data, the fault scenarios, the baselines and the '
          'evaluation protocol. Section 6 reports the results, Section 7 compares ReCAF with each of the six recent '
          'detectors, Section 8 presents the ablation study, Section 9 discusses the findings and the limitations of the '
          'study, and Section 10 concludes.'),

    # ------------------------------------------------------------------ 2
    ('h1', '2. Related work'),
    ('h2', '2.1. Machine-learning intrusion detection for IoT and CPS'),
    ('p', 'Deep and ensemble models dominate recent IoT and CPS intrusion detection. Gao et al. {gao2026} split '
          'detection into a lightweight local binary detector on the device and a global multi-class model on a '
          'server; windows whose classification entropy is high are forwarded upwards, which is an early form of '
          'trust assessment, but all inputs are network features. Alotaibi et al. {alotaibi2027} benchmark '
          'Kolmogorov–Arnold networks {liu2025kan} and propose a CNN–LSTM–KAN pipeline, and Ghorbani et al. '
          '{ghorbani2025} show that compact KANs suffice for industrial testbeds. Akhi et al. {akhi2026} deploy a '
          'quantised temporal convolutional network {bai2018} on a Raspberry Pi 4 and report sub-millisecond '
          'latency. Other studies combine deep belief networks with BiLSTMs for power IoT {bi2025}, '
          'reinforcement-learning-driven feature selection '
          'with generative augmentation {yangj2025}, and metaheuristic feature selection for the perception, transmission and application '
          'layers of CPS {quincozes2022}. Federated variants keep raw data local {rahaman2026,dey2026,fahim2025}. '
          'Two recent works target non-stationarity: Ridoy and Biswas {ridoy2026} gate an unsupervised anomaly '
          'score (autoencoder plus isolation forest {liu2008}) before a supervised classifier and adapt to a new '
          'domain from few labels, and Yang et al. {yang2025} generate drift-adaptive models automatically with an '
          'AutoML search. Jamshidi et al. {jamshidi2025} let a deep reinforcement-learning agent trade detection '
          'quality against energy at the edge, and game-theoretic models select defences under resource limits '
          '{saiyed2025}. Common to all of these works is that the input is treated as correct: none models a '
          'source that is present but wrong.'),
    ('h2', '2.2. Multi-source and evidential fusion'),
    ('p', 'Classifier combination has a long history, from fixed rules such as the sum, product and majority vote '
          '{kittler1998} to stacked generalisation {wolpert1992} and the pooling of probability distributions '
          '{genest1986}. Dempster–Shafer theory {dempster1967,shafer1976} and its variants {yager1987} represent '
          'ignorance explicitly and have long been used to combine IDS alerts. Subjective logic {josang2016} links '
          'Dirichlet distributions to belief masses, and evidential deep learning {sensoy2018} trains networks to '
          'output such Dirichlet evidence, which makes the uncertainty of each source directly comparable. Han et '
          'al. {han2023} combine view-specific evidence dynamically and show that the fused model becomes more '
          'reliable when one view is noisy. In security applications, multi-source fusion is used for risk '
          'assessment in social-IoT digital twins {anusha2026}, for analyst decision support from physiological and '
          'cyber signals {yazdinejad2026}, and for cyber-attack '
          'detection across distributed energy resources {fan2026}. Zhang and Rahman {zhang2026} cross-check '
          'inverter measurements against environmental sensors, which resembles our consensus idea, '
          'but the check is specific to one physical relation and does not generalise to heterogeneous IT telemetry. '
          'Two works are closest to ours. Sahu and Davis {sahu2022} fuse cyber- and physical-side IDS outputs of a '
          'power-system testbed with Dempster–Shafer theory and prefer a disjunctive rule because some sources may be '
          'compromised; which sources are compromised is assumed, not detected, and trust is not tracked over time. '
          'Singh et al. {singh2026} fuse network and Windows host features of TON_IoT at feature level and report large '
          'accuracy gains over either modality alone, but do not consider faulty or tampered sources. Our results show '
          'that this is the setting in which feature-level fusion breaks down.'),
    ('h2', '2.3. Faulty, missing and tampered telemetry'),
    ('p', 'Missing and corrupted data are usually handled before detection. IMADP {li2026imadp} imputes missing SCADA '
          'features with neural controlled differential equations before an adversarial diffusion detector, '
          'partially supervised graph networks learn from few labelled anomalies {zhu2025}, and adversarially hardened '
          'detectors resist false-data injection in smart grids {tightiz2026}. Mimic-defence architectures run '
          'heterogeneous redundant executors and adjudicate their outputs with an anomaly score {shao2025}, and '
          'honeypot-driven detectors fuse dual detection paths through a gated aggregation {chen2026}. The idea of '
          'tolerating components that report wrong values goes back to the Byzantine generals problem '
          '{lamport1982}; with only four sources, as here, a majority-based argument is fragile, and our results show '
          'that a stuck source can capture the consensus if the trust update reacts too quickly (Section 8.2). The '
          'CUSUM statistic {page1954} is the classical tool for detecting a sustained shift in a monitored quantity; '
          'here it is applied to the agreement between a source and its peers, not to the raw signal.'),
    ('h2', '2.4. Cost, evaluation practice and the gap'),
    ('p', 'Edge deployments must also bound the cost of detection. Latency and energy are reported for quantised '
          'models {akhi2026}, energy is part of the reward in self-adaptive IDS {jamshidi2025}, and capability–'
          'security trade-offs have been analysed formally for edge data sharing {li2024}. Methodological studies '
          'warn that IDS evaluations are often optimistic because of temporal leakage, unrealistic splits and '
          'tuning on test data {sommer2010,arp2022}; reviews of CPS and graph-based IoT security reach similar '
          'conclusions {abshari2026,ahmad2026}. Table 1 positions ReCAF against the six works used as baselines. To '
          'the best of our knowledge, no prior IDS fuses time-aligned network, host and IoT evidence about the same '
          'time window, tracks the trustworthiness of each source without labels, flags faulty or tampered sources '
          'separately from attacks, and is evaluated under injected source faults and replay against re-implemented '
          'recent detectors.'),
    ('table', 'Table 1. Positioning of ReCAF against the comparison papers (Yes = addressed; Partly = partly addressed; – = not addressed).',
     ['Work', 'Multi-source input', 'Uncertainty / trust', 'Faulty or tampered source', 'Drift / adaptation', 'Cost-aware', 'Fault localisation'],
     [['Gao et al. {gao2026}', 'Partly: fused flow features', 'Yes: entropy trust', '–', '–', 'Partly: local/global split', '–'],
      ['Alotaibi et al. {alotaibi2027}', '–', '–', '–', '–', 'Partly: parameter count', '–'],
      ['Ridoy and Biswas {ridoy2026}', '–', 'Partly: anomaly gate', '–', 'Yes: low-shot', '–', '–'],
      ['Yang et al. {yang2025}', 'Partly: cross-layer', '–', '–', 'Yes: online AutoML', '–', '–'],
      ['Akhi et al. {akhi2026}', '–', '–', '–', '–', 'Yes: latency, energy', '–'],
      ['Jamshidi et al. {jamshidi2025}', '–', '–', '–', 'Partly: self-adaptive', 'Yes: energy reward', '–'],
      ['ReCAF (this work)', 'Yes: network, host, IoT', 'Yes: evidential + CUSUM trust', 'Yes: stuck, noise, replay', 'Partly: online trust', 'Yes: sequential acquisition', 'Yes: per-source flags']]),

    # ------------------------------------------------------------------ 3
    ('h1', '3. Problem formulation'),
    ('p', 'Time is divided into windows t = 1, 2, … of length Δ (60 s here). A set of S sources (S = 4: network, '
          'Windows, Linux and IoT) is observed; source s produces a feature vector ⟦x_s(t)\\in \\mathbb{R}^{d_s}⟧, or nothing if it '
          'did not report in window t, which is recorded by a presence indicator ⟦m_s(t)\\in \\{0,1\\}⟧. Each window carries '
          'one of K classes ⟦y(t)\\in \\{1,\\ldots ,K\\}⟧: normal traffic or the dominant attack type (K = 10). The task is to '
          'predict ⟦y(t)⟧ online, using only windows up to t. In addition, at an unknown time a subset F of sources may '
          'become faulty, so that the observed ⟦x_s(t)⟧, ⟦s\\in F⟧, no longer reflects the system: it may be frozen at '
          'one reading (stuck), corrupted by large noise (noise), or replaced by recorded benign telemetry (replay), '
          'the last being a deliberate attack on the monitoring itself. The fusion rule should (a) remain accurate '
          'when F is empty, (b) degrade gracefully when F is non-empty, (c) report which sources are in F, and '
          '(d) optionally spend less acquisition cost ⟦c_s(t)⟧ by not querying every source in every window. '
          'Labels are available for training and validation only; trust estimation during operation is label-free.'),

    # ------------------------------------------------------------------ 4
    ('h1', '4. The ReCAF framework'),
    ('p', 'Fig. 1 summarises the framework. Each source is processed independently into 60-s window features with a '
          'short temporal context and scored by an evidential detector. The fusion layer maintains a consensus trust '
          'statistic and an input-health score per source, gates sources in or out, and fuses the evidence of the '
          'trusted sources with learned class-wise weights. Its outputs are the attack decision with its '
          'uncertainty, a fault flag per source, and, optionally, a cost-aware acquisition schedule.'),
    ('fig', 'figures/Figure_1_ReCAF_architecture.png',
     'Fig. 1. Overview of ReCAF. Per-source evidential detectors feed a fusion layer that gates sources by consensus '
     'trust and input health, fuses the evidence of trusted sources, flags faulty sources and supports cost-aware '
     'sequential acquisition.'),
    ('h2', '4.1. Per-source evidential detectors'),
    ('p', 'For each source a detector maps ⟦x_s(t)⟧ to non-negative evidence ⟦\\mathbf{e}_s(t)\\in \\mathbb{R}_{+}^K⟧. Following subjective '
          'logic {josang2016} and evidential deep learning {sensoy2018}, the evidence parameterises a Dirichlet '
          'distribution with ⟦\\boldsymbol{\\alpha}_s=\\mathbf{e}_s+1⟧, from which belief, uncertainty and projected class probabilities follow:'),
    ('eq', r'b_{s,k}=e_{s,k}/S_s \text{,    }u_s=K/S_s \text{,    }p_{s,k}=\alpha _{s,k}/S_s \text{,    }S_s=\sum_{k=1}^K \alpha _{s,k}', 1),
    ('p', 'A source with little evidence has ⟦u_s⟧ close to 1 and contributes little to an evidence sum, which makes '
          'evidence a convenient quantity to fuse. The detector is a two-hidden-layer network (128 units, '
          'ReLU, dropout 0.2) with a softplus output, trained with the evidential mean-squared loss and an annealed '
          'Kullback–Leibler term that removes misleading evidence {sensoy2018}, using class-balanced sample weights. '
          'Tabular telemetry is strongly heterogeneous, and plain networks learned weak evidence on the host '
          'sources, so the head receives, in addition to the standardised signed-log features, the '
          'log-probabilities of a histogram gradient-boosted tree ensemble {pedregosa2011}. On the training split '
          'these log-probabilities are produced out-of-fold with five stratified folds, so the head never learns '
          'from in-sample, over-confident tree outputs. The trees supply the discrimination, and the head turns it into '
          'evidence with an explicit uncertainty.'),
    ('h2', '4.2. Input health'),
    ('p', 'Two label-free checks look at the raw window features of a source before any model is applied. Let '
          '⟦[l_j ,h_j ]⟧ be the 0.5–99.5% range of feature j on the training windows, widened by its own width on each '
          'side. The out-of-range share ⟦\\rho _s(t)⟧ is the fraction of observed features outside their range, and the '
          'frozen share ⟦\\varphi _s(t)⟧ is the fraction of observed features identical to the previous window. Host counters '
          'drift slowly and many of them legitimately repeat, so both shares are passed through tolerance ramps:'),
    ('eq', r'H_s(t)=1-\mathrm{max}\{\mathrm{clip}((\rho _s(t)-0.1)/0.4,0,1),\mathrm{clip}((\varphi _s(t)-\theta _s)/(1-\theta _s ),0,1)\}', 2),
    ('p', 'where ⟦\\theta _s⟧ is the frozen-share onset (0.5 by default; a variant calibrates ⟦\\theta _s⟧ to the 99.5th percentile of '
          'the source\'s own training repeat share, Sections 6.3 and 8). A stuck source has ⟦\\varphi _s(t)\\approx 1⟧ and therefore '
          '⟦H_s(t)\\approx 0⟧, whereas replayed benign telemetry passes both checks and must be caught by the consensus '
          'mechanism.'),
    ('h2', '4.3. Consensus trust with a one-sided CUSUM'),
    ('p', 'For each present source s, the remaining trusted sources form a leave-one-out consensus by summing their '
          'weighted evidence, ⟦\\bar{\\mathbf{e}}_{-s}(t)=\\sum_{r\\neq s} g_r(t) \\mathbf{W}_r\\odot \\mathbf{e}_r(t)⟧, with consensus class ⟦c(t)=\\mathrm{argmax}_k \\bar{e}_{-s,k}(t)⟧ '
          'and uncertainty ⟦u_{-s}(t)=K/\\sum_k(\\bar{e}_{-s,k}(t)+1)⟧. The update is performed only when the consensus is '
          'confident, ⟦u_{-s}(t)<u_0⟧, so that ambiguous windows do not accuse anyone. The agreement of source s with '
          'the consensus is its own projected probability of the consensus class, with one exception:'),
    ('eq', r'a_s(t)=\mathrm{max}\{p_{s,c(t)}(t),\, \nu \, \delta_s(t)\}', 3),
    ('p', 'where ⟦\\delta_s(t)=1⟧ if the consensus class is normal while source s itself predicts an attack, and '
          '⟦\\delta_s(t)=0⟧ otherwise. This asymmetric rule, with novelty credit ⟦\\nu⟧, reflects that an '
          'attack seen by one sensor only (for example a host compromise that the network has not yet noticed) is '
          'complementary evidence, not a fault. Sustained '
          'loss of agreement is accumulated by a one-sided CUSUM {page1954} relative to the source\'s own baseline '
          'agreement ⟦\\bar{a}_s⟧, measured on the unlabelled validation stream:'),
    ('eq', r'C_s(t)=\mathrm{max}\{0,C_s(t-1)+(\bar{a}_s-a_s(t))-\kappa \}', 4),
    ('p', 'where ⟦\\kappa⟧ is the tolerated drop per window. A source raises an alarm when ⟦C_s(t)>h⟧ and keeps it, with '
          'hysteresis, until ⟦C_s(t)⟧ returns to 0. The gate combines the alarm with the health score,'),
    ('eq', r'g_s(t)=\mathbf{1}[\text{no alarm on } s \text{ at } t]\cdot \mathbf{1}[H_s(t)\geq \eta ]', 5),
    ('p', 'and a never-blind rule keeps the least suspicious present source (lowest ⟦C_s⟧, then highest ⟦H_s⟧) if all '
          'present sources would otherwise be gated. Because the consensus of s is built from the currently trusted '
          'sources only, a source that has been gated out stops influencing the accusation of its peers. The '
          'threshold ⟦h⟧ controls how quickly a source is removed. Our development experiments show that a very small '
          '⟦h⟧ lets a single stuck source pull the consensus towards its own (wrong) output, after which the healthy '
          'sources accumulate disagreement and are gated out instead. This is a form of consensus capture with only '
          'four voters {lamport1982}. For this reason ⟦h⟧ is tuned on validation within ⟦\\{2,4,8\\}⟧.'),
    ('h2', '4.4. Gated fusion with learned class-wise weights'),
    ('p', 'The fused evidence of window t is'),
    ('eq', r'\mathbf{e}(t)=\sum_s g_s(t) m_s(t) \mathbf{W}_s\odot \mathbf{e}_s(t)\text{,    }\boldsymbol{\alpha}(t)=\mathbf{e}(t)+1\text{,    }\hat{y}(t)=\mathrm{argmax}_k \alpha _k(t)', 6),
    ('p', 'with fused uncertainty ⟦u(t)=K/\\sum_k \\alpha _k(t)⟧, where ⟦\\mathbf{W}\\in \\mathbb{R}_{+}^{S\\times K}⟧ are class-wise source weights. A source that is uninformative for a class (for '
          'example, a host log for a network scan) should not dilute the evidence for that class, while it may be '
          'decisive for another. ⟦\\mathbf{W}⟧ is learned on the validation split by minimising the class-balanced negative '
          'log-likelihood of the projected probabilities ⟦\\boldsymbol{\\alpha}(t)/\\sum_k \\alpha _k(t)⟧, with an L2 penalty pulling ⟦\\mathbf{W}⟧ towards 1 '
          '(⟦\\lambda =0.01⟧) and ⟦\\mathbf{W}⟧ parameterised through a scaled softplus. During fitting each source is dropped at random '
          '(probability 0.3, never all sources of a window), so the weights remain valid when the gate removes a '
          'source or a source is absent. Without gating (⟦g\\equiv 1⟧) and with ⟦\\mathbf{W}=1⟧, Eq. (6) reduces to cumulative belief '
          'fusion of subjective logic {josang2016}.'),
    ('h2', '4.5. Fault flags and fault–attack separation'),
    ('p', 'Source s is flagged as faulty in window t when it is present and gated out, ⟦f_s(t)=m_s(t)(1-g_s(t))⟧. '
          'The flag is produced by input health or by sustained disagreement with confident peers; it does not '
          'depend on the class decision. An attack visible to one source only does not raise its flag because of the '
          'asymmetric rule in Eq. (3), and an attack seen by all sources does not raise any flag because the sources '
          'agree. A flagged source with otherwise normal fused evidence points to a monitoring problem, '
          'and the operator receives both the attack decision and the identity of the suspected source.'),
    ('h2', '4.6. Cost-aware sequential acquisition'),
    ('p', 'Sources differ in acquisition cost ⟦c_s(t)⟧, which may be measured in bytes transferred, latency or energy. ReCAF can query the '
          'sources in increasing order of mean cost and stop as soon as the evidence fused so far is confident, '
          '⟦u(t)<\\tau⟧. The threshold ⟦\\tau⟧ traces an explicit security–cost operating curve; ⟦\\tau =0⟧ queries every source. '
          'In this study ⟦c_s(t)⟧ is the raw telemetry volume of source s in window t, measured in bytes of the '
          'original records.'),
    ('h2', '4.7. Complexity'),
    ('p', 'Per window, the trust update evaluates ⟦S⟧ leave-one-out consensuses over at most ⟦S-1⟧ sources, i.e. ⟦O(S^2 K)⟧ '
          'operations, and the fusion is ⟦O(SK)⟧. With ⟦S=4⟧ and ⟦K=10⟧ the fusion layer adds negligible cost to the '
          'per-source detectors; measured latencies are reported in Section 6.4. ReCAF has five scalar settings '
          '(⟦\\kappa ,h,\\nu ,u_0,\\eta⟧) in addition to ⟦\\mathbf{W}⟧.'),

    # ------------------------------------------------------------------ 5
    ('h1', '5. Experimental setup'),
    ('h2', '5.1. Data and windowing'),
    ('p', 'We use the processed TON_IoT data sets {moustafa2021,alsaedi2020,booij2022}, which are publicly available at '
          'https://research.unsw.edu.au/projects/toniot-datasets. To our knowledge, TON_IoT is the only public collection that provides network, Windows, Linux and IoT telemetry recorded on one testbed during the '
          'same attack campaign. Other recent IoT benchmarks do not offer this structure: Edge-IIoTset {ferrag2022}, '
          'for example, provides packet-level network features only, and its normal and attack traffic were recorded '
          'in separate capture sessions, so no common timeline exists on which sources could be fused. '
          'The network source contains 22,339,021 flow records, the Windows source 64,342 '
          'host records (Windows 7 and Windows 10), the Linux source 5,855,329 process, memory and disk records from '
          'two hosts, and the IoT source 3,606,134 readings of seven devices (fridge, garage door, GPS tracker, '
          'modbus, motion light, thermostat and weather). All sources share one clock: the per-attack-type overlap '
          'of attack minutes between the network and each other source peaks at an offset of 0 h (Jaccard 0.52 for '
          'IoT, 0.45 for Windows, 0.19 for Linux), and 90.8–98.4% of attack-labelled minutes of the other sources are '
          'also network attack minutes. The study period is 2 to 29 April 2019.'),
    ('p', 'Telemetry is aggregated into 60-s windows. Network features (66) are counts, sums, means, standard '
          'deviations and maxima of numeric flow fields, shares of protocols, services, connection states and DNS, '
          'SSL and HTTP outcomes, and numbers of distinct endpoints; IP addresses and ports are not used as features. '
          'Windows (185 features) and Linux (120) sources keep the numeric host counters per host, and the IoT '
          'source (69) the device readings. Each feature set is extended with a temporal context, the rolling mean '
          'over the last five windows and the first difference, chosen on validation (mean validation macro-F1 of '
          'the four sources 0.907 with five windows versus 0.869 without context). A window is labelled as an attack '
          'when at least 5% of its network flows are attack flows, with the dominant attack type as its class; '
          'otherwise it is normal. Table 2 lists the resulting classes. Not every source reports in every window: '
          'the Windows source is present in 83% of the labelled windows, the IoT source in 90%, Linux in 96% and the '
          'network in all of them.'),
    ('table', 'Table 2. Labelled 60-s windows per class and split (chronological 60/20/20 split per class and day, '
              '2-min gaps).',
     ['Class', 'Train', 'Validation', 'Test'],
     [['normal', '1748', '567', '566'], ['backdoor', '921', '288', '307'], ['ddos', '597', '193', '196'],
      ['dos', '304', '95', '99'], ['injection', '143', '47', '49'], ['mitm', '36', '8', '3'],
      ['password', '495', '161', '163'], ['ransomware', '38', '7', '4'], ['scanning', '141', '40', '46'],
      ['xss', '248', '80', '82'], ['Total', '4671', '1486', '1515']]),
    ('h2', '5.2. Chronological split'),
    ('p', 'Random row splits leak information between neighbouring windows {arp2022}. Because attack types in '
          'TON_IoT are scheduled on specific days, a split by calendar day would remove whole classes from the test '
          'set. Instead, we split chronologically within every (class, day) group: the first 60% of the windows of '
          'a class on a day go to training, the next 20% to validation and the last 20% to testing; groups with fewer '
          'than ten windows are pooled per class. Windows closer than 2 min to a window of another split are '
          'discarded (262 windows), so windows of different splits are never adjacent. The 5-window temporal context '
          'of the first windows after a gap can still contain the inputs, but never the labels, of earlier minutes '
          'that belong to another split or to the gap, exactly as an online detector would see them. Normal traffic on attack days is present '
          'in all three splits.'),
    ('h2', '5.3. Fault and tampering scenarios'),
    ('p', 'Faults are injected into the raw per-minute source tables, and all derived inputs (window features, '
          'temporal context and the sequences used by the sequence baselines) are rebuilt from the corrupted '
          'tables, so every method faces exactly the same corruption. Each scenario corrupts the second half of the '
          'validation or test stream (Table 3). Stuck repeats the first corrupted reading; noise adds Gaussian noise '
          'with three times the standard deviation of each feature on benign training windows; replay substitutes randomly drawn '
          'benign training records of the same source, i.e. an adversary who masks an attack by replaying normal '
          'telemetry. Validation and test scenarios use different random draws.'),
    ('table', 'Table 3. Scenarios (applied to the second half of the validation and of the test stream).',
     ['Group', 'Faulty sources', 'Fault types', 'Scenarios'],
     [['clean', '–', '–', '1'],
      ['fault1', 'one of network, Windows, Linux, IoT', 'stuck, noise, replay', '12'],
      ['fault2', 'two sources jointly (all 6 pairs)', 'replay (coordinated tampering)', '6'],
      ['Total', '', '', '19']]),
    ('h2', '5.4. Baselines'),
    ('p', 'Classic fusion rules {kittler1998,wolpert1992,dempster1967} operate on the same per-source evidential '
          'detectors as ReCAF: the mean and the product of the projected probabilities, majority vote, '
          'Dempster–Shafer combination with each source discounted by its validation accuracy, evidence summation '
          '(cumulative belief fusion without trust), and a logistic-regression stacker trained on validation outputs '
          'with random source drop-out.'),
    ('p', 'Six recent detectors were re-implemented from their papers and trained on the same windows, because their '
          'published results use different data and splits. B1 (Gao et al. {gao2026}): a local binary MLP whose '
          'entropy threshold, tuned on validation, forwards uncertain windows to a global multi-class MLP. B2 '
          '(Alotaibi et al. {alotaibi2027}): an LSTM followed by two B-spline KAN layers {liu2025kan} on 8-window '
          'sequences, i.e. the recurrent and KAN stages of their CNN–LSTM–KAN pipeline. B3 (Ridoy and Biswas {ridoy2026}): an autoencoder and an isolation forest {liu2008} whose '
          'scores are fused (0.7/0.3) into an anomaly gate with a validation-tuned threshold, followed by a '
          'feed-forward classifier; the low-shot adapter is not used because no target-domain labels exist in this '
          'setting. B4 (Yang et al. {yang2025}): an AutoML search of 16 trials over gradient-boosted trees, random '
          'forests, extra trees, k-nearest neighbours and logistic regression, selected on validation. B5 (Akhi et '
          'al. {akhi2026}): a dilated temporal convolutional network {bai2018} on 8-window sequences, read out at the '
          'last time step, with dynamic int8 quantisation of its linear layers. B6 (Jamshidi et al. {jamshidi2025}): a Q-learning controller that chooses '
          'between a light (logistic regression) and a heavy (gradient-boosted) detector with an energy penalty. '
          'Each baseline is trained in two input variants: network features only (net), as in the original papers, '
          'and the concatenation of all four sources with presence indicators (all), which gives them the same '
          'information as ReCAF.'),
    ('h2', '5.5. Protocol and hyper-parameter selection'),
    ('p', 'Per-source detectors and baselines are trained on the training split. ReCAF\'s class weights ⟦\\mathbf{W}⟧ are fitted '
          'on the clean validation stream, and its five settings are chosen on the 19 validation scenarios from the '
          'grid ⟦\\kappa \\in \\{0.1,0.2,0.3,0.4\\}⟧, ⟦h\\in \\{2,4,8\\}⟧, ⟦\\nu \\in \\{0.5,0.8\\}⟧, ⟦u_0\\in \\{0.3,0.5\\}⟧, ⟦\\eta \\in \\{0.3,0.6\\}⟧ '
          '(96 settings). The selection criterion is the robust score ½(mean + minimum) of the validation macro-F1 '
          'over the scenarios, because a setting that is excellent on average but fails on one fault type is not '
          'acceptable for a monitoring component. The same criterion selects among the ReCAF variants (Section 8). '
          'For transparency we report the development history. The robust criterion was introduced after seed 1, '
          'and the exclusion of ⟦h=1⟧ after seeds 1 and 2, had shown the failure mode described in Section 8.2; '
          'seeds 3 and 4 were run only after the method and the protocol had been fixed. All five seeds are '
          're-evaluated with the final protocol.'),
    ('h2', '5.6. Metrics and statistics'),
    ('p', 'We report macro-F1 over the classes present in the test split as the primary metric, together with '
          'accuracy and weighted F1, per scenario group (clean, fault1, fault2), the worst scenario per method, '
          'the cost of acquisition, and the recall and false-alarm rate of the fault flags. The mitm and ransomware classes have '
          'only three and four test windows, so a single window moves macro-F1 by several points; we point this out '
          'where it affects a comparison. Every experiment is repeated with five seeds (0–4), which re-train all models. '
          'Methods are compared with the paired Wilcoxon signed-rank test over all (seed, scenario) pairs {demsar2006}. '
          'Latency is the wall-clock time per window on a CPU.'),
    ('h2', '5.7. Implementation'),
    ('p', 'All code is written in Python with scikit-learn {pedregosa2011} and PyTorch (CPU). Experiments ran on a '
          '12-core CPU with 15.4 GB of memory and no GPU. The code and the scripts that rebuild the window features '
          'and reproduce every table and figure are publicly available at https://github.com/shahnawazmecw/ReCAF.'),

    # ------------------------------------------------------------------ 6-8
    ('h1', 'CRediT authorship contribution statement'),
    ('p', '[To be completed by the authors.]'),
    ('h1', 'Declaration of generative AI and AI-assisted technologies in the writing process'),
    ('p', 'During the preparation of this work the authors used Claude (Anthropic) to assist with code development, '
          'drafting and language editing of the manuscript. After using this tool, the authors reviewed and edited '
          'the content as needed and take full responsibility for the content of the published article.'),
    ('h1', 'Declaration of competing interest'),
    ('p', 'The authors declare that they have no known competing financial interests or personal relationships that '
          'could have appeared to influence the work reported in this paper.'),
    ('h1', 'Data availability'),
    ('p', 'The TON_IoT data sets used in this study are publicly available at https://research.unsw.edu.au/projects/toniot-datasets. The code that rebuilds '
          'the window features and reproduces all results is available at https://github.com/shahnawazmecw/ReCAF.'),
]

_i = [i for i, b in enumerate(BLOCKS) if b == ('h1', 'CRediT authorship contribution statement')][0]
BLOCKS = BLOCKS[:_i] + _R.BLOCKS + BLOCKS[_i:]
