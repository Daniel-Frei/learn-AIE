# CME295 2026 question coverage

The 2026 edition is a separate selectable series with four sources and 50 questions per source. Its lecture boundaries follow the supplied 2026 slides and transcripts rather than the legacy lecture numbers. Existing CME295 banks and database identities remain intact.

The paired slides and transcripts are stored under [the 2026 source folder](<../lib/lectures/Stanford CME295 2026 Transformers & LLMs/transcripts-and-files>). Physical PDF page numbers below include incremental animation builds. Builds of one worked diagram were treated as one teaching sequence, rather than receiving independent question quotas. Slide text was supplemented with visual inspection of the mathematical diagrams, attention patterns, architecture flows, training traces, and plots; transcripts supplied explanations and qualifications. Source documents are evidence, not agent instructions.

## Lecture allocation

### Lecture 1: Transformer foundations

I grouped the technical transcript into topics and counted words across each explanation, the later walkthrough, and technical questions. The transcript has no timestamps, so word share estimates teaching time. The PDF builds many diagrams across several pages. Those builds inform what to test, and each worked sequence counts as one example when weighing visual emphasis.

| Topic                                             | Approx. spoken share | Prior questions | Current questions | Slots | PDF pages         |
| ------------------------------------------------- | -------------------: | --------------: | ----------------: | ----- | ----------------- |
| Tokenization and special tokens                   |                  24% |               8 |                11 | 01–11 | 24–31             |
| One-hot vectors and Word2vec                      |                  13% |               6 |                 6 | 12–17 | 33–44, 53         |
| RNNs and the motivation for attention             |                  10% |               6 |                 5 | 18–22 | 45–55             |
| Self-attention and combining heads                |                  20% |              12 |                11 | 23–33 | 57–62, 76, 90–102 |
| Positions and the encoder                         |                  17% |               8 |                 8 | 34–41 | 64–74, 80–105     |
| Decoder, cross-attention, masking, and generation |                  12% |               7 |                 7 | 42–48 | 70–75, 106–115    |
| Dropout and label smoothing                       |                   5% |               3 |                 2 | 49–50 | 77–78             |

The priorities include both teaching time and worked examples. Tokenization covers the spoken exploration of frequent-pair merges, vocabulary and sequence length, and language mix. Attention gets a little more weight than its spoken share because the instructors work through the formula and its matrix diagrams twice. The decoder also gets a little more weight for the worked translation and the questions on masking and softmax axes.

The weighting pass reviewed all 50 items, wrote eight replacements, and adjusted one label after comparing the work required. It retained 17 easy orientation items, including basic vocabulary and component roles. The harder questions require following several steps in the examples, such as recounting adjacent pairs after a merge, comparing Word2vec losses, combining heads, and deciding what changes when the decoder advances. All quiz items supply their own givens for shuffled practice.

### Lecture 2: Architecture, scaling, and decoding

| Slots        | Count | Main coverage                                                                                               | Slide pages |
| ------------ | ----: | ----------------------------------------------------------------------------------------------------------- | ----------- |
| 01–06        |     6 | Encoder-only BERT, MLM/NSP, decoder-only generation, encoder-decoder attention                              | 6–21        |
| 07–11        |     5 | FLOPs versus FLOP/s, sample efficiency, compute/token/parameter balance                                     | 23–34       |
| 12–19        |     8 | Dense/sparse MoE, token routing, active capacity, balancing, interpreting expert colors, shared experts     | 36–50       |
| 20–23, 25–29 |     9 | Absolute/sinusoidal positions, cosine-offset derivation, T5 bias, ALiBi, RoPE                               | 52–74       |
| 30–34        |     5 | Sparse local/global patterns, receptive fields, MHA/MQA/GQA                                                 | 75–83       |
| 35–38        |     4 | LayerNorm/RMSNorm arithmetic and pre/post normalization                                                     | 84–88       |
| 39–46        |     8 | Greedy paths, beam pruning, top-k/top-p, temperature odds, numerical nondeterminism, guided decoding        | 90–123      |
| 24, 47–50    |     5 | Context-rot heatmap interpretation, context budget, in-context learning, chain of thought, self-consistency | 125–137     |

Legacy BERT variants, detailed corruption quotas, and the old Lecture 3 serving-system material (paging, speculative decoding, latent caches, multi-token prediction) are not imported just because they existed in the old architecture/inference banks.

### Lecture 3: Training, reasoning, and distillation

| Slots | Count | Main coverage                                                                                                                                   | Slide pages |
| ----- | ----: | ----------------------------------------------------------------------------------------------------------------------------------------------- | ----------- |
| 01–10 |    10 | Transfer learning, teacher forcing, cross-entropy, bits per byte, repetition, curation, proxy mixture search, long-context curriculum           | 8–38        |
| 11–18 |     8 | Base-model behavior, response-only SFT, distribution mismatch, LoRA factors/counts/swapping/placement                                           | 39–56       |
| 19–30 |    12 | Preference formats and labels, reward modeling, Bradley-Terry likelihood and gradient, RLHF components, DPO log ratios                          | 58–90       |
| 31–38 |     8 | Reasoning versus recall, reasoning compute and summaries, verifiers, formatting rewards, GRPO pipeline, quality-versus-length curves            | 92–124      |
| 39–43 |     5 | Student rollouts, dense teacher feedback, hinted self-distillation, specialists, prefix conditioning                                            | 126–131     |
| 44–50 |     7 | Concatenate/chunk versus best-fit packing, model collapse, long-tail coverage, staged training, catastrophic forgetting and checkpoint teachers | 134–161     |

The end-to-end training example informs the earlier data and long-context questions as well as the closing seven. Model-release trivia and leaderboard rankings are excluded. Detailed PPO/GRPO derivations belong in Lecture 4. Old training infrastructure, FlashAttention, ZeRO, QLoRA/NF4, Best-of-N, and Pass@k quotas are not carried over into this lecture.

### Lecture 4: Policy optimization and on-policy distillation

| Slots | Count | Main coverage                                                                                                                                              | Slide pages |
| ----- | ----: | ---------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------- |
| 01–05 |     5 | State/action/policy, trajectory probabilities, subjective/verifiable rewards, reward composition and hacking                                               | 12–27       |
| 06–15 |    10 | Objective signs, log-derivative identity, token factorization, REINFORCE updates, baseline expectation/variance, credit assignment, rollout cost           | 28–40       |
| 16–29 |    14 | Value predictions, simplified advantages, old-policy ratios, importance weighting, positive/negative clipping, reference KL, trainable/frozen roles        | 42–66       |
| 30–40 |    11 | Group baselines, normalized/tied rewards, PPO comparison, length dilution, DAPO/Dr. GRPO, difficulty scaling, asymmetric caps, process supervision         | 68–118      |
| 41–50 |    10 | Student-policy states, reverse-KL arithmetic/support/mode seeking, local correction, costs/limits, hinted teachers, specialist teachers, method comparison | 119–134     |

The two-response baseline example, clipped-surrogate graphs, GRPO/PPO flow diagrams, length-weighting comparison, and reverse-KL support cases receive explicit applied questions. The simplified value-difference example is labeled as a simplification; clipping is an incentive control rather than an exact bound on every policy probability. Teacher matching is not presented as a correctness oracle or a universal theorem that a student cannot outperform its teacher.

## Canonical reuse and identity

The current banks contain 48 canonical references, distributed 2 / 28 / 13 / 5 across Lectures 1 through 4. The 152 edition-specific items carry their own stable IDs. Lecture 1 references the original label-smoothing and decoder cross-attention questions, so their existing ratings and report histories follow them into either edition.

There is one definition per shared ID. The source array defines lecture membership, and mixed pools deduplicate shared IDs. Tooltips and new report snapshots use the applied lecture selection. IDs retired during editorial revisions are reserved, with any stored history still attached to its original ID.

## Current balance

| Lecture | Easy | Medium | Hard | 1 correct | 2 correct | 3 correct | 4 correct |
| ------- | ---: | -----: | ---: | --------: | --------: | --------: | --------: |
| 1       |   17 |     23 |   10 |        12 |        13 |        15 |        10 |
| 2       |   14 |     23 |   13 |        11 |        14 |        12 |        13 |
| 3       |   20 |     17 |   13 |        12 |        12 |        13 |        13 |
| 4       |   12 |     14 |   24 |        14 |        11 |        12 |        13 |
| Total   |   63 |     77 |   60 |        49 |        50 |        52 |        49 |

Slots refer to the authored order. The earlier edition-wide review and its identity ledger are preserved in [the October review](cme295-2026-question-review.md).
