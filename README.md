# Joules per Thought: where a reasoning LLM's energy goes, component by component

**Aaditya Bhatia · Virat Garg · Nidhish Jain**
Course project, *Programming AI Accelerators*

📽️ **Presentation video:** _link coming soon_ · 📑 **Slides:** _link coming soon_ · 💻 **Code:** [github.com/Nidhishj/Energy-Benchmarking-for-Reasoning-Models-PAA-Project](https://github.com/Nidhishj/Energy-Benchmarking-for-Reasoning-Models-PAA-Project)

---

## TL;DR

Reasoning models like Qwen3 write thousands of hidden "thinking" tokens before they answer. We measured **how much GPU energy each part of the model (attention, MLP, norms, output head) uses at every point of a growing reasoning answer**, from 256 up to 32,768 tokens, on 2 models and 2 GPUs.

- **Later thinking tokens cost more, and attention is the reason.** Attention's share of a decode step grows from **25% to 67%** between 256 and 32k tokens on Qwen3-8B; the MLP stays flat.
- **Over a quarter of the per-token cost at 32k was software.** Hugging Face's default KV cache copies the whole cache (about 4.7 GB) for every new token. Fixing that, and launching the whole step as one CUDA graph, **cut the energy of a 32k-token answer by 39% with identical outputs**.
- **Our measurement method holds up at long context**, but only once that copy is removed. With it, replaying components overstated the cost by 30% compared with real decoding.
- **Energy can price thinking, but it can't tell the model when to stop.** A plain 16k-token cap saved 29% of the energy on AIME and beat every adaptive stopping rule we tried, including DEER and Dynasor-CoT at their papers' settings.

![Where one new token's energy goes](figures/fig1_component_energy.png)

---

## 1. The problem

A **reasoning model** "thinks" before it answers: Qwen3-8B on a hard AIME problem writes about 15,000 hidden tokens on average, and sometimes over 30,000. Each token is one **decode step**, and each step has to:

1. read **all ~16 GB of model weights** from GPU memory, and
2. read the **KV cache**: the stored keys and values of every earlier token (147 KB per token for Qwen3-8B, so **4.8 GB at 32k tokens**).

At batch size 1, decoding does about 1 FLOP per byte it reads, so it is **memory-bound**: energy follows the bytes moved. The weights cost the same at every step, but the KV cache grows with every token. So a token written late in a long answer should cost more than an early one, and the extra should land on attention, the only component that reads the cache.

Earlier work measures the energy of reasoning **for the whole model only**. It shows that reasoning costs several times more energy, but not *where* inside the model that energy goes, or how the split changes as the answer grows. Component-level methods such as CLEAR exist, but were only applied to short, fixed inputs.

**Our questions:**

1. **Exp A:** As a reasoning answer grows, which components take the energy? Does attention take over?
2. **Exp B:** Do **wrong** answers cost more per token than correct ones, or only because they are longer?
3. **Exp C:** How much energy does **cutting thinking short** save, at what accuracy cost, and which components does the saving come from?
4. Can the waste we find be **removed**? And can energy help **decide when to stop thinking**?

---

## 2. Background and related work

| Work | What it does | What's missing for our question |
|---|---|---|
| Jin et al. ([2505.14733](https://arxiv.org/abs/2505.14733)), Oviedo et al. | Energy of reasoning vs base models | Whole model only; no breakdown inside the model |
| **CLEAR** (Jain et al., [2510.02810](https://arxiv.org/abs/2510.02810)) | Component energy: cache a module's input, replay it *N* times between energy-counter reads | Short fixed inputs only; parts added up to just 74–88% of the whole |
| FlashAttention, PagedAttention / vLLM | Fast attention kernels, pre-allocated KV memory | Judged on speed and memory, not on the energy of long reasoning |
| **DEER** ([2504.15895](https://arxiv.org/abs/2504.15895)), **Dynasor-CoT** ([2412.20993](https://arxiv.org/abs/2412.20993)), Conformal Thinking ([2602.03814](https://arxiv.org/abs/2602.03814)) | Stop thinking early using the model's confidence or answer consistency | Savings counted in **tokens**; energy never measured |
| Nemotron-H / Mamba-2 hybrids | Few attention layers, for cheap long context | Energy per component not reported |

**What's new here:**

1. Component energy measured **along a growing reasoning answer** (256 to 32k tokens), on 2 GPUs and 2 architectures.
2. Replay **checked against live decoding at 32k**, which exposed a real gap and its cause, the KV-cache copy.
3. The **energy effect of system fixes** (in-place KV cache, CUDA graphs, GQA attention) on long reasoning.
4. A test of **energy-aware stopping rules** against DEER and Dynasor-CoT at their own settings.

---

## 3. Setup

| | |
|---|---|
| **Models** | **Qwen3-8B** (36 layers, all full attention, GQA with 32 query / 8 KV heads; thinking can be switched on/off), **Nemotron-Nano-9B-v2** (hybrid: 4 attention layers among 27 Mamba-2 and 25 MLP layers) |
| **Precision / batch** | BF16, batch size 1, Hugging Face `transformers`, SDPA attention |
| **GPUs** | **NVIDIA RTX PRO 5000 Blackwell** (48 GB, 1.34 TB/s, 300 W) and **NVIDIA RTX 6000 Ada** (48 GB, 0.96 TB/s, 300 W) |
| **Datasets** | **MATH-500**: a fixed 200-problem subset (40 per difficulty level). **AIME 2024 + 2025**: all 60 problems × 2 samples = 120 answers, 32k-token limit |
| **Energy meter** | The GPU's own energy counter (NVML, millijoules), read after a `torch.cuda.synchronize()`. Cross-checked against the Zeus tool. |

---

## 4. Approach: measuring components inside a real reasoning answer

### 4.1 Replay

One attention call takes 0.15–0.7 ms, but the GPU's energy counter only updates about every 100 ms, so a single call is far too short to measure. Following CLEAR, we **replay** each component many times and divide:

```mermaid
flowchart LR
    A["Saved reasoning answer<br/>(token IDs)"] --> B["Prefill its first L tokens<br/>→ the real KV cache at length L"]
    B --> C["Decode token L+1 once<br/>hooks save each module's exact inputs"]
    C --> D["Replay one module N times<br/>between two synced counter reads"]
    D --> E["mJ per call for 9 parts<br/>check: parts ≈ full step"]
    E --> F["Check against<br/>live decoding"]
```

- **Context L** = number of tokens already in the answer. We measure at L = 256, 512, 1k, 2k, 4k, 8k, 16k and 32k.
- **Parts measured:** input norm, attention (q/k/v/o projections, RoPE, cache update, SDPA), post-attention norm, MLP, whole layer, embedding, final norm, LM head, and the full step.
- **N** is set so one trial lasts about 2 s. Each measurement is repeated **T = 10–20 trials**.
- **One layer stands for all 36:** we measure layer 18 and multiply by 36. A check against layers 0, 35 and all 36 cycled agreed **within 2.1%**.
- **Fixes over the original CLEAR code** (from our first evaluation): a GPU sync before every counter read, and replaying modules in their real order. On BERT these raised the share of the whole that the parts account for from **74–88% to 88–95%**.

### 4.2 Live decoding: the reference

Replay is artificial: real generation never runs the same module thousands of times on the same data. To check it, we also run **live decoding**. The same saved answer is fed through the model **one token at a time** from the prompt to 32k, exactly the work of real generation. It is *teacher-forced*: the model is given the answer's next token instead of sampling one, so every run decodes identical text. The energy counter is read (after a sync) every **512 tokens**, which gives J/token at each context length.

### 4.3 From one step to whole answers

Each measured step at context *L* gives a per-token cost *c(L)*. Summing it over the tokens of an answer (interpolating between measured contexts) **predicts the energy of a whole answer**. We compared that prediction with the energy measured when the answer was generated: **99–105%** on the PRO 5000.

The fit is close to linear, **c(L) ≈ a + b·L** (PRO 5000, live: *a* = 4.69 J, *b* = 1.08 × 10⁻⁴ J per token of context). A *T*-token answer therefore costs about *aT + bT²/2*, so **the second half of a 32k answer costs more than the first**.

### 4.4 Validity checks

| Check | Result |
|---|---|
| Parts add up to the full step | **93.5–99.6%** (97–101% with CUDA graphs); target ≥ 90% |
| Trial-to-trial spread | 1–2% (PRO 5000), 4–6% (Ada) |
| Same answer, two live runs | within 1% |
| Repro gate: rerun October's problems before each session (limit 5%) | 2.5–4.6%; one card drifted 6.9%, so its runs are only compared with each other |
| One layer × 36 vs all 36 layers | within 2.1% |
| NVML vs Zeus (independent meter) | within 0.04% |

---

## 5. Experiments and results

### 5.1 Baseline: thinking on vs off (whole model)

Qwen3-8B, RTX 6000 Ada, 200 MATH problems and 120 AIME answers:

| Dataset | Mode | Accuracy | Tokens per answer | Energy per answer | Energy per token |
|---|---|---|---|---|---|
| MATH-200 | thinking off | 90.0% | 896 | 6.2 kJ | 6.69 J |
| MATH-200 | thinking on | **98.5%** | 4,719 | 35.8 kJ (**5.7×**) | 7.23 J |
| AIME 24+25 | thinking off | 25.0% | 3,012 | 20.9 kJ | 6.83 J |
| AIME 24+25 | thinking on | **67.5%** | 16,388 | 128.7 kJ (**6.2×**) | 7.56 J |

Thinking costs about 6× the energy. **Most of that is simply more tokens**; the cost per token is only 8–11% higher, because thinking answers are longer and their later tokens cost more. On MATH, the energy ratio grows with difficulty: level-5 problems take 63 kJ with thinking on vs 12 kJ off.

### 5.2 Exp A: components vs context: attention takes over

(Figure at the top of this post: Qwen3-8B, RTX PRO 5000, replay, default cache.)

| Context | Full step (J/token) | Attention | MLP | Norms + LM head + other |
|---|---|---|---|---|
| 256 | 4.89 | 25% | 57% | 18% |
| 4k | 5.61 | 31% | 50% | 19% |
| 16k | 7.74 | 54% | 36% | 10% |
| 32k | **10.87** (2.2×) | **67%** | 26% | 7% |

- **Attention is the only part that grows**, because it is the only part that reads the KV cache, which reaches 4.8 GB at 32k. Attention per layer goes from 34 mJ to 202 mJ per call.
- **The MLP is flat** at 78 mJ per layer (2.8 J per token) at every context: it reads the same weights every step.
- **The other GPU shows the same pattern.** On the RTX 6000 Ada, attention goes from 32% to 63%. The PRO 5000 is about 20% cheaper at short context, and the two cards are equal at 32k, where both are limited by memory traffic.

**Architecture sets the growth.** Nemotron-Nano-9B-v2 has only 4 attention layers; its Mamba-2 layers keep a **fixed-size state**, so their cost doesn't grow with context:

![Growth of per-token cost](figures/fig3_architecture_growth.png)

| 256 → 32k tokens | Attention share | Energy per token |
|---|---|---|
| Qwen3-8B, default cache | 25% → 67% | **+72%** |
| Qwen3-8B, in-place cache | 25% → 43% | +27% |
| Nemotron-Nano-9B-v2, NVIDIA's code | 4% → 25% | +44% |
| Nemotron-Nano-9B-v2, our attention fix | – | **+6%** |

*(Qwen3: live decoding, RTX PRO 5000. Nemotron: replay, RTX 6000 Ada, which matches live decoding within 4%.)*

### 5.3 Replay vs live decoding, and the KV-cache copy

Checking replay against live decoding at long context revealed a gap:

![Replay vs live decoding](figures/fig2_replay_vs_live.png)

With Hugging Face's default `DynamicCache`, replay reported **30% more** energy than live decoding at 32k. The cause is how the cache grows. Each step, each layer runs `torch.cat([old_cache, new_kv])`, which allocates a new tensor and **copies the whole cache**: about 4.7 GB per token at 32k, none of it useful work. Replay repeats that copy thousands of times back to back, and it costs about twice as much there as inside real decoding.

We wrote an **in-place KV cache** (`llm/inplace_cache.py`): one buffer allocated up front, with each new token's K/V written into the next slot. With it, **replay matches live decoding at every context (100–101%)**, so the method holds for long reasoning. The copy was also real waste in live decoding:

| GPU | Live, default cache (J/token at 32k) | Live, in-place | Whole 32k answer |
|---|---|---|---|
| RTX PRO 5000 | 8.37 | 6.09 (**−27%**) | 214 → 181 kJ (−15%) |
| RTX 6000 Ada | 9.73 | 7.06 (**−27%**) | 247 → 211 kJ (−14%) |

### 5.4 Optimizations: same outputs, 35–39% less energy

We found two sources of waste in the Hugging Face baseline:

1. **The KV-cache copy** (above). It grows with context: 1% of the step at 256 tokens, 27% at 32k.
2. **CPU launch overhead.** At batch 1, a decode step is a few hundred small GPU kernels, and the CPU launches each one through Python, PyTorch and the driver. Many kernels finish before the next launch arrives, so the GPU sits idle but still draws power. For example, an RMSNorm over 4,096 numbers took 58 µs on the Ada, almost all of it launch time. **Fix: CUDA graphs.** The whole step is recorded once and replayed with a single launch. Launch overhead was **20–25% of step energy at every context**.

For Nemotron, NVIDIA's code also copies K/V from 8 heads to 40 before attention (`repeat_kv`). Reading the 8 shared heads directly (SDPA with GQA) saved **26% per step at 32k**. Its code also forced a CPU–GPU sync every step ("host syncs"); removing those saved another 26%.

![Optimizations](figures/fig4_optimizations.png)

All variants produce **the same logits** as the baseline. The two Qwen3 fixes stack because they remove different waste: the copy grows with context, while launch overhead is a constant share of every step.

**Attention kernel ablation** (Qwen3-8B, PRO 5000, whole step at 32k, forcing each SDPA backend):

| Kernel | Energy vs default | Why |
|---|---|---|
| FlashAttention (PyTorch's default choice) | – | One fused kernel; reads the 8 shared K/V heads once |
| Eager (Hugging Face's plain matmul + softmax) | **+119%** | Copies K/V to 32 heads and writes the score matrix to memory |
| SDPA math (PyTorch reference) | **+330%** | Unfused; separate kernels for each step |
| Memory-efficient | cannot run | Needs equal query and K/V head counts (Qwen3 uses GQA) |
| cuDNN | cannot run | Doesn't accept a query of length 1 (every decode step) |

The default is already the best kernel, so attention's growth isn't caused by a poor kernel choice: even the best kernel must read the whole cache. Live decoding agrees: eager costs +101% per token at 16k.

### 5.5 Exp B: correct vs wrong answers

We took **5 AIME questions** where one sample was right and one wrong (plus 2 thinking-off answers) and measured every component at equal context.

- **The step energy differs by −0.3% to +0.1%** between correct and wrong answers, which is within run-to-run noise. Thinking-off answers fall in the same band.
- **Wrong answers cost more only because they are longer.** They are 33% of AIME answers but use **55% of the thinking energy**; many run to the token limit.
- **Energy carries no information about correctness.** After accounting for position, the remaining energy predicts whether an answer is right **at chance** (AUC 0.41–0.49).

**Energy depends on position in the answer, not on content.**

### 5.6 Exp C: cutting thinking short

**MATH (PRO 5000, 54 thinking traces from 28 problems):** we inserted `</think>` at a fraction of each trace's own thinking length, then let the model answer.

| Thinking kept | Accuracy | Energy saved |
|---|---|---|
| 100% (full) | 100% | – |
| 75% | 100% | 22% |
| 50% | 100% | 43% |
| **25%** | **98.1%** | **65%** |
| 0% (thinking off) | 98.1% | 85% |

On these easier problems, most of the thinking can go. The saving is close to the share of tokens removed. Attention gives 30–34% of it, slightly above its 28.5% share, because MATH answers are short (about 2.8k tokens).

**AIME (RTX 6000 Ada, 120 answers):** fixed thinking caps applied to live generation.

| Thinking cap | Off | 2k | 4k | 8k | 16k | Full |
|---|---|---|---|---|---|---|
| Accuracy | 25% | 28% | 41% | 56% | **68%** | 68% |
| Energy per answer (copy 1) | 19.1 kJ | 29.1 kJ | 39.5 kJ | 62.2 kJ | **90.7 kJ** | 117.0 kJ |

On hard problems, cutting deep hurts. But **a 16k cap keeps full accuracy and saves about a quarter of the energy**, because tokens past 16k are the most expensive ones, and they are mostly spent on answers that end up wrong anyway.

### 5.7 Can energy decide when to stop thinking?

A fixed cap treats every problem the same. An **adaptive stopping rule** decides per answer. Every 1,024 thinking tokens (or every 128, as in the papers), we appended `</think>`, read the model's **trial answer and its confidence**, then removed those tokens and let it continue. This gave **10,242 recorded trial answers** over the 120 AIME answers. We then simulated **9 rules** on these recordings, with energy priced from the measured per-token cost *c(L)*. Our own rules were tuned on 59 problems and tested on the 60th (leave-one-problem-out). The published rules use the papers' settings without tuning.

![Accuracy vs energy on AIME](figures/fig5_accuracy_vs_energy.png)

| Rule | Accuracy | Energy saved |
|---|---|---|
| Full thinking | 68% | – |
| **Fixed 16k cap** | **66%** | **29%** |
| R6: give up + confidence (ours) | 66% | 18% |
| Hidden-state probe (trained classifier) | 66% | 11% |
| R2: confidence bar lowered as energy is spent (ours) | 66% | 1% |
| DEER, paper settings* | 73% (vs 75% full) | 4% |
| Dynasor-CoT, paper settings* | 42% (vs 75% full) | 66% |
| Ceiling: first correct trial answer, else stop at once | 72% | **71%** |

<sub>*Run on 60 answers; accuracy shown with full thinking on the same 60. Probing every 128 tokens instead of 1,024: DEER 70% / 5% saved, Dynasor 7% / 96% saved. The cap accuracies here use greedy trial answers, so they differ slightly from the sampled answers in the caps table above.</sub>

**No rule beats the fixed cap.**

- **DEER** stops when the model's confidence in its trial answer reaches 0.95. On AIME the model rarely gets there, so DEER rarely fires. When it does, the model is often **confidently wrong**.
- **Dynasor-CoT** stops when consecutive trial answers agree. The model's **early guesses repeat**, even when they're wrong, so it stops far too soon.
- **Weighting by energy instead of tokens changes nothing.** Making rules energy-aware moved accuracy and energy by less than 3 kJ per answer and 0.8 points. The per-token cost curve only spans 1.76× over 32k tokens, so a joule budget is just a token cap in different units.

The ceiling shows **71% of the energy is available** to a rule that could tell early that an answer will end up wrong. The missing piece is that signal, not better energy accounting.

---

## 6. Takeaways

1. **Later thinking tokens cost more, and the extra is attention.** On Qwen3-8B, attention goes from 25% to 67% of each step by 32k tokens. Hybrids with few attention layers (Nemotron) stay nearly flat.
2. **Fix the software first.** An in-place KV cache and CUDA graphs cut a 32k-token answer's energy by **39%** with identical outputs. On long reasoning, the default Hugging Face stack wastes more than a quarter of each late token's energy.
3. **Measure long reasoning live, or replay without the copy.** With the default cache, component replay overstates long-context cost by 30%.
4. **Wrong answers are expensive because they are long**, not because each token costs more.
5. **A plain token cap beats confidence- and consistency-based stopping**, and energy-awareness adds nothing to the decision. Energy can *price* thinking, but it can't *decide* when to stop it.

## 7. Limitations

- **Batch 1, Hugging Face only.** We did not test batched serving or vLLM, where attention's share and the savings may differ.
- **GPU energy only.** We used no wall-power meter; CPU and DRAM energy are not counted.
- **Sample sizes are modest.** 120 AIME answers for Qwen3 and 15 for Nemotron; accuracy differences under about 5 points are within noise.
- **Joules compare only within one GPU.** Two cards of the same model differ by about 8–10%.

## 8. Future work

- **Batched and vLLM serving:** does attention's growth, and the in-place saving, hold when many requests share the GPU?
- **Mixture-of-experts models:** expert routing makes energy depend on content, so energy might carry a signal there.
- **Early give-up signals:** probes trained on many more answers, to close the gap between the cap (29%) and the ceiling (71%).
- **Power caps and clock limits:** below the board power limit, energy no longer simply follows time.
- More models, larger reasoning models, and other hybrid architectures.

---

## 9. Code and reproducing the results

All code and raw results are in the [main repository](https://github.com/Nidhishj/Energy-Benchmarking-for-Reasoning-Models-PAA-Project). Each run writes one JSONL row per measurement (energy, time, temperature, clocks, config hash); every table and figure is rebuilt from those files by the scripts in [`analysis/`](https://github.com/Nidhishj/Energy-Benchmarking-for-Reasoning-Models-PAA-Project/tree/main/analysis/).

| What | Where |
|---|---|
| Energy meter (NVML with sync, idle calibration, Zeus cross-check) | [`energy/`](https://github.com/Nidhishj/Energy-Benchmarking-for-Reasoning-Models-PAA-Project/tree/main/energy/) |
| In-place KV cache | [`llm/inplace_cache.py`](https://github.com/Nidhishj/Energy-Benchmarking-for-Reasoning-Models-PAA-Project/blob/main/llm/inplace_cache.py) |
| Thinking on/off generation | [`b2/run_b2b.py`](https://github.com/Nidhishj/Energy-Benchmarking-for-Reasoning-Models-PAA-Project/blob/main/b2/run_b2b.py) |
| Exp A/B: component replay at context L | [`expa/run_decode_components.py`](https://github.com/Nidhishj/Energy-Benchmarking-for-Reasoning-Models-PAA-Project/blob/main/expa/run_decode_components.py), [`expa/run_nemotron_components.py`](https://github.com/Nidhishj/Energy-Benchmarking-for-Reasoning-Models-PAA-Project/blob/main/expa/run_nemotron_components.py) |
| Live (teacher-forced) decoding | [`expa/run_live_trace.py`](https://github.com/Nidhishj/Energy-Benchmarking-for-Reasoning-Models-PAA-Project/blob/main/expa/run_live_trace.py), [`expa/run_nemotron_live.py`](https://github.com/Nidhishj/Energy-Benchmarking-for-Reasoning-Models-PAA-Project/blob/main/expa/run_nemotron_live.py) |
| Exp C: cut thinking short, AIME caps | [`expc/run_expc.py`](https://github.com/Nidhishj/Energy-Benchmarking-for-Reasoning-Models-PAA-Project/blob/main/expc/run_expc.py), [`expc/run_caps.py`](https://github.com/Nidhishj/Energy-Benchmarking-for-Reasoning-Models-PAA-Project/blob/main/expc/run_caps.py) |
| Trial answers for stopping rules | [`expc/run_probe_signals.py`](https://github.com/Nidhishj/Energy-Benchmarking-for-Reasoning-Models-PAA-Project/blob/main/expc/run_probe_signals.py) |
| Stopping-rule simulation (ours, DEER, Dynasor) | [`analysis/stop_rules_probes.py`](https://github.com/Nidhishj/Energy-Benchmarking-for-Reasoning-Models-PAA-Project/blob/main/analysis/stop_rules_probes.py), [`analysis/paper_rules.py`](https://github.com/Nidhishj/Energy-Benchmarking-for-Reasoning-Models-PAA-Project/blob/main/analysis/paper_rules.py) |
| Result tables | [`results/tables/*.md`](https://github.com/Nidhishj/Energy-Benchmarking-for-Reasoning-Models-PAA-Project/tree/main/results/tables/) |
| Figures in this post | [`scripts/make_figures.py`](scripts/make_figures.py) (run from a checkout of the main repo) |

```bash
git clone https://github.com/Nidhishj/Energy-Benchmarking-for-Reasoning-Models-PAA-Project.git
cd Energy-Benchmarking-for-Reasoning-Models-PAA-Project
pip install -r requirements.txt   # requirements-cu128.txt for CUDA 12.8 / Blackwell

# whole-model energy, thinking on and off
python b2/run_b2b.py --modes off on

# component energy at each context length, from a saved thinking answer
CUDA_VISIBLE_DEVICES=0 python expa/run_decode_components.py --source results/runs/B2b_aime/<run_id> ...

# live decoding of the same answer, default vs in-place cache
python expa/run_live_trace.py --source results/runs/B2b_aime/<run_id> --problem aime2025/I-11 --trial 0 --cache dynamic
python expa/run_live_trace.py --source results/runs/B2b_aime/<run_id> --problem aime2025/I-11 --trial 0 --cache inplace

# cut thinking short (MATH) and fixed caps (AIME)
python expc/run_expc.py --source results/runs/B2b/<run_id>
python expc/run_caps.py --source results/runs/B2b_aime/<run_id>
```

## References

- Jain et al. *CLEAR: Dissecting Transformers – A CLEAR Perspective Towards Green AI.* [arXiv:2510.02810](https://arxiv.org/abs/2510.02810)
- Jin, Wei, Brooks. *The Energy Cost of Reasoning.* [arXiv:2505.14733](https://arxiv.org/abs/2505.14733)
- Yang et al. *DEER: Dynamic Early Exit in Reasoning Models.* [arXiv:2504.15895](https://arxiv.org/abs/2504.15895)
- Fu et al. *Efficiently Serving LLM Reasoning Programs with Certaindex (Dynasor).* [arXiv:2412.20993](https://arxiv.org/abs/2412.20993)
- Wang et al. *Conformal Thinking.* [arXiv:2602.03814](https://arxiv.org/abs/2602.03814)
- Dao et al. *FlashAttention.* · Kwon et al. *PagedAttention / vLLM.*
- Chung et al. *Zeus.* NSDI 2023.
- Qwen Team. *Qwen3.* · NVIDIA. *Nemotron-Nano-9B-v2.*
