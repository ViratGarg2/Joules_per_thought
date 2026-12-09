# Joules per Thought: where a reasoning LLM's energy goes, component by component

**Aaditya Bhatia · Virat Garg · Nidhish Jain** · *Programming AI Accelerators*, course project

📽️ **Presentation video:** _link coming soon_ · 📑 **Slides:** _link coming soon_ · 💻 **Code:** [Energy-Benchmarking-for-Reasoning-Models-PAA-Project](https://github.com/Nidhishj/Energy-Benchmarking-for-Reasoning-Models-PAA-Project)

> **In one line:** we measured the GPU energy of every part of a reasoning model at every point of a growing answer (up to 32k tokens). Reasoning energy is mostly the *number* of tokens, but each later token costs more because attention re-reads a growing KV cache. A 16k-token cap keeps accuracy on hard problems, and two software fixes cut a 32k-token answer's energy by 39% with identical outputs.

---

## 1. The problem

Reasoning models such as **Qwen3** "think" before they answer. On a hard math problem, Qwen3-8B writes about 15,000 hidden tokens on average, and sometimes over 30,000. It is well known that this makes reasoning several times more expensive than a direct answer. But existing measurements treat the model as a **black box** and report only whole-model energy.

We wanted to open the box:

> **How is a reasoning model's decoding energy split between its components (attention, MLP, norms, output head), and how does that split change as the reasoning answer grows from a few hundred to 32,000 tokens?**

There is a reason to expect it to change. Generating each token is one **decode step**. Every step reads all ~16 GB of model weights, which costs the same every time. It also reads the **KV cache**, the stored keys and values of every earlier token, which grows by one token per step and reaches 4.8 GB at 32k tokens for Qwen3-8B. At batch size 1, decoding is memory-bound, so energy follows bytes read. Later tokens should cost more, and the extra should land on **attention**, the only component that reads the cache.

From that question follow four practical ones:

1. Does reasoning cost more because of **more tokens**, or because **each token costs more**?
2. Do **wrong** answers burn more energy per token than correct ones?
3. How much energy does **cutting thinking short** save, at what accuracy cost?
4. How much of the cost is **software overhead** that can be removed? And can energy help decide **when to stop thinking**?

## 2. How we measure, in brief

A single attention call takes 0.15–0.7 ms, but the GPU's energy counter only updates about every 100 ms. So we use **CLEAR's replay method**: take a saved reasoning answer, rebuild its real KV cache at context length *L*, capture the exact input of each component, run that component *N* times between two energy-counter reads, and divide by *N*. We check this against **live decoding**: the same answer fed token by token, the way real generation runs, with energy read every 512 tokens.

```mermaid
flowchart LR
    A["Saved reasoning answer"] --> B["Rebuild real KV cache<br/>for its first L tokens"]
    B --> C["Decode token L+1 once,<br/>capture each module's inputs"]
    C --> D["Replay one module N times<br/>between synced energy reads"]
    D --> E["mJ per call, per component"]
    E --> F["Validate: parts ≈ full step,<br/>replay ≈ live decoding"]
```

All runs use BF16, batch size 1 and Hugging Face `transformers`. GPUs: **NVIDIA RTX PRO 5000 Blackwell** and **RTX 6000 Ada** (both 48 GB, 300 W). Models: **Qwen3-8B**, **Nemotron-Nano-9B-v2**, and the decision model **Laya** (3.8). Data: **MATH-500** (a fixed 200-problem subset, 40 per level) and **AIME 2024+2025** (60 problems × 2 samples = 120 answers). Implementation details are in [Section 5](#5-implementation-details).

---

## 3. Experiments and results

### 3.1 Reasoning vs no reasoning: is the cost more tokens, or costlier tokens?

**What we ran:** Qwen3-8B with thinking on and off, whole-model energy per answer, on 200 MATH problems and 120 AIME answers (RTX 6000 Ada). We also read the energy counter every 512 generated tokens inside each answer.

![Energy vs tokens](figures/fig0_tokens_vs_energy.png)

| Dataset | Mode | Accuracy | Tokens / answer | Energy / answer |
|---|---|---|---|---|
| MATH-200 | off → **on** | 90.0% → **98.5%** | 896 → 4,719 (5.3×) | 6.2 → 35.8 kJ (**5.7×**) |
| AIME 24+25 | off → **on** | 25.0% → **67.5%** | 3,012 → 16,388 (5.4×) | 20.9 → 128.7 kJ (**6.2×**) |

**Key observation.** Thinking costs about 6× the energy, and almost all of it is explained by token count: the energy ratio (5.7–6.2×) is only slightly above the token ratio (5.3–5.4×). In panel (a), energy per answer lies almost on a line through the origin. But the points bend upward: a 32k-token answer costs about 20% more than if every token cost as much as the first thousand. Panel (b) shows why: **in autoregressive generation, each token costs more than the one before.** The median cost rises from 6.7 J early in an answer to 9.4 J at 28k tokens. (The flat stretch from 4k to 11k is specific to this GPU's host: the GPU waits on the CPU to launch kernels, which hides the extra cache reads until the cache gets large. See 3.4.)

### 3.2 Where the energy goes as the answer grows (Exp A)

**What we ran:** component-by-component replay at contexts 256 to 32k on a real AIME thinking answer. Qwen3-8B on both GPUs; Nemotron-Nano-9B-v2 on the Ada. Each point is 10–20 trials of about 2 s each.

![Component energy vs context](figures/fig1_component_energy.png)

**Key observation.** **Attention is the only component whose cost grows.** Its share of a decode step rises from **25% at 256 tokens to 67% at 32k**, and the full step costs 2.2× more (4.9 → 10.9 J per token). The MLP stays flat at 2.8 J per token at every context, because it reads the same weights every step. The other GPU shows the same pattern (attention 32% → 63%), so the growth comes from the model, not the card.

![Growth of per-token cost by architecture](figures/fig3_architecture_growth.png)

**Key observation.** **How fast a token's cost grows is set by the number of attention layers, and by software.** Qwen3-8B has attention in all 36 layers: +72% per token from 256 to 32k in live decoding. Nemotron-Nano-9B-v2 has only 4 attention layers; the rest are Mamba-2 layers with a fixed-size state, so its growth is +44% with NVIDIA's code and just **+6%** once its attention is fixed (3.4). Removing a software cache copy also cuts Qwen3's growth from +72% to +27%.

### 3.3 Can replay be trusted at long context? Replay vs live decoding

**What we ran:** the same 32k-token Qwen3-8B answer measured two ways, replay and live teacher-forced decoding, first with Hugging Face's default KV cache and then with our in-place cache (RTX PRO 5000).

![Replay vs live decoding](figures/fig2_replay_vs_live.png)

**Key observation.** With the default cache, **replay overstated the cost by 30% at 32k**. We traced the gap to the cache itself. Hugging Face grows the KV cache with `torch.cat`, which **copies the entire cache, about 4.7 GB, for every new token**. Replay repeats that copy back to back and charges it about twice its real cost. With an in-place cache that writes each new token into a pre-allocated slot, **replay matches live decoding within 1% at every context**. The method holds for long reasoning once the copy is gone, and the copy turned out to be real waste in live decoding too.

### 3.4 Software optimizations: same outputs, much less energy

**What we ran:** whole-answer energy of a 32,768-token decode on the RTX 6000 Ada under each fix, all in one queue on one GPU. Every variant produces the same logits as the baseline.

![Optimizations](figures/fig4_optimizations.png)

**Key observation.** **Two sources of waste, two fixes, and they stack.**

- **KV-cache copy → in-place cache: −21%.** This waste grows with the answer: 1% of a step at 256 tokens, 27% at 32k.
- **CPU launch overhead → CUDA graphs: −21%.** At batch 1, a step is a few hundred tiny kernels launched one by one from Python. The GPU idles between them while still drawing power. Recording the step once and replaying it with one launch removes that idle time. It is worth 20–25% of every step at every context.
- **Together: 311 → 189 kJ (−39%) for Qwen3-8B.**
- **Nemotron:** fixing its attention, so it reads its 8 shared K/V heads directly instead of copying them to 40, and writing its cache in place gives −17% per answer. Removing per-step host syncs and adding CUDA graphs gives another −35% on top.

We also forced each attention kernel in PyTorch. The default (FlashAttention) is already the best. Eager attention costs **+119%** at 32k and the reference "math" kernel **+330%**; the memory-efficient and cuDNN kernels can't run a GQA decode step at all. So attention's growth in 3.2 is real, not the result of a poor kernel choice.

### 3.5 Do wrong answers cost more per token? (Exp B)

**What we ran:** 5 AIME questions where one sample was right and one wrong, plus 2 thinking-off answers. Every component was measured at equal context (RTX PRO 5000). We also compared the lengths of all 120 thinking answers.

![Correct vs wrong answers](figures/fig6_correct_vs_wrong.png)

**Key observation.** **Energy depends on the position in the answer, not on what is being written.** At the same context, correct, wrong and thinking-off answers cost the same per step, within −0.3% to +0.1%, which is measurement noise. Wrong answers are expensive only because they are **long**. They are 32% of the answers but use **55% of the energy**, and many run to the 32k limit. Even after accounting for position, the energy left over predicts correctness no better than chance (AUC 0.41–0.49).

### 3.6 Cutting thinking short (Exp C)

**What we ran:** we forced the end of thinking (`</think>`) and let the model answer.

- **MATH:** 54 Qwen3-8B traces, cut at 25/50/75% of each trace's own thinking (RTX PRO 5000).
- **AIME:** all 120 answers with fixed thinking caps from 2k to 16k tokens (RTX 6000 Ada).

![Cutting thinking short](figures/fig7_cut_thinking.png)

| AIME thinking cap | Off | 2k | 4k | 8k | **16k** | Full |
|---|---|---|---|---|---|---|
| Accuracy | 25% | 28% | 41% | 56% | **68%** | 68% |
| Energy / answer | 19 kJ | 29 kJ | 40 kJ | 62 kJ | **91 kJ** | 117 kJ |

**Key observation.** **The right amount of thinking depends on difficulty, and for hard problems 16k tokens is where returns stop.**

- **MATH:** keeping only 25% of the thinking saves **65% of the energy** at 98% accuracy. Most of the reasoning on these problems is re-checking an answer the model already has.
- **AIME:** deep cuts hurt. Accuracy climbs steadily up to 16k tokens and then stops improving. A **16k cap keeps full accuracy (68%)** and saves about a quarter of the energy. Tokens beyond 16k are the most expensive of all (3.1), and they are spent mostly on answers that end up wrong anyway (3.5).

### 3.7 Can energy decide when to stop thinking?

**What we ran:** every 1,024 thinking tokens (and every 128, matching the papers), we appended `</think>`, recorded the model's trial answer and its confidence, then removed those tokens and let it continue. That gave **10,242 trial answers** over the 120 AIME answers. We simulated **9 stopping rules** on the recordings, pricing every token with its measured cost *c(L)*:

- our own confidence and give-up rules, in token-based and energy-weighted versions, tuned on 59 problems and tested on the 60th;
- a trained hidden-state probe;
- **DEER** (stop when the trial answer's confidence ≥ 0.95) and **Dynasor-CoT** (stop when consecutive trial answers agree), at their papers' settings.

![Accuracy vs energy on AIME](figures/fig5_accuracy_vs_energy.png)

| Rule | Accuracy | Energy saved |
|---|---|---|
| Full thinking | 68% | – |
| **Fixed 16k cap** | **66%** | **29%** |
| Best adaptive rule (give-up + confidence) | 66% | 18% |
| DEER, paper settings* | 73% (vs 75% full) | 4% |
| Dynasor-CoT, paper settings* | 42% (vs 75% full) | 66% |
| Ceiling: stop at the first correct trial answer, else stop at once | 72% | **71%** |

<sub>*On 60 answers, compared with full thinking on the same 60. With probes every 128 tokens: DEER 70% accuracy / 5% saved, Dynasor-CoT 7% / 96% saved. Cap accuracy here uses greedy trial answers, so it differs slightly from the sampled answers in 3.6.</sub>

**Key observation.** **No adaptive rule beats the fixed 16k cap.**

- **DEER** rarely fires on hard problems. When it does, the model is often **confidently wrong**.
- **Dynasor-CoT** stops far too early, because the model's early wrong guesses **repeat**.
- **Weighting tokens by their energy changes nothing** (< 3 kJ, < 1 point). The cost per token rises only 1.76× over 32k tokens, so a joule budget is effectively a token budget.

The ceiling shows 71% of the energy could be saved by a rule that recognised early that an answer will end up wrong. What's missing is that signal, not better energy accounting.

### 3.8 The opposite extreme: a JEV-style "System One" decision model

Reasoning models decide by **writing** thousands of tokens. **JEV-style decision models** take the opposite approach. They read a state, a question and a list of options, and return a calibrated probability for each option in **a single forward pass**. There is no text generation and no growing KV cache: a pretrained backbone plus a small decision head over the option slots. Open examples include Kev, JEV-9B, Jeff 1.1 and **Laya**. We found no published energy measurement for any of them.

**What we ran:** component replay on **Laya** (`convaiinnovations/laya`), a 421M-parameter ModernBERT encoder (28 layers: 10 global attention, 18 sliding-window) with typed decision heads. We tested a 3-option question with prompts of 64–512 tokens on the RTX 6000 Ada, BF16, batch 1, 20 trials. We ran both CLEAR's original procedure and ours (warm-up + sync), and they agree.

![Laya decision model](figures/fig8_laya_decision_model.png)

**Key observation.** **A one-pass decision costs about 1.3–2.3 J**, roughly **10³–10⁴× less than a generated answer** from Qwen3-8B (≈6 kJ with thinking off, ≈36 kJ with thinking on, on MATH). The tasks differ, so treat this as an order of magnitude, not a matched comparison.

Within the pass:

- **Attention is again the largest part:** 63–76% of each layer's measured parts. The decision head is only about 6% of the model.
- **The workload is the opposite of reasoning decode.** A decision takes ≈16 ms whatever the prompt length, and the GPU draws only **86–143 W against its 300 W limit**. The pass is so short that the GPU spends most of its time waiting for the CPU to launch kernels.
- **Sliding-window layers cost the same as global ones**, because PyTorch's SDPA computes full attention and applies the window as a mask.

So for decision models, the energy lever is the **software and launch overhead** (CUDA graphs, batching), not the KV cache.

---

## 4. Key takeaways

1. **Reasoning energy is mostly the number of tokens, but tokens are not all equal.** Thinking's ~6× energy cost is almost all extra tokens. Within an answer, though, every token re-reads the KV cache of all earlier tokens, so the per-token cost grows with length, roughly *c(L) ≈ a + b·L*. A *T*-token answer therefore costs about *aT + bT²/2*, and **the second half of a 32k answer costs more than the first.**
2. **The growth is attention, and architecture decides how much.** Qwen3-8B's attention goes from 25% to 67% of each step by 32k tokens. A hybrid with only a few attention layers (Nemotron) stays almost flat.
3. **16k thinking tokens is the sweet spot on hard problems.** On AIME, accuracy stops improving after 16k. A 16k cap keeps accuracy and saves about a quarter of the energy, more than any confidence- or consistency-based stopping rule we tested.
4. **Fix the software before blaming the model.** An in-place KV cache and CUDA graphs cut a 32k-token answer's energy by **39%** with identical outputs. In the default Hugging Face stack, more than a quarter of a late token's energy goes to copying the cache.
5. **Wrong answers are expensive because they are long**, not because each token costs more. Energy can *price* thinking, but it carries no information about whether the answer is right, so it can't decide when to stop.
6. **Component replay (CLEAR) works for long reasoning**, but only once the cache copy is removed. Otherwise it overstates long-context cost by 30%.
7. **Deciding in one pass is 10³–10⁴× cheaper than reasoning in text.** A JEV-style decision model (Laya) spends 1–2 J per decision. Its cost is launch overhead, not memory traffic, which makes it the opposite end of the spectrum from a 32k-token reasoning trace.

---

## 5. Implementation details

**Component replay (CLEAR, with our changes)**

The script is [`expa/run_decode_components.py`](https://github.com/Nidhishj/Energy-Benchmarking-for-Reasoning-Models-PAA-Project/blob/main/expa/run_decode_components.py). For each context *L* it:

1. Prefills the first *L* tokens of a saved answer into a real KV cache (not measured).
2. Runs decode step *L*+1 once with forward hooks. The hooks capture the exact inputs of each module in layer 18 (hidden states, rotary cos/sin, mask) and of the embedding, final norm and LM head.
3. Calls each module *N* times between two energy reads, with *N* chosen so a trial lasts about 2 s, and repeats for *T* = 10–20 trials.

Details that matter:

- **Fixed context.** Attention gets a "frozen" cache that returns the *L* cached K/V plus the new token's K/V but stores nothing, so every replay sees exactly *L* tokens.
- **Measurement fixes.** Two changes over the original CLEAR scripts: a `torch.cuda.synchronize()` before every counter read, so queued GPU work is counted, and replaying modules in their real order. On BERT these raised the share of the whole that the parts account for from 74–88% to 88–95%. On Qwen3-8B the parts add up to **93.5–99.6%** of the full step, and **97–101% with CUDA graphs**.
- **One layer for all 36.** Layer 18 × 36 matches layers 0, 35 and all 36 cycled within 2.1%.

**Energy meter**

[`energy/meter.py`](https://github.com/Nidhishj/Energy-Benchmarking-for-Reasoning-Models-PAA-Project/blob/main/energy/meter.py) reads NVML's cumulative energy counter (`nvmlDeviceGetTotalEnergyConsumption`, in mJ) after a GPU sync.

- **Every read** checks that no other process is on the GPU and logs temperature, clocks and power.
- **Idle power** is measured for 30 s per run.
- **Repro gate:** before each session we rerun earlier problems and require the result to stay within 5%.
- **Cross-check:** NVML agrees with the independent Zeus meter within 0.04%.

**Live decoding**

[`expa/run_live_trace.py`](https://github.com/Nidhishj/Energy-Benchmarking-for-Reasoning-Models-PAA-Project/blob/main/expa/run_live_trace.py):

- **Setup (not measured):** prefill the prompt, then run 32 warm-up steps and crop them back off the cache.
- **Teacher-forced decoding:** one forward pass per token with `logits_to_keep=1`, each fed the next token of the saved answer. This is exactly the work of real generation minus sampling, and every run decodes identical text.
- **Readings:** the energy counter is read, after a sync, every 512 tokens.
- **Repeatable:** the same answer decoded twice agrees within 1%.

**In-place KV cache**

[`llm/inplace_cache.py`](https://github.com/Nidhishj/Energy-Benchmarking-for-Reasoning-Models-PAA-Project/blob/main/llm/inplace_cache.py) is a drop-in subclass of `DynamicCache`:

- It allocates `[batch, kv_heads, max_len, head_dim]` once, copies only the new token into the next slot, and returns a view of the filled part.
- Attention math, masks and GQA head-sharing are unchanged, and the logits match the default cache.
- Rolling back a trial answer (`crop`) just moves the fill pointer.

**CUDA graphs**

[`energy/graphs.py`](https://github.com/Nidhishj/Energy-Benchmarking-for-Reasoning-Models-PAA-Project/blob/main/energy/graphs.py):

- **Capture:** warm up on a side stream, then record one call into a `torch.cuda.CUDAGraph`.
- **Replay:** `g.replay()` launches the same kernels on the same input addresses with a single launch.
- **Requirements:** fixed shapes and buffers (the in-place cache provides them) and no host syncs inside the step. For Nemotron we moved its position bookkeeping from the GPU to the CPU to remove one sync per step.

**Nemotron attention fix**

NVIDIA's code expands K/V from 8 to 40 heads (`repeat_kv`) before attention. We call SDPA with `enable_gqa=True`, so FlashAttention reads the 8 shared heads directly, and we write the cache in place. All variants reproduce the original logits.

**Trial answers and stopping rules**

[`expc/run_probe_signals.py`](https://github.com/Nidhishj/Energy-Benchmarking-for-Reasoning-Models-PAA-Project/blob/main/expc/run_probe_signals.py):

- **Probe:** at each checkpoint, append `</think> … The final answer is \boxed{`, greedily decode a short answer, and record per-token probabilities, entropy and the last hidden state.
- **Roll back:** crop the cache back so the probe doesn't change the real reasoning.
- **Simulation:** [`analysis/stop_rules_probes.py`](https://github.com/Nidhishj/Energy-Benchmarking-for-Reasoning-Models-PAA-Project/blob/main/analysis/stop_rules_probes.py) replays every rule offline.
  - **Pricing:** thinking is priced with the measured cost curve *c(L)*, fitted on live decoding, and each probe with its own tokens.
  - **Tuning:** our rules are tuned leave-one-problem-out.
  - **Published rules:** [`analysis/paper_rules.py`](https://github.com/Nidhishj/Energy-Benchmarking-for-Reasoning-Models-PAA-Project/blob/main/analysis/paper_rules.py) runs DEER and Dynasor-CoT with their published defaults.

---

## 6. Limitations and next steps

- **Scope:** batch 1 in Hugging Face only. Batched serving or vLLM may shift attention's share and the savings; testing that is the natural next step.
- **GPU energy only:** no wall-power meter, so CPU and DRAM energy are not counted.
- **Sample size:** 120 AIME answers for Qwen3 and 15 for Nemotron, so accuracy differences under about 5 points are within noise.
- **Comparisons across cards:** joules compare only within one GPU; two cards of the same model differ by about 8–10%.
- **Decision models:** only Laya is measured so far, with short prompts. The larger JEV-style models (Kev, JEV-9B, Jeff 1.1) and a same-task comparison against Qwen3 generating its answer are planned.
- **Next steps:**
  - mixture-of-experts models, where routing could make energy depend on content;
  - early "give-up" signals, to close the gap between the 29% the cap saves and the 71% ceiling;
  - power caps and clock limits.

## References

- Jain et al., *Dissecting Transformers: A CLEAR Perspective Towards Green AI*, [arXiv:2510.02810](https://arxiv.org/abs/2510.02810)
- Jin, Wei, Brooks, *The Energy Cost of Reasoning*, [arXiv:2505.14733](https://arxiv.org/abs/2505.14733)
- Yang et al., *DEER: Dynamic Early Exit in Reasoning Models*, [arXiv:2504.15895](https://arxiv.org/abs/2504.15895)
- Fu et al., *Efficiently Serving LLM Reasoning Programs with Certaindex* (Dynasor-CoT), [arXiv:2412.20993](https://arxiv.org/abs/2412.20993)
- Chung et al., *Zeus*, NSDI 2023 · Qwen Team, *Qwen3* · NVIDIA, *Nemotron-Nano-9B-v2*
