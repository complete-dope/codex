---
draft: false
title: "Quantization in ML"
date: 2026-12-22
tags: ["ml", "quantization", "ternary"]
author: "Mohit Dulani"
ShowToc: false
TocOpen: false
summary: "Quantization and running models on edge devices"
---

# QTEA paper — study notes

**Paper:** QTEA: Ternary LLMs with Sparse Residual Salient Weight and By-Column Optimization (arXiv 2609.00224)

**One line:** compress an already-trained LLM so each weight is −1, 0 or +1 (about 1.7 bits per weight), with no retraining. Example result: Qwen3-14B WikiText2 perplexity goes from 16.5 (PT²-LLM, previous best) to 11.8.

## 1. Ternary quantization

Each weight is rebuilt as:

**ŵ = α·t + β**,  where t ∈ {−1, 0, +1}

- **β** = center of the group
- **α** = step size
- If |w − β| > α/2, then t = ±1; otherwise t = 0
- α and β are stored once per group of 128 weights. Only t is stored per weight.

**Worked example** (β = 0.2, α = 0.8, threshold 0.4):

| w | t | ŵ | error |
|---|---|---|---|
| 0.9 | +1 | 1.0 | 0.1 |
| −0.1 | 0 | 0.2 | 0.3 |

The only possible ŵ values in this group are **−0.6, 0.2, 1.0**.

**Note:** only **t** is limited to −1, 0, +1. ŵ can be any of the three values β − α, β, β + α.

**Why β matters:** if all weights are between 0.5 and 1.5 and you force β = 0 (with α = 1), almost every weight becomes +1 → ŵ = 1.0. The −1 level is never used. You pay 1.6 bits and get almost no information back, because 0.6 and 1.4 look identical.
Fix: β = 1, α = 0.4 → levels 0.6, 1.0, 1.4, which cover the range well.

## 2. Bits per weight

- One ternary weight has 3 options, so the theoretical floor is log₂3 ≈ **1.58 bits**.
- The simple way stores each weight in 2 bits, which wastes 1 of the 4 patterns.
- **Packing:** 5 weights have 3⁵ = 243 combinations, and 1 byte has 2⁸ = 256 patterns, so 5 weights fit in 1 byte → **8/5 = 1.6 bits per weight**.
- **Correction patch:** 5% of columns × 1 in 4 weights × 8 bits = **0.1 bits per weight**.
- **Total = 1.7 bits per weight.**
- 7B-model example: 7B × 5% × ¼ = 87.5M corrections × 8 bits = 700M bits, and 700M / 7B = 0.1.

## 3. Salient (important) weights + Hessian

Ternary alone wrecks the model (accuracy falls to 34.7 on Qwen). QTEA's patch:

1. ternarize **every** weight
2. pick the top **5% of columns** as important
3. in those columns, keep **1 correction value (w − ŵ) per group of 4**, stored as an 8-bit float

### Step 1 — damage from one weight
In y = W·x, column j only ever multiplies x_j. If weight w_j has rounding error e:

**damage = e × x_j**

### Step 2 — add it up over tokens
x_j changes every token. Square the damage (so negatives don't cancel) and sum:

**total damage = e² × (sum of x_j² over tokens)**

Example, 4 tokens, same error e = 0.5:

| input | values | sum of x² | damage |
|---|---|---|---|
| x₁ (loud) | 2, −2, 2, −2 | 16 | 0.25 × 16 = **4** |
| x₂ (quiet) | 0.1, 0, −0.1, 0 | 0.02 | 0.25 × 0.02 = **0.005** |

The same error hurts **800× more** in the loud column.

### Step 3 — what H is
H is a matrix with one row and one column per input:

**H_jk = sum over tokens of (x_j × x_k)**

```
          x₁       x₂
x₁   [   16       0    ]
x₂   [    0     0.02   ]
```

- **Diagonal** (j = k) = sum of x_j² = **loudness** of input j. **diag(H)_j** = the j-th diagonal entry.
- **Off-diagonal** (j ≠ k) = how much inputs j and k **move together**. Here H₁₂ = 2(0.1) + (−2)(0) + 2(−0.1) + (−2)(0) = 0.
- One matrix does two jobs: the diagonal picks important columns, and the off-diagonal tells GPTQ where it can push errors (part 4).

### Step 3a — WHY H is the right matrix (derivation)
One row, 2 weights with rounding errors e₁, e₂. For one token:

err = e₁·x₁ + e₂·x₂
err² = e₁²·x₁² + e₂²·x₂² + 2·e₁·e₂·x₁·x₂

Add this up over all tokens. The e's are fixed and only x changes, so the e's come outside the sums:

**total damage = e₁²·Σx₁² + e₂²·Σx₂² + 2·e₁·e₂·Σ(x₁x₂)**
**= e₁²·H₁₁ + e₂²·H₂₂ + 2·e₁·e₂·H₁₂**

So H is **not a made-up definition**. It's the numbers left over after squaring the output error and adding it up over tokens.

- The first two terms are always ≥ 0, so they only add damage.
- **Only the cross term (H₁₂) can go negative**, which means only it can cancel damage.
- If H₁₂ = 0, nothing can cancel e₁'s damage.
- If H₁₂ ≠ 0, nudge w₂ (we control e₂, not x) so the cross term goes negative. Example: H₁₂ = −2, e₁ = +0.3 → choose e₂ > 0 (the same sign). This matches the toy-example result.

**One line:** square the output error, add it up over tokens, and H is what's left. Its diagonal is loudness, and its off-diagonal entries are the only terms that can cancel errors, which is all GPTQ uses.

### Step 3b — full 3×3 example
W is 3×3, x is 3×1, 3 tokens. **H uses only x. W is not involved.**

```
          x₁   x₂   x₃
token 1:   1    2    0
token 2:   1   -2    1
token 3:  -1    0    1
```

For each token, make x·xᵀ, then add the three tables:

```
token 1 [1,2,0]     token 2 [1,-2,1]     token 3 [-1,0,1]
[1  2  0]           [ 1 -2  1]           [ 1  0 -1]
[2  4  0]           [-2  4 -2]           [ 0  0  0]
[0  0  0]           [ 1 -2  1]           [-1  0  1]

        x₁   x₂   x₃
H = [   3    0    0  ]
    [   0    8   -2  ]
    [   0   -2    2  ]
```

Shortcut: stack the tokens as columns of X, then H = X·Xᵀ.

**Reading it:**
- Diagonal 3, 8, 2: loudness. x₂ is loudest, so errors in column 2 hurt most.
- H₁₂ = H₁₃ = 0: x₁ doesn't move consistently with x₂ or x₃ (token 1 gave +2 and token 2 gave −2, which cancel). **Column 1's error can't be absorbed by columns 2 or 3.**
- H₂₃ = −2: x₂ and x₃ move in opposite directions. **Column 3 can absorb column 2's error.**

**Sign of the push (surprising):** if x₃ = −x₂ always and column 2 has error +0.3, the output is off by +0.3·x₂. A nudge δ on w₃ adds δ·(−x₂), so δ = **+0.3, the same sign**. A negative H value means you push in the same direction. GPTQ reads both the amount and the direction from H (through H⁻¹).

### Step 4 — weight score
The error isn't known before rounding, and big weights (outliers) usually get rounded worst, so the paper uses the weight as a stand-in for the error:

**score ≈ W² × loudness**  (the paper squares H as well: W² × diag(H)²)

| weight | W | loudness H | score |
|---|---|---|---|
| a | 0.1 | 16 (loud) | 0.16 |
| b | 3.0 | 0.02 (quiet) | 0.18 |

Neither a big weight nor a loud input decides it alone. You need both.

### Step 5 — one score per column: max, not mean
A column has 4,096 scores (one per row), which get squeezed into one number.

**s_j = max over rows of (W_ij² × diag(H)_j²)**

| column | entries | max | mean |
|---|---|---|---|
| A | one 100, rest 0 | 100 | 0.024 |
| B | all 0.5 | 0.5 | 0.5 |

Max picks A and mean picks B. **Max is right.**

**Why (careful):** B's total score (2,048) is bigger, and per-correction math alone would favor B. But the score is only a **guess** at the error made before rounding:
- Similar weights (B) → α and β fit them well → real errors stay **small**.
- An outlier (A) sits far outside the levels → real error is **huge**.

Example: levels −0.2, 0, 0.2 (fitted to weights near 0.1):
- 0.15 → 0.2, error **0.05**
- 5.0 → 0.2, error **4.8** (≈ 100× worse)

The mean divides the outlier by 4,096 and hides it. The paper's ablation confirms max beats mean by 2.5–4.7 accuracy points.

**Summary:**
1. diag(H)_j = how loud input j is (sum of x_j²).
2. Weight score = W² × loudness. You need both.
3. Column score = **max**, because it catches outliers whose huge errors the corrections can fix.

## 4. GPTQ

Quantize **one column at a time, left to right**. After each column, nudge the columns that **aren't quantized yet** so they cancel the error just made.

**Toy example** (one row, x₁ = x₂ always): w₁ = 0.7 → 1.0 (error +0.3), so set w₂ = 0.3 → 0. The output is unchanged.

**When it fails:** if x₂ = 0 whenever x₁ ≠ 0, then w₂·x₂ = 0 at exactly the moments w₁'s error matters, so w₂ can't help.
→ A later column can absorb an error only if its input **moves together** with the input of the column that made the error. GPTQ measures this with the Hessian H (from x·xᵀ).

**Terms:** w₁, w₂, … are **columns** (column j multiplies x_j). GPTQ quantizes a whole column (all rows) at once.

**Last column:** no columns are left after it, so its error just stays. GPTQ works on one matrix at a time, so no error passes into the next matrix.

## 5 + 6. The end-of-matrix problem and QTEA's two fixes

- Column 10 spreads its error over 4,086 later columns, so each one gets a small nudge.
- Column 4,090 spreads its error over only 6 columns, so each one gets a big nudge.
- Those nudged weights are then ternarized with α and β that were **fixed earlier**.

**Example** (levels −0.8, 0, 0.8): a weight at 0.7 has error 0.1. If nudges push it to 2.0, it still maps to 0.8, and the error is now **1.2 (12× worse)**.

### Fix A — per-column rescale v_j (part 5)

Each column gets its own stretch: **ŵ = β + v_j·α·t**. With v_j ≈ 2.5, the top level becomes 2.0 and the error ≈ 0.
In the paper, v_j is estimated, then t is reassigned, and this loop runs twice per column.

**Free at inference:** (v_j·α·t)·x_j = α·t·(v_j·x_j). The value v_j·x_j is the same for every row, so you scale the input once per token (one multiply per column), and the ternary kernel stays unchanged.

### Fix B — error decay γ (part 6)

New push = **γ_i × the old GPTQ push**, where

**γ_i = exp(−λ · c_i · i / B)**  (i = column position, B = block size, c_i ≈ 1, λ = 1 in the paper)

- As i grows, the exponent gets more negative, so γ shrinks and late columns push gently.
- **Trade-off:** a push fixes an old error but can create a new one (0.7 → 2.0 above). Too much push hurts, and too little leaves errors unfixed.

| λ | γ | behaves like |
|---|---|---|
| 0 | 1 | plain GPTQ (full push) |
| 1 | in between | QTEA |
| 100 | e⁻¹⁰⁰ ≈ 0 | plain rounding, no correction |

Removing error decay costs 0.5 (Qwen) to 2.7 (Llama) accuracy points.

## 7. LUT kernel — PARKED

- One byte holds 5 ternary weights. Every row uses the **same 5 inputs** (already scaled by v).
- So there are only 243 possible dot products. Compute them once into a table, then each row does a **lookup** using its byte instead of doing multiplies.

**Open exercise:** with 4,096 rows, count the multiply-adds without a table, and the cost of building the table. Which is cheaper?

---

## Mistakes to watch

- Mixing up **t** (always −1, 0 or +1) with **ŵ** (β ± α or β).
- Treating "5% of columns" as 5% per group. It's 5% of the matrix's columns, so average it per weight.
- Thinking w₁, w₂ are rows. They're **columns**: column j multiplies x_j.
- Vague answers ("doesn't represent properly"). Push for the actual number.

## Paper caveats

- The sample text used for calibration comes from WikiText-2, which is also a test set, so the WikiText2 results may be slightly favored.
- Speedup numbers differ across sections (3.6× vs 7.2×).
- The hardware energy numbers are estimates, not measured on a real chip.
