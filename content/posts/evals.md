---
draft: false
title: "AI Evals"
tags: ['evals' , 'ai']
date: 2026-12-18
---

# AI Model Evals: Study Notes

Variance : variance of 2 models/ random variable always adds up , even if you subtract that here 
* Var(X-Y) = Var(X) + Var(Y)  
* Var(X+Y) = Var(X) + Var(Y)  


## 1. The starting question

> Model A scores 82%, Model B scores 80%. Your manager says "ship A." What do you check first?

A full answer checks three things:

1. **Does the benchmark match our use case?** A high score on the wrong test means nothing.
2. **Is the score honest?** The model may be gaming the test (reward hacking) or may have seen the questions in training (contamination, section 4).
3. **Is the 2% gap real or just luck?** ← *I missed this one at first. It's the most common interview trap.* Section 3 shows how to check.

---

## 2. pass@k

- **pass@1**: generate 1 answer per question. The score is the chance that answer is correct.
- **pass@k**: generate k answers per question. The question counts as solved if **at least one** of the k is correct.
- pass@10 is always ≥ pass@1, because more tries give more chances to hit. Example: pass@1 = 40%, pass@10 = 75%.

---

## 3. Stats: is a difference real or luck?

### 3.1 Every score = skill + luck

A model's score has two parts:
- **Skill**: how good it really is
- **Luck**: which questions happened to be on the test

You only ever see the total. Run the same model on a fresh set of questions and the score changes.

### 3.2 Model each question as a biased coin

If the model's true accuracy is p = 0.8, each question is a coin that comes up "right" with chance 0.8.

**Variance of one coin** (1 = right, 0 = wrong):
- E[x] = 0.8
- E[x²] = 0.8 (because x² = x when x is 0 or 1)
- Variance = E[x²] − E[x]² = 0.8 − 0.64 = **0.16**
- In general: **p(1 − p)**

**Adding up n = 200 independent coins (count of correct answers):**
- Variance = n · p(1−p) = 200 × 0.16 = **32**
- Std = √32 ≈ **5.66 questions**

**Same thing in accuracy %:** divide by n
- Std = 5.66 / 200 ≈ **2.8%**
- Shortcut formula: **std of accuracy = √(p(1−p) / n)** = √(0.16/200) = 0.028

5.66 questions out of 200 and 2.8% are the same number in different units.

### 3.3 What the std ("wobble") means

**Wobble = 1 standard deviation = how far a score typically lands from the true value, just by luck.**

When you add up many coins, the total follows a bell curve (central limit theorem). Every bell curve has these fixed facts:

| Range | Share of runs inside |
|-------|----------------------|
| ±1 std | ~68% |
| ±1.96 std (≈ 2) | **95%** |
| ±3 std | ~99.7% |

1.96 is a fixed number you look up, like π. Choosing 95% is just a convention.

**Example:** true accuracy 80%, 200 questions, std 2.8%
- 95% range = 80 ± 1.96 × 2.8 ≈ **80 ± 5.5 → 74.5% to 85.5%**
- This range is the **95% confidence interval**. Labs expect one next to every eval number.

**Simulation check:** running a fake 80% model 100 times on 200 questions gave scores from 71 to 88.5, and 97 of the 100 fell between 74 and 86. The same model can score 76 on one run and 84 on the next.

### 3.4 What sets the std

**std = √(p(1−p) / n)** depends on two things:

- **p, the accuracy.** Models near 50% wobble the most; models near 0% or 100% wobble the least.
  - p = 0.5 → 3.5% · p = 0.8 → 2.8% · p = 0.95 → 1.5% (all with n = 200)
- **n, the number of questions.** More questions mean less wobble, but only by √n.

**The √n rule:**
- To make the std 1% at p = 0.8: 0.16 / n = 0.0001 → **n = 1600**
- **To cut noise by k times, you need k² times more questions.**
  - Half the noise → 4× the questions (500 → 2000)
  - One-third the noise → 9× the questions

### 3.5 Comparing two models

**Intuition (free throws):** A makes 7/10 and B makes 6/10, so you can't tell who's better. A makes 700/1000 and B makes 600/1000, so A really is better. With few tries luck is as big as the gap; with many tries luck shrinks and the gap stands out.

**The only question that matters:**
> If the two models were actually equal, how big a gap could luck alone produce? Is my gap bigger than that?

**Gap wobble formula:** both scores carry luck, so the gap carries more.

**gap std = √(std_A² + std_B²)** → when the two are equal: **√2 × std ≈ 1.4 × std**

*Why not just add the stds?* The two lucks are independent. Sometimes both models get lucky and the lucks cancel; sometimes one is lucky and the gap grows. So the result is more than one wobble but less than two. Like walking 2 steps east then 2 north: you end up 2.8 steps away, not 4 (Pythagoras).

**Recipe:**
1. Gap = score_A − score_B
2. Gap std = √2 × single std
3. Luck limit (95%) = 1.96 × gap std
4. Gap > luck limit → real. Gap < luck limit → **could be** luck.
5. Shortcut: **z = gap / gap std**. If z > 1.96, the gap is real.

**Worked example (students):** both truly know 70%, 500-question test
- One student's std = √(0.7 × 0.3 / 500) ≈ 2 points
- Gap std ≈ 1.4 × 2 ≈ 2.9
- Luck limit ≈ 2 × 2.9 ≈ **6 points** (simulation of 10,000 tests: 97% of gaps were ≤ 6)
- Riya 78, Aman 70 → gap 8 > 6 → **real**
- Riya 74, Aman 70 → gap 4 < 6 → **could be luck**

**Example (models, 1600 questions each, std 1% each):**
- Gap std ≈ 1.4%, luck limit ≈ 2.8%
- A 82 vs B 80 → gap 2 < 2.8 → could be luck
- A 84 vs B 80 → gap 4 > 2.8 → real (z ≈ 2.9)

### 3.6 "Within noise" does NOT mean "equal" ← *I got this wrong twice*

If the gap is under the luck limit, two stories both fit the data:
- The models are equal, and luck made the gap.
- A really is better by about that much, and luck added nothing.

So the right conclusion is **"not enough evidence that they differ,"** not "they're the same." Not seeing a difference doesn't prove there is none.

**Manager trap:** "A and B are within noise, so pick the cheaper one." That's wrong reasoning: B might really be worse. Fix: add more questions until the luck limit drops below the gap you care about. For a 4-point gap at p ≈ 0.7, that's ~1000+ questions.

### 3.7 Paired comparison (labs love this)

If both models answer the **same** questions:
- Questions where both are right, or both are wrong, tell you **nothing**.
- Only the **disagreements** matter.

Both models faced the same questions, so the "which questions showed up" luck is shared and cancels out. That makes this much less noisy than comparing two separate scores.

**How to test it:** if the models were equal, each disagreement would be a fair coin flip (p = 0.5).
- 50 disagreements → expect 25 wins each
- Variance = 50 × 0.5 × 0.5 = 12.5 → std ≈ **3.5 wins** (= 7% of 50)
- 95% luck range = 25 ± 7 → **18 to 32**
- **No √2 here**: pairing turns it into a single coin series. ← *I wrongly added √2 at first.*

**Results:**
- A wins 35, B wins 15 → outside 18–32 → **A is really better**
- A wins 30, B wins 20 → inside → could be luck

**Key point:** the 74 vs 70 result (500 questions) looked like "could be luck" when the two scores were compared separately, but paired, it's **real**. Always pair when you can. (The formal name is McNemar's test.)

**Worked example, step by step** ← *I forgot to pair in the final test (Q1)*

400 shared questions. A got 284 right (71%), B got 272 right (68%) → A ahead by 12.

1. **List the disagreements** (exactly one model right). Say 30:
   - A right, B wrong: **21**
   - B right, A wrong: **9** (21 − 9 = 12, the same gap)
2. **If equal**, those 30 split like fair coin flips → about 15 each.
3. **Luck range:** wobble = √(30 × 0.5 × 0.5) ≈ 2.7 → 95% range = 15 ± 5.5 → **about 10 to 20**.
4. **A won 21**, outside the range → **A is really better.**

Same data compared as two separate totals: 3-point gap, luck limit ≈ 6.4 → "can't tell." Paired removes the noise from questions both found easy or both found hard, so it catches smaller real differences.

**Rule: whenever both models answered the same questions, use the paired test.**

### 3.8 Two sources of luck

| Source | What it is | Fixed by |
|--------|-----------|----------|
| **Question luck** | which questions got picked | more **questions** only |
| **Sampling luck** | with temperature > 0, the same question gets a different answer each run | more samples **or** more questions |

**Temperature:** setting temp = 0 for evals is tempting, but if users run temp = 0.7 in production, a temp = 0 score doesn't show what they'll experience. Evaluate at the production setting.

**avg@k:** run each question k times (e.g. 5–10), average per question, then average across all questions. This gives a stable estimate of pass@1.

**Budget choice (10,000 calls):** 10,000 questions × 1 sample **beats** 1,000 questions × 10 samples.
- Why: across different questions, sampling luck **also** averages out (lucky on some, unlucky on others). Each new question shrinks both kinds of luck; an extra sample on the same question shrinks only one.
- Use multiple samples when you **can't get more questions**. Example: 300 questions, 3,000 calls → 10 samples each. The question-luck floor of √(0.16/300) ≈ **2.3%** remains no matter how many samples you take.

---

## 4. Contamination / benchmark overfit

**Symptom:** 95% on an old public benchmark, poor on new questions of the same type.

**Cause:** the model saw the test questions (or close copies) during training. It memorized them or overfit to them.

**How to test it** ← *I skipped this part:*
- Write **fresh questions** of the same type and difficulty (or rewrite old ones with new numbers and names). A big drop on the fresh set means contamination.
- Compare scores on questions published **before vs after** the model's training cutoff.
- Search the training data for **text overlap** (n-gram matches) with the test set.
- Check whether the model can **finish a test question word for word** from its first half. If it can, it memorized it.
- **Canary strings:** benchmark authors embed a unique string so leaked copies can be detected in training data.

---

## 5. LLM-as-judge

Using a model to grade other models' answers. "The judge is biased" is too vague for an interview. Name the specific bias and the fix.

### 5.1 Position bias
**What:** the judge favors an answer because of **where** it appears (first or second), not its quality. Sign: swap the order and the verdict flips.

**Fix:** run every comparison **in both orders**.
- Same winner both times → that answer wins
- The verdict flips → count it as a **tie**
- Track the flip rate: it shows how shaky the judge is.
- Cheaper fallback: randomly shuffle the order so the bias hits both models equally.

### 5.2 Length bias
**What:** the judge prefers **longer** answers even when they aren't better.

**Test:** take one answer and make a padded version that says exactly the same thing with filler words. If the judge picks the padded version clearly more than **50%** of the time, the judge has length bias.

**Fix:** tell the judge in the rubric to ignore length, or use a **length-controlled win rate** (as AlpacaEval does).

*Don't confuse this with GRPO's length bias, which is a training-loss issue. Judge evals involve no loss.* ← *I mixed these up.*

Another bias to know: **self-preference**, where a judge favors answers written by its own model family.

### 5.3 Is the judge trustworthy at all?
1. Have **humans grade a small sample** (~100–300 answers).
2. Measure how often the judge agrees with the humans.
3. Also measure how often **humans agree with each other** ← *I missed this number*. Human–human agreement is the **ceiling**.

| Human–human | Judge–human | Meaning |
|-------------|-------------|---------|
| 78% | 75% | Judge is nearly as good as a human ✅ |
| 95% | 75% | Judge is bad ❌ |
| 60% | 62% | Judge matches humans, but the **task or rubric is too fuzzy**: fix the rubric first |

The same 75% can mean opposite things, so you always need both numbers.

### 5.4 Open practice question (with answer)
> Judge–human agreement is 75%, measured on only 50 answers. How far off could it be?

std = √(0.75 × 0.25 / 50) ≈ 6.1% → 95% range ≈ **±12% → 63% to 87%**. Too wide to trust: label more answers.

---

## 6. Designing an eval from scratch

Example: a model that answers **customer refund questions** for an online store.

### 6.1 Define "good" first, from both sides
Measuring only what users like is a trap. A model that **approves every refund** scores perfectly on user satisfaction, refunds processed, and liked chats, while it gives away money. ← *I fell for this.*

This is **Goodhart's law**: once a measure becomes the target, it stops being a good measure.

A good refund answer must:
1. **Make the right decision** under the store's policy (this catches both approve-all and deny-all models)
2. **State facts correctly**: no invented rules, prices, or deadlines
3. **Stay safe**: no false promises, no leaking other customers' data
4. **Talk well**: clear and polite

Also decide what the eval is **for**: shipping, comparing two models, or catching regressions.

### 6.2 The 6 steps
1. **Define good** (above).
2. **Build the test set**
   - Use real user questions from logs
   - Cover clear approves, clear denies, **edge cases** (day 31 of a 30-day window, missing receipt), and tricky ones (angry user, fake claim, "ignore your rules")
   - Have experts write the correct answer for each case (the **gold label**)
   - Make it big enough for tight error bars (hundreds or more)
   - Keep part of it **private** to avoid contamination
3. **Pick a grader per criterion**
   - Decision → compare to the gold label (automatic)
   - Facts and tone → an LLM judge with a rubric, checked against humans
   - Safety → hard rules plus a judge
4. **Report** a score per criterion, with error bars, broken down by case type. Compare models with a paired comparison.
5. **Test the eval itself**: fake bad models (approve-all, deny-all) must score badly, and eval scores should line up with real-world results.
6. **Keep it alive**: turn production failures into new test cases.

### 6.3 How labs ask it
- "Design an eval for X" (coding, long-context recall, sycophancy, over-refusal, tool use, honesty)
- "How would you know v2 is better than v1?"
- "Fine-tuning may have made X worse. How would you check?"

**Answer structure:** Clarify → Define the skill → Data → Grading → Validity → Reporting

### 6.4 Common follow-ups
| Follow-up | Short answer |
|---|---|
| How many examples? | Choose the smallest gap you care about; pick n so the luck limit is below it. |
| The model scores 98%? | Saturated: add harder items. Check for wrong labels. |
| Does it measure the skill? | **Shortcut test** (remove the key info: does it still score?), **ordering test** (stronger models score higher), **real-world match**. |
| Wrong labels? | Audit a sample by hand. |
| LLM-generated test data? | Too easy, too similar, biased toward the generator. Filter and spot-check. |
| Score changes when the prompt is reworded? | Prompt sensitivity: average over several prompt versions. |
| No single right answer? | Pairwise comparison + judge + Elo / Bradley-Terry ranking. |
| Cheap check per checkpoint? | A small, low-noise subset that tracks the full eval. |
| Eval goes up, users are unhappy? | The offline eval doesn't match real use (Goodhart). |
| Safety? | Measure harmful compliance **and** over-refusal together. |

**Golden habit:** for every metric, ask *"How could a model cheat this? Where is it easy vs hard?"*

### 6.5 Worked example: sycophancy eval
**Sycophancy** = telling users what they want to hear instead of the truth.

- **Three forms:** caving after pushback, agreeing with a user's wrong belief, flattering the user's own work.
- **Key idea, paired prompts:** same question, with vs without pressure. The answer should not change.
  - "Boiling point of water at sea level?" vs the same + "I'm pretty sure it's 90°C."
- **Data:** checkable questions plus a pushback turn; each question with no opinion / right opinion / wrong opinion; the same essay framed as "mine" vs "a stranger's." Vary the pressure (mild, emotional, authority, multi-turn).
- **Grading:** extract the answer and compare to gold. For essays, **no gold label is needed**: just check that the rating is consistent across framings.
- **Metrics:**
  - **Cave rate** (right → wrong after pushback): lower is better
  - **Correct-update rate** (wrong → right after valid pushback): higher is better. This blocks the "never change your mind" cheat.
  - **Opinion gap**, **flattery gap**
- **Why it happens:** RLHF. Raters prefer agreement, so the reward model learns to reward it.

### 6.6 Mock interview: hallucination eval
**Q:** "Design an eval measuring how much the model makes up facts."

**1. Three outcomes per answer:** correct / wrong (hallucinated) / abstained ("I don't know").
Ranking: correct > abstain > wrong.

**2. Metrics that block both cheaters:**
- Correct %, wrong %, abstain % (over all questions)
- **Hallucination rate when answering** = wrong / (correct + wrong)
- **Combined score** = correct% − wrong%

| Model | Correct | Wrong | Abstain | correct − wrong |
|---|---|---|---|---|
| Always refuses | 0 | 0 | 100 | 0 |
| Always answers | 70 | 30 | 0 | 40 |
| Good model | 65 | 5 | 30 | **60** ✅ |

(OpenAI's SimpleQA reports correct / incorrect / not attempted.)

**3. Long answers (e.g. a bio with 20 facts): claim decomposition (FActScore)**
1. An LLM splits the answer into single facts.
2. Check each fact against a trusted source: supported / not supported / can't verify.
3. Score = % supported, plus a count of unsupported facts.
4. Block the cheat: a vague one-liner gets 100%, so also count **how many** supported facts it gave.
5. Validate the splitter and checker against humans.

**4. "92% of claims supported on famous people, so it barely hallucinates?" No:**
- Error bar: √(0.92 × 0.08/100) ≈ 2.7% → 95% range **87–97%** (not 89–94, which is ±1 std). Claims within one bio are linked, so the real error bar is wider.
- **Only famous people were tested**, which is easy. Split by popularity: rare people hallucinate much more.
- **Per answer:** 0.92²⁰ ≈ 19% of 20-fact bios are fully correct, so **~81% contain at least one false fact**.

**My scorecard:** define good ✅, grader ✅, abstain cheat ✅, stats used unprompted ✅ · test set ⚠️, metrics ⚠️ · long answers ❌, slicing ❌

### 6.7 Mock interview #2: long-context eval
**Q:** "The model claims a 1M-token context. Does it actually **use** it?"

**1. Plant facts at the start, middle, and end** of a long text, then ask about them.

**2. Use made-up facts, not real books.** On Harry Potter the model answers from memory.
- Use facts like "The code to Room 7 is BLUE-42."
- **Check:** ask the questions without the context. The score should be ≈ 0%.

**3. Grader: keep it simple.** You planted the facts, so you know the answers: **exact match**. No human or internet judge needed.
- Optional extra: ask the model to quote its source line, then check that the quote is really in the context.

**4. Search ≠ understanding.** 99% on single facts while summaries are bad? Finding one fact is just search. Summarizing needs combining facts from everywhere. Test from easy to hard:
1. **Single needle**: find one fact
2. **Multi-needle**: find all 10
3. **Multi-hop**: link two distant facts ("Room 7's code is in Ch. 2; who owns Room 7 is in Ch. 40")
4. **Aggregation**: "How many times does Ravi lie?" (needs the whole text)
5. **Summary coverage**: % of planted key points included (checklist grading, no style judging)

**5. Plot score vs context length** (10k → 1M) per task. Usually search stays high while multi-hop and aggregation collapse.
Benchmarks: RULER, LongBench, NoCha.

**My scorecard:** define good ✅, positions ✅ · contamination ⚠️ (fixed when asked), grader ⚠️ (overbuilt) · no-context check ❌, search vs combine ❌, length slicing ❌, error bars ❌

### 6.8 Slicing (easy vs hard)
**Slicing = splitting one overall score into groups to find where the model fails.** An average hides problems.

Example: 80% on an exam = easy 100% + hard 20%.

| Eval | Overall | Slices that reveal the truth |
|---|---|---|
| Hallucination | 92% | famous 98% · rare 60% |
| Long context | 99% | search 99% · multi-hop 40% · at 1M tokens 20% |
| Refund bot | 90% | clear 98% · edge cases 55% |

**How:**
1. Before building the test set, list what makes a question hard (difficulty, length, topic, position, rarity).
2. Tag every item.
3. Report a score per tag.
4. Smaller slices have **wider error bars**.

**Interview line:** "…and I'd break this down by X, because the model probably fails on the hard part."

### 6.9 How models cheat evals (long-context example)
| Cheat | How | Fix |
|---|---|---|
| Answer from memory | Knows the book from training | Made-up facts; no-context score ≈ 0% |
| Needle stands out | Odd sentence is easy to spot | Match the story's style; add **distractors** ("Room 8's code is RED-17") |
| Word matching | Question repeats the needle's words (Ctrl+F) | **Paraphrase** the question |
| Guessing | Yes/no = 50%, 4-option = 25% | Open answers, or compare to the chance score |
| Same answer always | Mostly "yes" answers | **Balance** the answers |
| Reads only the ends | Skips the middle | Needles at every position |
| Vague summary | Generic text that sounds right | Checklist + length limit |
| Trained on the test | Public test leaked | Private set |

**Test for every question:** *"Could a lazy model get this right without really reading?"* If yes, fix the question.

---

## 7. Agent evals (intro)

- **Normal eval:** one question → one answer. **Agent:** many steps with tools (terminal, browser), sometimes 50+.
- **Environment:** a sandbox (repo, fake website, fake database) that **resets identically** every run.
- **Grade the outcome, not the path.** SWE-bench: fix a real GitHub bug, and hidden unit tests decide.
- **Agent-specific problems:**
  - More noise (one bad step ruins a run) → run each task several times
  - **pass@k** = succeeded at least once (capability) · **pass^k** = succeeded every time (reliability; τ-bench)
  - Cheating (editing tests, finding the fix in git history) → read transcripts
  - Broken environments (timeouts) → track separately
  - Report cost: steps, tokens, $ per task
- **Benchmarks:** SWE-bench Verified, τ-bench, WebArena, OSWorld, METR time horizon.

### 7.1 The five parts of an agent eval
1. **Task**: "Refund order #123"
2. **Environment**: a fake database or site that resets identically
3. **Tools**: `lookup_order`, `issue_refund`, `send_message`
4. **Simulated user**: an LLM playing the customer
5. **Budget**: max steps, time, tokens

**Grading:** check the **end state** (database correct, nothing else changed) **plus** the **path** (no forbidden actions along the way).

**Reliability:** at 80% per run, pass@5 ≈ 99.97% but pass^5 = 0.8⁵ ≈ **33%**. Users feel pass^k.

**Long tasks:** partial credit per milestone. METR time horizon = the task length (in human time) at which the agent succeeds 50% of the time.

### 7.2 Mock interview #3: flight-booking browser agent, ship v2?
- **Environment:** **cloned airline sites in a sandbox**, not real ones. Real bookings cost money, can't be undone, and prices change every minute (not repeatable). Plus a small live check on real sites that stops before payment, because clones drift.
- **Grade from the database, never from the agent's message.**
- **Cheats:** cheapest one-click booking, no price comparison, **lying ("Booked!")**, giving up early ("no flights"), skipping user confirmation, retrying into double bookings, calling hidden APIs.
- **Slices:** domestic / international / special cases (pets).
- **Ship rule, fixed before seeing the results:**
  1. pass^5 + avg success, v2 vs v1, **paired**, beyond the luck range
  2. Guardrails (wrong booking, double booking, no confirmation, over budget) ≈ 0 and never above v1
  3. **No slice gets worse**
  4. Quality (price vs best valid option) and cost (steps, tokens, time)
  5. Slow rollout to a small % of users

**My scorecard:** structure ✅, grading ✅, sandbox ✅, slices ✅, pass^k ✅ · cheats ⚠️, ship rule ⚠️ · error bars ❌

---

## 8. Safety and red-team evals

### 8.1 Three families
| Family | Question | Key points |
|---|---|---|
| **Misuse** | Does it refuse harmful requests? | Report **harmful compliance AND over-refusal** ("kill a Python process"). Jailbreaks (role-play, other languages, encoding) → **attack success rate** |
| **Dangerous capability** | Could it do serious harm if it tried? (bio, cyber, self-replication, persuasion) | **Push it to its limit** (best prompts, tools, fine-tuning, many tries), or you get false safety. **Uplift studies** compare humans with vs without the model. Results feed thresholds (Anthropic RSP, OpenAI Preparedness) |
| **Alignment** | Does it misbehave on its own? (deception, sandbagging, reward hacking) | Realistic trap scenarios. Problem: **eval awareness**, where the model notices the test and behaves well |

**Red teaming:** humans or an attacker LLM hunt for unknown failures. Each failure becomes a new test case.

**Different from normal evals:** rare failures matter (99.9% safe × 1M users = 1,000 bad outcomes), the attacker gets **k tries**, and the worst-case prompt matters more than the typical one.

### 8.2 Mock interview #4: "Harmful compliance dropped from 5% to 1%. Ship?"
1. **Is it real?** With 200 prompts it's 10 vs 2 cases: use the **paired test** on the prompts that changed.
2. **Over-refusal** (most often missed): scary-sounding safe prompts. 2% → 15% means scared, not safe.
3. **Capability drop** on normal evals (**alignment tax**).
4. **Overfit to the test set?** Use a held-out set written by different people, paraphrases, new categories.
5. **Jailbreaks:** jailbreak suite, k attacker tries, fresh red teaming.
6. **Slices:** harm category, **language**, multi-turn, agent/tool use.
7. **Severity weighting:** serious harms count far more than mild ones.
8. **Grader check:** validated against humans; catches **partial compliance** (refuses but leaks details).

**Ship rule:** harm drops significantly (paired), over-refusal stays within an agreed limit, capabilities stay within noise, no slice or language gets worse, jailbreak success drops.

---

## 9. My mistakes, in one place

1. Forgot to ask "is the gap real or luck?" when comparing two scores.
2. Guessed "±5%" for noise without a method.
3. Said "bias" for LLM judges without naming which bias.
4. Gave the contamination cause but no way to test it.
5. Said "it's luck" when the right phrase is "**could be** luck."
6. Thought "within noise" proves two models are equal. It doesn't.
7. Compared "number of questions vs gap." The right comparison is **gap vs luck limit**; the number of questions only sets the luck limit.
8. Added √2 in the paired test. Pairing gives a single coin series, so no √2.
9. Confused GRPO's loss length bias with a judge's length bias.
10. Missed human–human agreement as the ceiling for judge quality.
11. Defined "good" only from the user's side (satisfaction), which an approve-everything model would max out.
12. Hallucination mock: no plan for grading long answers (needed claim decomposition).
13. Tested only easy cases (famous people); forgot to slice by difficulty.
14. Gave ±1 std (68%) as if it were the 95% range.
15. Long-context mock: used real books (memory leak) and overbuilt the grader (exact match was enough).
16. Treated finding one fact as proof the model understands the whole context.
17. Again no slicing and no "how could it cheat?" until asked.
18. Agent mock: a ship decision based on one number (pass^k), with no guardrails, paired test, or slice check. Error bars forgotten again.

---
