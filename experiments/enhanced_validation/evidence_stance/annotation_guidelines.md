# VoiceMiner Evidence-Stance Human Annotation Guidelines

## Objective
Human reviewers evaluate whether a customer feedback excerpt (`evidence_text`) provides evidence **for or against a specific candidate explanatory factor** (`candidate_factor`) within an identified issue theme (`issue_name`).  

> **Core Principle:** Labels must depend on **both** `evidence_text` **and** the specific `candidate_factor`. General negative sentiment or high topical similarity alone does **not** constitute `SUPPORTING` evidence for a specific hypothesis.

---

## Stance Labels

### 1. `SUPPORTING`
Assign `SUPPORTING` when the excerpt **explicitly references the candidate factor** (directly or via unambiguous domain reference) and reports a disruption, failure, delay, defect, or negative operational impact consistent with the hypothesis.
- *Example (`candidate_factor = "delay"`, `issue_name = "Late Flight"`):*  
  `"@mention flight 412 delayed 3 hours on the tarmac with zero crew updates."` -> **`SUPPORTING`**

### 2. `CONTRADICTING`
Assign `CONTRADICTING` when the excerpt **specifically references the candidate factor** and provides clear factor-relevant counter-evidence indicating normal operation, timely performance, absence of the claimed failure, or positive execution of that factor.
- *Example (`candidate_factor = "delay"`):*  
  `"@mention landed 15 minutes early today, no delay at all through customs."` -> **`CONTRADICTING`**
- **Important — Resolution vs. Contradiction Rule:**  
  If a message states that an issue **occurred first and was later resolved** (e.g., *"my bag was lost for two days, though customer service finally refunded the fee"*), do **not** label it `CONTRADICTING` that a baggage loss occurred for factor `"lost luggage"`—either label `SUPPORTING` if the factor failure happened as claimed, or `UNCERTAIN` if the resolution scope vs hypothesis claim is mixed/ambiguous. Reserve `CONTRADICTING` for evidence that weakens or refutes the hypothesized failure factor itself (e.g., *"baggage claim was fast and every bag arrived undamaged"*).

### 3. `NEUTRAL`
Assign `NEUTRAL` when the excerpt **explicitly references the candidate factor** in the relevant context but states only a factual inquiry, schedule notice, news announcement, or neutral observation with neither operational failure nor counter-evidence.
- *Example (`candidate_factor = "flight"`):*  
  `"@mention what gate does flight 302 depart from tonight?"` -> **`NEUTRAL`**

### 4. `UNCERTAIN`
Assign `UNCERTAIN` when the excerpt:
1. Fails to mention or clearly refer to `candidate_factor` (even if the user sounds angry or positive),
2. Is ambiguous, terse, incomplete, or lacks enough context to decide relation to the hypothesis, or
3. Contains mixed/conflicting statements about `candidate_factor`.
- *Example (`candidate_factor = "baggage"`):*  
  `"@mention worst airline ever, never flying with you again!"` (angry complaint, no mention of baggage) -> **`UNCERTAIN`**

---

## Special Edge-Case Rules

1. **Negation:** Read full negation scope carefully (*"never had a delay"* -> `CONTRADICTING` for `"delay"`; *"still haven't resolved the baggage claim"* -> `SUPPORTING` for `"baggage"`).
2. **Sarcasm / Irony:** Interpret the intended operational meaning rather than literal positive words (*"@mention great job leaving us stranded 5 hours for delay #sarcasm"* for `"delay"` -> **`SUPPORTING`**).
3. **Multiple Complaints in One Message:** Judge strictly against the row's assigned `candidate_factor` (`"wifi"` vs `"seating"`), ignoring unrelated complaints unless they clarify factor attribution.
4. **Missing Candidate-Factor Reference:** If `candidate_factor` does not appear and cannot be unambiguously inferred from context, **must assign `UNCERTAIN`** (never assume negative sentiment implies every factor).
5. **Generic Praise or Complaints:** Generic praise (*"love this airline!"*) or generic frustration (*"terrible experience"*) without factor grounding -> **`UNCERTAIN`**.
6. **Evidence Unrelated to the Factor:** Off-topic feedback -> **`UNCERTAIN`**.

---

## Blind Review & Adjudication Protocol
1. Annotators must label strictly from `annotation_template.csv`, where **`model_predicted_stance` is hidden** to prevent anchoring bias.
2. Annotator 1 (`annotator_1_label`) and Annotator 2 (`annotator_2_label`) complete all rows independently using only `{SUPPORTING, CONTRADICTING, NEUTRAL, UNCERTAIN}`.
3. Disagreements (`annotator_1_label != annotator_2_label`) are resolved through documented consensus review and entered into `adjudicated_label`, while **preserving raw `annotator_1_label` and `annotator_2_label` columns intact**.
4. Once `annotation_template.csv` is completed, run:
   ```bash
   python experiments/enhanced_validation/evidence_stance/stance_evaluation.py
   ```
