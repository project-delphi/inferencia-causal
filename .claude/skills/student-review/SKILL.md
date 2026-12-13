---
name: student-review
description: Review English-deck slides through the eyes of the target student. Use after substantive teaching edits to index.en.qmd (new slides, rewritten explanations, new exercises), or when the user asks whether slides are clear. Spawns a fresh reviewer that plays an undergraduate new to causal inference, then fixes its must-fixes.
---

# Student-persona review of the English deck

The English deck succeeds only if a student who is new to causal inference can follow it. The author asked for this
loop: a fresh reviewer reads the slides as that student, the must-fixes are fixed, and the review runs again until
the slides are "super clear".

## 1. Pick the scope

Review the slides you changed and the slide on either side of them. Pass those slides as a title range or as line
ranges of `index.en.qmd`. Review the whole deck only on request: it is long, so split a full review into one agent
per section and run them in parallel.

## 2. Spawn the reviewer

Use a **fresh** general-purpose agent, not a fork, so its read isn't anchored on yours. Give it no hints about what you
changed or what you think is wrong. Prompt it with:

> You are a 23-year-old studying computer science and mathematics at a mid-ranked university. You know probability,
> conditional expectation, linear and logistic regression, confidence intervals and Bayes' rule. You have never
> studied causal inference. Read the slides in `/ABS/PATH/index.en.qmd`, lines A–B (slide source in Quarto markdown:
> `## ` starts a slide, `::: {.notes}` holds what the lecturer says, `{ojs}` cells are live widgets you can read as
> code). Review them twice:
>
> 1. **As the student.** Where did you get lost, and on which sentence? Which symbol or term was used before it was
>    defined? Which formula did you not understand even with its gloss? Which widget would you not know what to do
>    with? Which question would you be too embarrassed to ask in class?
> 2. **As a teacher of this course.** Is there one idea per slide? Does each exercise make the student decide
>    something? Is the notation consistent with the rest of the deck (P, E[·], Y(t), τ = ATE, β_T, e(x), μ_t(x))?
>    Is anything mathematically wrong or overstated?
>
> Report three lists: **Must fix** (a student would be lost or misled), **Should fix**, and **Nits**. Give each item
> with its slide title, a quote of the problem text, and a concrete rewrite. Don't edit any file.

## 3. Act on the report

- Fix every **Must fix**. Fix the **Should fix** items that are cheap. Keep the deck's conventions
  (`.claude/rules/english-deck.md`).
- If a finding is wrong (the term *is* defined two slides earlier), don't fix it. Note why it was dismissed.
- If a fix changes a number or a readout, update `verify/` and run `verify/run_all.sh`.
- Re-render and run the overflow check (`/check-deck`).

## 4. Repeat

Run a new fresh reviewer on the same scope. Stop when a round has no **Must fix** items, or after three rounds; then
tell the user what is left.
