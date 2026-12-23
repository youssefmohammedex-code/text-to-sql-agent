# Experiments and results

The full record behind the [README](../README.md): how the agent works in detail, how it's measured, and every experiment in the order it was done, including the ones that didn't help. Each section describes the agent as it was at that point, so the early scores come from fewer features and fewer questions.

- [Results at a glance](#results-at-a-glance)
- [How it works](#how-it-works)
- [The sample database](#the-sample-database)
- [Your own data](#your-own-data)
- [Evaluation](#evaluation)
- [Results](#results)
  - [Which features matter (ablations)](#which-features-matter-ablations)
  - [Does the model need to see the stored values?](#does-the-model-need-to-see-the-stored-values)
  - [The value check](#the-value-check)
  - [Held-out test split: 80%](#held-out-test-split-80)
  - [Which model? Accuracy against speed](#which-model-accuracy-against-speed)
  - [Starting point for the next round: 45 dev questions, 3 runs each](#starting-point-for-the-next-round-45-dev-questions-3-runs-each)
  - [Worked examples for the hard patterns: no net gain](#worked-examples-for-the-hard-patterns-no-net-gain)
  - [Using embeddings: ranked value suggestions, examples picked per question](#using-embeddings-ranked-value-suggestions-examples-picked-per-question)
  - [Second held-out set (test2): 54%](#second-held-out-set-test2-54)
  - [The shape check: 76% on dev, 60% on test3](#the-shape-check-76-on-dev-60-on-test3)
  - [A second database the agent was never tuned on: Chinook, 60%](#a-second-database-the-agent-was-never-tuned-on-chinook-60)
  - [Spider: a public benchmark, 64% on held-out databases](#spider-a-public-benchmark-64-on-held-out-databases)
  - [Table selection: half the prompt, no gain](#table-selection-half-the-prompt-no-gain)
  - [Majority vote: the model is consistently wrong, not randomly wrong](#majority-vote-the-model-is-consistently-wrong-not-randomly-wrong)
  - [Follow-up questions: 70%, against 5% without the conversation](#follow-up-questions-70-against-5-without-the-conversation)
  - ["Of them" and "it": 80% instead of 67% on held-out follow-ups](#of-them-and-it-80-instead-of-67-on-held-out-follow-ups)
  - [Questions the database can't answer: 24 of 24 caught on the shop](#questions-the-database-cant-answer-24-of-24-caught-on-the-shop)
  - [Falling back to a bigger model: 14 of 53 failed runs fixed](#falling-back-to-a-bigger-model-14-of-53-failed-runs-fixed)
  - [Naming the column that holds the value: more fixed, but right answers broken](#naming-the-column-that-holds-the-value-more-fixed-but-right-answers-broken)
  - ["It" looked up in the earlier answer: 27 of 33 held out instead of 22](#it-looked-up-in-the-earlier-answer-27-of-33-held-out-instead-of-22)
  - ["Return their names" left out when it no longer applies: 26 of 30 held out instead of 18](#return-their-names-left-out-when-it-no-longer-applies-26-of-30-held-out-instead-of-18)
  - ["Each of them" and "their members": 18 of 25 held out instead of 10](#each-of-them-and-their-members-18-of-25-held-out-instead-of-10)
  - [Why the held-out answers were wrong](#why-the-held-out-answers-were-wrong)
- [Everything that was tried](#everything-that-was-tried)
- [Tests](#tests)
- [Project layout](#project-layout)

## Results at a glance

qwen2.5:3b on a laptop CPU (no GPU), about 6–8 s per question. Each held-out set was run once, after the work it measures, and never used for tuning.

| Question set | Questions | Hard ones | Accuracy | |
|---|---|---|---|---|
| dev (used for tuning) | 45 | 14 | 76% | 3 runs each |
| test, held out | 30 | 8 | **80%** | [details](#held-out-test-split-80) |
| test2, held out, written to target the weak spots | 30 | 14 | **54%** | [details](#second-held-out-set-test2-54) |
| test3, held out, the same make-up as test2 | 30 | 13 | **60%** | [details](#the-shape-check-76-on-dev-60-on-test3) |
| Chinook: a different database, never tuned on | 30 | 13 | **60%** | [details](#a-second-database-the-agent-was-never-tuned-on-chinook-60) |
| Spider dev sample: public benchmark, 10 databases | 100 | 14 | 77% | [details](#spider-a-public-benchmark-64-on-held-out-databases) |
| Spider test sample: 10 other databases, held out | 100 | 26 | **64%** | [details](#spider-a-public-benchmark-64-on-held-out-databases) |
| Follow-up questions, held out, mostly "how many of them...?" and "does it...?", after the agent's own first answer | 30 | | **70%** | [details](#of-them-and-it-80-instead-of-67-on-held-out-follow-ups) |
| Follow-ups with "it", "they" or "there", held out, mostly other databases, after the agent's own answers | 33 | | **82%** | [details](#it-looked-up-in-the-earlier-answer-27-of-33-held-out-instead-of-22) |
| Follow-ups about a list ("what is their average age?"), held out, mostly other databases, after the agent's own answers | 30 | | **87%** | [details](#return-their-names-left-out-when-it-no-longer-applies-26-of-30-held-out-instead-of-18) |
| Follow-ups with "each of them" or "their members", held out, mostly other databases, after the agent's own answers | 25 | | **72%** | [details](#each-of-them-and-their-members-18-of-25-held-out-instead-of-10) |

Asked something the database can't answer ("Which brand has the most products?"), the agent warned on **24 of 24** held-out shop questions and 10 of 12 on Chinook, where it otherwise makes up a result for most of them. It also wrongly doubted 2 of 90 normal shop questions and 14 of 100 on Spider ([details](#questions-the-database-cant-answer-24-of-24-caught-on-the-shop)).

- **What helps:** retries that feed the SQLite error back (+15 points) and worked examples (+15), measured by switching each off ([ablations](#which-features-matter-ablations)). Two checks catch queries that run but are wrong: a **value check** for values that match nothing ('Cosmetics' when the category is 'Beauty') and a **shape check** for results of the wrong shape (59 rows for "how many"). In the runs where they were measured, both fired only on wrong answers.
- **What didn't:** three prompting experiments for the hard questions (more worked examples, examples picked per question by embeddings, suggestions ranked by meaning) each moved the dev score by under 2 points: every change fixed some questions and broke as many others ([details](#worked-examples-for-the-hard-patterns-no-net-gain)). Showing the model only the tables a question needs halved Chinook's schema prompt but scored 49% against 60%, so it stays off ([table selection](#table-selection-half-the-prompt-no-gain)). A majority vote of 5 queries changed dev scores by −3 and +1 points at 4 times the cost: when the model is wrong, its attempts mostly agree on the same wrong answer ([majority vote](#majority-vote-the-model-is-consistently-wrong-not-randomly-wrong)).
- **Where it fails:** multi-step logic in queries that run and look plausible, most often aggregating at the wrong level (per item instead of per order): [every miss by cause](#why-the-held-out-answers-were-wrong). Easy questions stay at 74–100% on the held-out sets; hard ones at 23–46%.
- **Bigger model:** qwen2.5:7b scores 87% on the first held-out set (64% on its hard questions, against 38%) at about twice the time per question ([model comparison](#which-model-accuracy-against-speed)). Asked only when every query from the 3B failed, it fixed 14 of 53 held-out failures and gave a wrong answer in 30, so its answers carry a warning ([fallback](#falling-back-to-a-bigger-model-14-of-53-failed-runs-fixed)).

## How it works

1. **Schema prompt.** The model gets the `CREATE TABLE` statements (with the column comments), plus two optional extras:
   - **value hints:** the values of text columns with only a few of them, so it writes `status = 'cancelled'`, not `'Cancelled'`;
   - **sample rows:** the first rows of each table, so it sees how dates and prices look.
2. **Few-shot examples.** Three worked question/SQL pairs on the same database, kept separate from the benchmark questions (a test checks they don't overlap).
3. **Run safely.** The database is opened read-only, only `SELECT`/`WITH` is accepted, one statement at a time, and a query is stopped after 10 s.
4. **Self-correction.** When a query fails, the SQLite error goes back to the model and it tries again (2 retries by default). Optionally it also retries when a query returns no rows.
5. **Value check.** A misspelled value doesn't cause an error: `name = 'Cosmetics'` runs fine and matches nothing. So the agent parses each query that ran with [sqlglot](https://github.com/tobymao/sqlglot), resolves table aliases, and checks every text value compared with a column (`=`, `<>`, `LIKE`, `IN`) against the database. A value that matches no row goes back to the model with the column's real values, or the closest ones for big columns. If the model repeats the same query, it's accepted, because sometimes "no match" is the right answer.
6. **Shape check.** A query can run and return the wrong *kind* of result: every city, sorted, for "which city has the most customers", or one count per order for "how many orders...". [sqlagent/shape.py](../sqlagent/shape.py) reads two things from the question's wording: "how many / what percentage / what is the average" (not "each") wants one row, and "which ... the most / the fewest" wants only the rows that tie for first place. A result that doesn't fit goes back to the model with the reason; a repeated query is accepted.
7. **Follow-up questions.** In the web app and the interactive command line, the last 3 questions and the SQL that answered them go into the prompt before the new question, so "what about 2023?" or "which of them signed up in 2024?" build on them. If "it", "they" or "there" means one thing that an earlier answer showed, the agent looks that row up and gives the model its key ([sqlagent/referent.py](../sqlagent/referent.py)). If the wording refers back in another way, the model first rewrites the question as one that stands on its own ([sqlagent/followup.py](../sqlagent/followup.py)), and gets both. An earlier "Return their names." is left out of the rewriting if the new question asks for something of its own, and "each of them" also asks for the earlier answer's columns, so the names come with the numbers.
8. **Answer check.** Asked for SQL, a model writes SQL, even when the data isn't there: "Which product weighs the most?" returns the product with the most stock. So in the web app and the command line, the model is first asked whether the tables hold the answer at all ([sqlagent/answerable.py](../sqlagent/answerable.py)). If it says no, the agent shows what is missing. The app folds the query and its result away, the command line prints them with a warning, and neither writes a plain-language answer. `--no-answer-check` turns it off.
9. **Fallback.** If every query failed, a bigger model (qwen2.5:7b, when it's installed) gets the question from scratch, and its answer is shown with a warning. `--no-fallback` turns it off.
10. **Charts.** The web app draws a result next to its table when there's one clear way to read it: one label per row and one number. Years, months or days without a gap become a line, other labels become bars. Two measures, two groupings, missing values, repeated labels or rows that were cut off stay a table. These are fixed rules, with no call to the model ([sqlagent/chart.py](../sqlagent/chart.py)). On the reference answers to all 365 benchmark questions they draw 31 charts, and I read through all of them: none was misleading. They also skip a few that could have been drawn, such as counts per school grade, where the label is a number too.

## The sample database

`data/shop.db` is an online shop generated by [sqlagent/sample_db.py](../sqlagent/sample_db.py) with a fixed seed, so every run uses the same data: 220 customers in 8 countries, 53 products in 8 categories, 1,600 orders over 2023–2024 with five statuses, 2,730 order items and 712 reviews. It is built to have the awkward cases real questions hit: customers who never ordered, products never sold, discounted prices, reviews without comments and ties.

## Your own data

The web app and `--db` also take a SQLite file or CSV files ([sqlagent/own_data.py](../sqlagent/own_data.py)). In the web app the data is copied into an in-memory database that belongs to that browser session, and the file itself is never changed.

CSV files say nothing about types, and a wrong guess gives wrong answers without an error, so the reading is careful:

- **Numbers** become numbers, including `1,234.50`, and `1,5` in files separated by semicolons. Values with a leading zero (`00123`) stay text: they're IDs or postcodes.
- **Dates** such as `31/12/2024` become `2024-12-31`, which SQLite can sort and group by month. One day above 12 in the column settles whether the day or the month comes first. If nothing settles it, or the dates are written another way (`12/31/24`, `1:05 PM`), the column stays as it is and the app says so.
- **Names** are changed so they never need quotes in SQL (`Order Date` → `Order_Date`), because small models forget the quotes.

The agent's settings change too: the worked examples are left out, since they are about the shop's tables. The schema gets a 4,096-token context, or 8,192 if it needs it. If that is still too small, the prompt shows fewer sample rows, and after that the app asks which tables to include.

There is no accuracy figure for uploaded files as such. The closest are the databases the agent was never tuned on: [60% on Chinook](#a-second-database-the-agent-was-never-tuned-on-chinook-60) and [64% on Spider](#spider-a-public-benchmark-64-on-held-out-databases).

## Evaluation

**Metric: execution accuracy.** The model's query and a hand-written reference query both run, and their results are compared. Comparing results rather than SQL text accepts every correct way of writing a query. The rules ([sqlagent/matching.py](../sqlagent/matching.py)):

- the rows must match exactly; row order only counts when the question asks for an order;
- numbers are compared at 2 decimals (`3` equals `3.0`, the text `'2024'` equals `2024`);
- extra columns and a different column order are allowed, as long as every column the question asked for is there.

**Questions: [eval/questions.jsonl](../eval/questions.jsonl).** 135 questions, each tagged easy, medium or hard, and split into:

- **dev (45):** for developing and tuning the agent. d31–d45 were added after the first held-out run, to give the hard patterns enough practice questions to tune on (now 2–5 per pattern, up from 0–2). They were written after test2 and deliberately don't mirror its questions: same skills, different subjects.
- **test (30):** held out. They're run only to report results, never to decide what to change. They've been run once (80%), so they now count as seen.
- **test2 (30, n01–n30):** a second held-out set, written and committed *before* any work on the weaknesses the first one revealed. The commit history shows they were added before any change they're meant to measure. They were run once, at the end, after all tuning (54%), so they now count as seen too. `--split all` leaves them out, so they're never run by accident.
- **test3 (30, m01–m30):** a third held-out set, for the result-shape check. Written and committed before any of the check's code, with the same make-up as test2 (the same pattern tags, 6 easy, 11 medium and 13 hard questions) on new subjects. Run once, at the end, with and without the check (60% and 58%), so it now counts as seen; `--split all` leaves it out too.
- **chinook (30, c01–c30, in [eval/chinook_questions.jsonl](../eval/chinook_questions.jsonl)):** the same make-up on a different database, [Chinook](#a-second-database-the-agent-was-never-tuned-on-chinook-60), which nothing was tuned on. Run once each way, with and without the shape check.
- **spider-dev and spider-test (100 each, in [eval/spider_questions.jsonl](../eval/spider_questions.jsonl)):** a sample of the public [Spider](#spider-a-public-benchmark-64-on-held-out-databases) benchmark, split by database so the held-out half shares no database with the half used for tuning.

The first 40 (d01–d20, t01–t20) cover counting, filtering, joins across up to four tables, grouping, `HAVING`, anti-joins ("never ordered"), date handling, ties ("if several tie, return all"), integer-division traps (percentages) and window functions ("first order"). Questions whose answer would be ambiguous were rewritten: a test fails if a "top N" question has a tie at the cutoff.

The other 20 (d21–d30, t21–t30, tagged `value`) word a stored value differently from how it is stored: "the US" for 'United States', "sent back" for 'returned', "cosmetics" for 'Beauty'. A misspelled value doesn't cause an error, it just matches nothing, so a test checks that none of these questions has 0 or NULL as its right answer.

Questions are also tagged by the pattern that makes them hard, so results can be broken down by weakness: `ties` ("if several tie, return all"), `sets` ("in both years", "never ordered"), `per-group` (aggregate per order or per customer first, then average), `first-last` (first or latest order by date) and `ratio` (percentages). test2 is weighted toward these (14 of its 30 questions are hard, against 8 in test). A test makes sure each split has at least one `ties` question with a real tie, because a one-row answer can't catch a model that ignores ties.

**Running it:**

```powershell
python -m eval.run_eval                                       # dev split, all features on
python -m eval.run_eval --no-few-shot --retries 0             # one feature off at a time
python -m eval.run_eval --ids d16 d18                         # debug a few questions
python -m eval.run_eval --repeats 3                           # ask each question 3 times, report the spread
python -m eval.run_eval --repeats 3 --pattern-examples        # add the worked examples for the hard patterns
python -m eval.run_eval --repeats 3 --pick-examples 3         # the 3 examples closest to each question
python -m eval.run_eval --repeats 3 --rank-values             # value suggestions closest in meaning first
python -m eval.run_eval --split test                          # first held-out set (already used)
python -m eval.run_eval --split test2                         # second held-out set (already used, 54%)
python -m eval.run_eval --split test3 --repeats 3             # third held-out set (already used, 60%)
python -m eval.run_eval --no-shape-check                      # turn the shape check off
python -m eval.run_eval --split chinook --repeats 3 --no-few-shot --num-ctx 8192   # the Chinook database
python -m sqlagent.spider                                     # download the Spider databases, rebuild the sample
python -m eval.run_eval --split spider-dev --repeats 3 --no-few-shot                 # Spider, tuning half
python -m eval.run_eval --split spider-test --repeats 3 --no-few-shot --select-tables 5   # held-out half, 5 tables shown
python -m eval.table_recall                                   # does table selection keep the tables each answer needs?
python -m eval.run_eval --votes 5                             # majority vote of up to 5 queries per question
python -m eval.run_followups --repeats 3 --handling turns     # the first 20 follow-up conversations, as first measured
python -m eval.run_followups --split test --skip-alone --handling both   # 30 held-out follow-ups, as measured (already used)
python -m eval.run_followups --topic-change                   # ordinary questions asked after an unrelated one
python -m eval.run_it                                         # follow-ups with "it": the looked-up row against the rewritten question
python -m eval.run_it --set list --handling answer answer+drop   # follow-ups about a list, with and without the earlier "Return their names."
python -m eval.run_it --set each --handling answer+drop answer+drop+more   # "each of them" and "their members", before and after
python -m eval.run_unanswerable                               # questions with no answer in the data, and wrong warnings
python -m eval.run_fallback                                   # the 7B on the questions where every 3B query failed
python -m eval.run_elsewhere                                  # values looked up in the wrong column, with and without the hint
python -m eval.errors                                         # every held-out miss, by cause
python -m eval.summarize                                      # Markdown table of all runs
```

Each run saves every question's SQL, attempts, timing and verdict to `eval/results/<run>.jsonl`, so wrong answers can be read one by one.

## Results

qwen2.5:3b on a laptop CPU (Ryzen 7 4750U, 16 GB RAM, no GPU), temperature 0, fixed seed.

| Run (dev split, 20 questions) | Accuracy | Easy | Medium | Hard | Queries that ran | Fixed by a retry | Median s/question |
|---|---|---|---|---|---|---|---|
| Baseline: schema only, no retries | 65% | 100% | 88% | 0% | 80% | – | 5.6 |
| All features on (value hints, 3 sample rows, few-shot, 2 retries) | **90%** | 100% | 88% | 83% | 100% | 3 | 7.1 |

All of the gain is on hard questions (0% → 83%). Four of the baseline's seven misses were queries that failed to run; with retries every query runs, and three answers were fixed by feeding the error back. The two remaining misses are both logic errors, not syntax errors: grouping customers by name instead of id (the example in the [README](../README.md#why-measure)), and listing every month instead of only the tied top months.

### Which features matter (ablations)

Each run starts from the full setup and switches one feature off (or, last row, one extra feature on). Dev split, 20 questions, so **one question is 5 points**.

| Change from the full setup | Accuracy | Change | Questions that changed |
|---|---|---|---|
| Full setup | 90% | – | – |
| No retries | 75% | **−15** | d09, d15, d16: a wrong column name (`o.quantity`, `c.category_name`) that one retry fixes |
| No few-shot examples | 75% | **−15** | d09 (a nonsense rating formula), d16 (grouped customers by name), d18 (a query that fails 3 times) |
| No sample rows | 85% | −5 | lost d09 and d10 (counted customers *with* orders instead of without); gained d07 |
| No value hints | 95% | +5 | gained d07, nothing lost |
| Also retry on empty results | 90% | 0 | no query returned no rows, so it never triggered |

What this shows:

- **Retries and few-shot examples clearly matter.** Each is worth 3 questions, and the reason is visible in every changed answer: retries fix wrong column names from the error message alone; the examples teach the joins through `order_items` and grouping by id.
- **Sample rows probably help** (2 questions gained, 1 lost).
- **d07 is a coin flip.** Whether the model groups customers by id or by name changes with small prompt edits that have nothing to do with it (it came out right when *either* sample rows or value hints were removed). So the +5 for removing value hints is noise, not evidence against them.
- **Value hints show no benefit here, because no dev question needs them.** Every value the questions use ('delivered', 'Egypt', 'Books') can be guessed from the question. That's a gap in the benchmark, not proof the feature is useless. Next: add questions whose wording differs from the stored value ("customers in the US" when the data says 'United States', "kitchen products" for 'Home & Kitchen') before deciding whether to keep it.

### Does the model need to see the stored values?

The 10 dev `value` questions (d21–d30), run three ways. Value hints list every value of a short text column; sample rows show the first 3 rows of each table, which also shows some values.

| Setup | Accuracy |
|---|---|
| Neither value hints nor sample rows | 40% |
| Sample rows only | 60% |
| Sample rows and value hints (the full setup) | **70%** |

- **Seeing real values matters: +30 points.** Without them the model guesses `country = 'US'` and `name = 'Kitchen'`, and those queries run fine and return 0.
- **Sample rows did most of it here**, in two ways. The first 3 categories happen to include 'Home & Kitchen'. The first 3 customers don't include the US, but they show 'Egypt' and 'Canada', and seeing full country names was enough for the model to write 'United States' instead of 'US'. On a bigger database most values wouldn't appear in 3 rows, and value hints would have to do that job.
- **The value hints' own +10 is not a value fix.** The question it flipped (d22, "sent back") was wrong without hints because the model joined `order_items` and counted items instead of orders, a counting mistake, not a value mistake.
- **What's left is synonyms.** With 'Beauty' and 'Clothing' listed in the prompt, the model still writes `name = 'Cosmetics'` and `LIKE 'Apparel%'`. Retries can't help, because the query runs: it just matches nothing. d30 is a logic error (it ignored "have placed at least one order").

Decision: keep both features on, and fix the synonym problem with a value check (next section).

### The value check

All 30 dev questions with the value check on. It doesn't change the first attempt, so every difference comes from a question where it fired.

| Dev split, 30 questions | All | `value` questions (10) |
|---|---|---|
| Without the value check | 83% | 70% |
| With the value check | **90%** | **90%** |

It fired on exactly 2 of the 30 questions, both real mistakes, and the model fixed both on the next try:

```text
d25  categories.name = 'Cosmetics' matches no rows. Its values are: 'Beauty', 'Books', 'Clothing', ...
     -> WHERE c.name = 'Beauty'
d29  categories.name LIKE 'Apparel%' matches no rows. Its values are: 'Beauty', 'Books', 'Clothing', ...
     -> WHERE c.name LIKE 'Clothing%'
```

There were no false alarms on the other 28 questions, and the cost is one extra model call on the 2 questions where it fired (7 s and 17 s more). It's now on by default (`--no-value-check` turns it off). The 3 remaining dev misses are logic errors that no value check can see: grouping customers by name (d07), not keeping only the tied top months (d20), and ignoring "have placed at least one order" (d30).

#### Is the fix repeatable?

Building the web app turned up a problem the single benchmark run hid. Asked about cosmetics in the app, the model went from 'Cosmetics' to **'Toys'** after the value check. So I repeated three questions 10 times each with the default settings:

| Question | First attempt | Category after the value check |
|---|---|---|
| What is the average rating of cosmetics products? | 'Cosmetics' 10/10 | 'Beauty' 9, 'Toys' 1 |
| … Round to 2 decimals. (d25, the benchmark wording) | 'Cosmetics' 10/10 | 'Beauty' **1**, 'Toys' 9 |
| What is the most expensive cosmetics product? (t28) | 'Cosmetics' 10/10 | 'Beauty' 10 |

- **The first attempt is repeatable; the retry isn't.** Even at temperature 0 with a fixed seed, the longer retry conversation doesn't come out the same every time on this CPU setup.
- **What was asked just before matters.** Re-recording the demo in December, the cosmetics question (t28) sometimes got 'Beauty' on the first try. In 10 runs that varied what was asked before, that happened in all 4 that came right after the same question, and in none of the 6 that came after another one, where the check had to step in. The likely reason is that Ollama keeps the last prompt in its cache. It isn't the whole story: a run and a recording before those went the other way. The final answer was right in all 10.
- **The check itself is reliable:** it caught 'Cosmetics' in all 30 runs. What varies is whether the model then picks the right value from the list.
- **d25 counted as fixed in the benchmark run, but that was most likely the lucky 1-in-10 outcome.** So the value check's +7 points on dev is partly luck. A single run per question overstates how stable retries are, and the next benchmark improvement should run each question several times and report the spread.
- **An idea to try:** rank the suggested values by meaning instead of alphabetically (for example with the local `nomic-embed-text` embedding model), so 'Beauty' comes first for 'Cosmetics'.

### Held-out test split: 80%

The 30 test questions, run once with the final settings after all the decisions above were made on dev. Nothing was changed after seeing these results.

| Split (30 questions each) | All | Easy | Medium | Hard | `value` questions |
|---|---|---|---|---|---|
| dev (used for tuning) | 90% | 100% | 85% | 83% | 90% |
| **test (held out)** | **80%** | 90% | 100% | **38%** | 90% |

- **The features carried over.** Retries fixed a wrong column name (t06). The value check fired twice ('Cosmetics' → 'Beauty', 'Kitchen' → 'Home & Kitchen'), both real mistakes, both fixed, and there were no false alarms.
- **Hard questions didn't carry over: 83% on dev, 38% on test (3 of 8).** The dev hard questions shaped the few-shot examples; the test ones need patterns the examples don't show. All 5 hard misses are logic errors in queries that ran:

| Question | What the model did |
|---|---|
| t11: who wrote the most reviews, ties included | listed all 169 reviewers instead of only the tied top 2 (the same mistake as d20 on dev) |
| t13: % of orders returned, to 1 decimal | right percentage, but didn't round (7.5625 instead of 7.6) |
| t14: customers who ordered in both 2023 and 2024 | the condition reduces to "ordered in 2024" |
| t17: average units per order | averaged per order *item*, not per order |
| t18: customers whose first order was cancelled | took the lowest order ID as the first order, though the question defines first by date |

- **The one easy miss is a meaning error:** "on their way" became `status = 'pending'` instead of `'shipped'`. The value check can't catch it, because 'pending' is a real value.

So the main weakness is multi-step logic (ties, sets, level of aggregation), not SQL syntax or values. The next things to try are few-shot examples for those patterns, and a larger model. Any change will be decided on dev and then needs a new held-out set, because these 30 test questions have now been seen.

### Which model? Accuracy against speed

All 60 questions with the same default settings, on the same laptop CPU. No settings were changed for any model. The settings were tuned with qwen2.5:3b, which may favor it slightly.

| Model | Size | All 60 | dev | test | Hard (14) | `value` (20) | Median s/question | Whole benchmark |
|---|---|---|---|---|---|---|---|---|
| llama3.2:3b | 2.0 GB | 77% | 80% | 73% | 50% | 75% | 11.4 | 16 min |
| qwen2.5:3b | 1.9 GB | 85% | 90% | 80% | 57% | 90% | **6.0** | **9 min** |
| qwen2.5:7b | 4.7 GB | **92%** | 97% | 87% | **64%** | **100%** | 12.6 | 19 min |

- **qwen2.5:7b is the most accurate, at about twice the time:** +7 points over qwen2.5:3b, and it got every `value` question right. It rarely needed a retry (1 question, against 8 for the 3B).
- **qwen2.5:3b is the best trade-off on a laptop:** 85% in half the time. It stays the default.
- **llama3.2:3b is both slower and less accurate than qwen2.5:3b.** Its typical mistake is using the wrong column: `products.name = 'Clothing'` for a *category*, or `category_id = 1` with a comment saying Beauty. It ignored the value check's suggestions in those cases too.
- **Some questions no model gets right.** All three miss the same 4: ties (d20, t11), averaging per order rather than per item (t17), and "first order by date" (t18). qwen2.5:7b also misses "ordered in both years" (t14). A bigger model alone doesn't fix multi-step logic, so that's where the agent's design has to improve next.

**A coding model of the same size?** Tried later, on the tuning sets with the default settings: qwen2.5-coder:3b, one run, against the average of 3 runs for qwen2.5:3b.

| | qwen2.5:3b | qwen2.5-coder:3b | Hard questions |
|---|---|---|---|
| Shop dev (45) | **76%** | 69% | 64% → 29% |
| spider-dev (100) | 77% | **83%** | 64% → 57% |

Over both sets it got 16 questions right that qwen2.5:3b gets wrong, and 13 wrong that it gets right, so there is no clear winner. It's better on Spider's easy and medium questions and worse on hard ones, mostly at the known weak spot: it averaged over order *items* instead of orders (d17) and took the largest item for the largest order (d38). The checks and examples were tuned with qwen2.5:3b, which may favor it on the shop. A switch needed a clear lead on both sets, so qwen2.5:3b stays the default, and no held-out set was used.

### Starting point for the next round: 45 dev questions, 3 runs each

Before trying fixes for the hard patterns, I measured where they start, on all 45 dev questions including the new practice questions d31–d45. Each question was asked 3 times (`--repeats 3`), so a change can later be told apart from luck. Settings unchanged, qwen2.5:3b.

| Dev split, 45 questions | Accuracy |
|---|---|
| Mean of 3 runs | **71%** |
| Single runs | 71%, 71%, 71% |
| Right in all 3 runs / wrong in all 3 / mixed | 32 / 13 / **0** |

| Pattern (questions) | `value` (10) | `sets` (5) | `per-group` (5) | `ties` (4) | `first-last` (3) | `ratio` (2) |
|---|---|---|---|---|---|---|
| Accuracy | 90% | 80% | 60% | 25% | **0%** | **0%** |

- **This time every question gave the same verdict in all 3 runs.** The variation seen earlier comes from value-check retries; here only a few questions needed a retry, and those came out the same each time. So the spread doesn't hide a better or worse agent, and 71% is the starting point. Settings will still be compared over 3 runs, since a change that triggers more retries can bring the variation back.
- **The drop from 90% (30 questions) to 71% is the new practice questions:** 10 of the 15 are always wrong. They were written to target the patterns the held-out run showed as weak, so they work as intended.
- **The 13 always-wrong questions are almost all logic errors in queries that run:**

| Pattern | Question | What the model did |
|---|---|---|
| ties | d20, d31, d32 | `LIMIT 1 OFFSET 1` for "second-highest, ties included"; compared every customer's review count with the top 5-star count |
| sets | d35 | 8 products instead of 6 for "ordered from France but never from India" |
| per-group | d39, d40 | `orders.quantity` (the column is on `order_items`), still wrong after 2 retries; counted orders per customer instead of customers |
| first-last | d41, d42, d43 | "exactly one order in 2024" for "first ever order in 2024"; dropped the 5-star filter; `MAX(order_id)` instead of latest by date |
| ratio | d44, d45 | the share of customers who *did* order; a misplaced `CAST(...)` that 2 retries didn't fix |
| other | d07, d30 | grouped customers by name (the known coin flip); ignored "have placed at least one order" |

- **Time:** 39 minutes, a median of 11.7 s per question. Another model was running on the same CPU for part of the run, so the times are higher than in the tables above; the answers aren't affected.

### Worked examples for the hard patterns: no net gain

Four more worked examples, one per weak pattern, added after the three basic ones (`--pattern-examples`): `DENSE_RANK()` for "the most / the second-highest, ties included", `ROW_NUMBER() OVER (PARTITION BY ...)` for "latest by date", `ROUND(100.0 * SUM(CASE ...) / COUNT(*), 1)` for percentages, and totals per group in a subquery before averaging. Each uses a subject no benchmark question asks about, and tests check that none of them returns a benchmark answer.

| Dev split, 45 questions, 3 runs each | All | `per-group` (5) | `ratio` (2) | `ties` (4) | `first-last` (3) | `sets` (5) | `value` (10) |
|---|---|---|---|---|---|---|---|
| Baseline | **71%** | 60% | 0% | 25% | 0% | **80%** | **90%** |
| With the pattern examples | 70% | **93%** | **50%** | 25% | 0% | 33% | 77% |

- **They helped where the example matches the question's shape.** Per-group answers now total per customer or per order first (d39, d40 fixed in every run), and d45 now computes its percentage without a broken `CAST`.
- **They hurt other questions as much.** Simple set questions broke: "never placed an order" became `COUNT(DISTINCT customer_id) FROM orders` (d10), and "never written a review" became `NOT IN` the same table (d34). The value check's fixes stopped working: after the check listed the real categories, the model picked 'Toys' for cosmetics in every run (d25). Answers fixed by a retry fell from 6 per run to 2.3, and 4 questions became flaky.
- **The ranking pattern wasn't picked up.** d33 ("second-highest") tried `LIMIT 1 UNION ALL ... OFFSET 1` instead of the `DENSE_RANK()` shown; first-last stayed at 0%.
- **Not a context problem:** the prompt grows from 1,361 to 1,803 tokens, well inside the 4,096-token window.

So a 3B model doesn't learn a general pattern from one example; every example shifts how it answers *all* questions. Decision: keep the examples off by default.

### Using embeddings: ranked value suggestions, examples picked per question

Two uses of the local `nomic-embed-text` embedding model ([sqlagent/embed.py](../sqlagent/embed.py)), each tried on its own against the same baseline:

- **`--rank-values`:** the value check still lists every value, but closest in meaning first. Checked before the run, it put the right value first in all 11 cases tried ('Cosmetics' → 'Beauty', 'Apparel' → 'Clothing', 'sent back' → 'returned', 'Britain' → 'United Kingdom').
- **`--pick-examples 3`:** instead of a fixed set, show the 3 of the 7 worked examples (basic and pattern ones) closest to the question, so the prompt is no longer than the baseline's. A percentage question gets the percentage example; a set question no longer sees the ranking one.

| Dev split, 45 questions, 3 runs each | All | `per-group` (5) | `ratio` (2) | `ties` (4) | `first-last` (3) | `sets` (5) | `value` (10) | Questions that changed |
|---|---|---|---|---|---|---|---|---|
| Baseline | **71%** | 60% | 0% | 25% | 0% | **80%** | **90%** | – |
| Ranked value suggestions | 69% | 60% | 0% | 25% | 0% | 80% | 80% | 1 |
| 3 examples picked per question | 70% | 40% | **100%** | **50%** | **33%** | 20% | 83% | 14 |
| All 4 pattern examples (previous section) | 70% | **93%** | 50% | 25% | 0% | 33% | 77% | 14 |

- **Ranking the values changed one answer, for the worse, and not because of the ranking.** On d29 the list now started with 'Clothing', but the model repeated its `LIKE 'Apparel%'` query unchanged, which the agent reads as "no match is the right answer". The question it was meant for (d25, 'Cosmetics') was already right in every baseline run. The ranking is correct; the 3B model just doesn't reliably act on it.
- **Picking examples moved the gains around again.** Every pattern that got its matching example improved (ratio 0% → 100%, ties 25% → 50%, first-last 0% → 33%). But the model copies details from whatever it's shown: d38 inherited the sales example's `'2024-03'` filter, and set questions that lost the basic join examples broke ("never placed an order" became `COUNT(DISTINCT customer_id) FROM orders`).
- **Three prompt changes, three results within 2 points of the baseline, 14 questions flipping each time.** For this model, the worked examples decide which questions it gets right more than how many. Averaged over 45 questions, that churn cancels out.

Decision: keep both off by default; the defaults stay as they were. None of these experiments saw test2, which was then run once with the default settings (next section).

### Second held-out set (test2): 54%

The 30 test2 questions, run once after all the work above, with the default settings (the same as for the first held-out set). Each question was asked 3 times. test2 was written to target the weaknesses the first held-out set showed, so it's harder: 14 of its 30 questions are hard, against 8 in test.

| Split | All | Easy | Medium | Hard | `value` | Single runs |
|---|---|---|---|---|---|---|
| dev, 45 questions (tuned on) | 71% | 100% | 65% | 57% | 90% | 71%, 71%, 71% |
| test, 30 (held out, run once earlier) | 80% | 90% | 100% | 38% | 90% | one run |
| **test2, 30 (held out)** | **54%** | 83% (6) | 70% (10) | **31%** (14) | 80% (5) | 57%, 53%, 53% |

| test2 by pattern | `ties` (3) | `first-last` (2) | `per-group` (6) | `ratio` (2) | `sets` (4) |
|---|---|---|---|---|---|
| Accuracy | **0%** | **0%** | 17% | 50% | 58% |

16 questions were right in all 3 runs, 13 wrong in all 3, and 1 (n21) right once. Every wrong answer but one is a query that runs and means something else:

| Pattern | Question | What the model did |
|---|---|---|
| ties | n17, n19 | listed every group, sorted, instead of only the top one(s) |
| ties | n18 | found the customers with the fewest orders, then grouped them by country, instead of counting orders per country |
| per-group | n08 | one count per order (59 rows) instead of counting the orders |
| per-group | n13 | averaged item *quantities* instead of the number of lines per order |
| per-group | n24 | `SUM(quantity) / COUNT(DISTINCT order_id)`: the right idea, but SQLite divides whole numbers as whole numbers, so the decimals are lost |
| per-group | n25 | grouped by customer only, ignoring "within one calendar month" |
| per-group | n30 | every year-category pair instead of the top category per year |
| first-last | n26 | the highest returned order per customer, not whether the latest order was returned |
| first-last | n27 | a PostgreSQL cast (`::numeric`) that 2 retries didn't fix, and every order instead of the first |
| ratio | n28 | counted order *items* instead of orders, and didn't round |
| sets | n12 | used order dates for "signed up in 2024", which made the result empty |
| value | n06 | "not sent out yet" became every status except the four it excluded, so 'shipped' instead of 'pending' |

What this shows:

- **The weak spots found on the first held-out set are real and general.** Each one shows up again on new questions about different subjects: ties 0%, first-last 0%, per-group 17%. Easy and `value` questions held up (83% and 80%).
- **The retries and the value check found nothing to fix:** 0 answers fixed by a retry. The value check never fired, because the model spelled every value correctly; the one value miss (n06) picked a real value that means the wrong thing.
- **54% is the honest score for multi-step questions with a 3B model.** The prompting experiments above couldn't move it on dev, and on dev the same patterns are just as weak (ties 25%, first-last 0%). Closing the gap would need a bigger model (qwen2.5:7b scored 64% on the first held-out set's hard questions against 38%) or a different agent design, such as a step that checks the result's shape against the question ("the most" should return one row, unless there's a tie). That shape check was tried next.

test2 has now been run, so it counts as seen too, like test.

### The shape check: 76% on dev, 60% on test3

Many of test2's misses had the wrong *shape*: a sorted list of every city for "which city has the most customers", 59 rows for "how many orders contain more than 3 products". The shape check (step 6 in [How it works](#how-it-works)) catches that from the question's wording. Before it was switched on:

- **A third held-out set, test3, was written and committed first** ([`1d59386`](https://github.com/youssefmohammedex-code/text-to-sql-agent/commit/1d59386)), with test2's make-up on new subjects.
- **It never flags a right answer.** A test runs it on every reference answer of dev, test and test2 (105 questions). test3's answers were kept out of that test while the check was built; afterwards, it flags none of them either.
- **On the saved runs it would have flagged 7 answers, all wrong:** d20, d40, t11, and n08, n17, n18, n19 from test2.

| 3 runs each | Without the check | With the check | Questions where it fired |
|---|---|---|---|
| dev, 45 questions (decided on) | 71% | **76%** | d20, d40: fixed in every run |
| **test3, 30 (held out)** | 58% | **60%** | m27: fixed in 2 of 3 runs |

The settings were fixed on dev, then test3 was run once each way. (The commit with those settings, [`4e7580c`](https://github.com/youssefmohammedex-code/text-to-sql-agent/commit/4e7580c), was made a few minutes after the test3 run had started, because the first commit attempt failed; no result had been seen and the code was the same.)

- **When it fires, it works.** In every case it fired on a wrong answer, and the model's next query fixed it, except for one run of m27 where the corrected query hit an "ambiguous column name" error twice and ran out of retries. It never fired on a right answer, so it costs nothing when it doesn't help.
- **On test3 it rarely had anything to catch.** The ties mistakes went the other way: `LIMIT 1` or the wrong maximum returned *one* row where 2 or 4 tie (m17, m19), and one row might be right, so a shape check can't tell. Most other misses are a single number computed the wrong way (an average of ratings for "average number of reviews", a percentage divided by 100), which has the right shape.
- **One pattern it could catch next:** m24 ("how many customers spent more than 3000") returned *no* rows. A count always has one row, so an empty result for a one-answer question is always wrong. That rule was added afterwards and measured on a new database (next section).

Decision: the shape check stays on by default (dev +5, test3 +2, no false alarms). The biggest remaining gap is logic that has the right shape, which needs a stronger model (qwen2.5:7b) rather than more checks.

### A second database the agent was never tuned on: Chinook, 60%

Everything above was built and tuned on one database, which I generated myself. To check the agent wasn't fitted to it, I ran it on [Chinook](https://github.com/lerocha/chinook-database), a well-known sample database of a digital music store (11 tables: artists, albums, tracks, playlists, customers, invoices, employees), by Luis Rocha under an MIT-style license. `python -m sqlagent.chinook` downloads release v1.4.5 and checks its SHA-256; the file isn't in this repository.

[eval/chinook_questions.jsonl](../eval/chinook_questions.jsonl) has 30 questions with test3's make-up (the same pattern tags; 6 easy, 11 medium, 13 hard), written and committed ([`7d6d58d`](https://github.com/youssefmohammedex-code/text-to-sql-agent/commit/7d6d58d)) before the agent was run on Chinook. Two settings differ from the shop runs, both decided before any run:

- **No worked examples.** All three are about the shop's tables (orders, Toys, reviews); on a music store they would mislead.
- **An 8,192-token context window instead of 4,096.** Chinook's schema prompt is about 3,700 tokens: with the value hints and sample rows of 11 wide tables, it's three times the shop's. At 4,096 the first retry would overflow the window, and Ollama silently cuts the start of the prompt. `--num-ctx` sets it.

Setting up the run found a real bug: **the value check did nothing on Chinook.** The SQL parser lowercases names, the check looked them up as the schema spells them (`Customer.Country`), and every lookup silently missed. The shop database uses lowercase names, so no earlier result was affected. It's fixed, with a test on a CamelCase schema.

| 3 runs each, Chinook (30 questions) | All | Easy | Medium | Hard | Single runs |
|---|---|---|---|---|---|
| Without the shape check | 56% | 100% | 55% | 36% | 53%–57% |
| **With the shape check (the default)** | **60%** | 100% | 55% | **46%** | 53%–63% |
| For comparison: test3 on the shop database, same make-up | 60% | 100% | 82% | 23% | 60% |

- **The agent carries over to a database it was never tuned on: 60%, the same as on the shop's held-out test3,** without its worked examples. Easy questions are still 100%.
- **The value check fired on 3 questions** ('United States' when Chinook stores 'USA', 'Hip Hop' for 'Hip Hop/Rap'), and all three were right in every run. Before the case fix it couldn't have fired.
- **The shape check fired 7 times, always on a wrong answer,** and fixed c18 (a whole ranking for "which genre has the most tracks") and c29, each in 2 of 3 runs. It flags none of Chinook's 30 reference answers.
- **The empty-result rule fired once:** c17, "how many artists have no albums", returned no rows (`GROUP BY ... HAVING COUNT(*) = 0`). The check was right, but the model's retry didn't fix the query. So the rule is sound but gained nothing here.
- **What's new on Chinook is schema mistakes:** 4 of its 14 misses are SQL errors that both retries repeated, such as looking for `Milliseconds` on Album instead of Track, against 0–2 per held-out set on the shop database. A bigger schema with no worked examples is harder to navigate.

### Spider: a public benchmark, 64% on held-out databases

My own questions show what the agent does on questions I wrote. [Spider](https://yale-lily.github.io/spider) (Yu et al., 2018) is the standard public text-to-SQL benchmark, so a score on it can be compared. [sqlagent/spider.py](../sqlagent/spider.py) downloads the official dev questions (`xlangai/spider` on Hugging Face, CC BY-SA 4.0) and their 20 SQLite databases at pinned revisions, and checks every file's SHA-256. Nothing from Spider is in this repository except the 200 sampled questions.

- **Split by database, not by question.** The 20 databases are shuffled with a fixed seed into two halves of 10. 100 questions are sampled from each half: **spider-dev** for tuning, **spider-test** held out. No held-out question shares a database with the tuning half, so nothing learned about a schema carries over.
- **Difficulty is a proxy.** easy: one table, no `GROUP BY`; hard: a subquery, a set operation (`UNION`, `INTERSECT`, `EXCEPT`) or 3+ tables; medium: the rest. It isn't Spider's official hardness.
- **The same settings as Chinook:** no worked examples (they're about the shop), 3 runs per question.

| 3 runs each | All | Easy | Medium | Hard | Single runs |
|---|---|---|---|---|---|
| spider-dev (10 databases) | 77% | 89% | 66% | 64% | 77%–77% |
| **spider-test (10 other databases, held out)** | **64%** | 74% | 67% | 46% | 63%–65% |

Caveats, read before comparing these numbers with others:

- **Spider is public and old, so qwen2.5 has probably seen it in training.** Its questions and SQL have been on the web since 2018. My own question sets don't have this problem.
- **Spider's schemas are small:** 2 to 11 tables, about 300 to 1,400 prompt tokens. Chinook's 11 wide tables with value hints are about 3,700.
- **6 reference answers are wrong in a known way.** flight_2 stores its values with extra spaces ('Aberdeen ', ' APG'), and Spider's reference queries compare them without, so they return no rows. A model that handles the spaces gets marked wrong. I kept Spider's reference answers as they are.
- 200 of Spider's 1,034 dev questions, so one question is half a point on each half.

### Table selection: half the prompt, no gain

Every question gets the whole schema in its prompt. On a big database most of it is noise, and it costs time. With `--select-tables K`, [sqlagent/tables.py](../sqlagent/tables.py) shows the model only the K tables most relevant to the question, plus any table that links two of them (the bridge in a many-to-many join). Each table is scored by:

- the embedding similarity between the question and a short description of the table (its name, columns and a few of its values);
- a bonus when the question names the table or one of its columns;
- a bonus when a word in the question is one of the table's stored values ("North Carolina" pulls in addresses).

The value bonus came from reading the misses: at first every dropped table held a value the question named. **K was chosen on recall alone, before any model run:** the share of questions whose reference query uses only tables that were kept ([eval/table_recall.py](../eval/table_recall.py), no model needed). On the tuning set (spider-dev's databases and the shop), K=5 kept every needed table, at 5.4 of 11 tables shown on the largest database.

On the held-out databases (`python -m eval.table_recall --final`, run once):

| K=5 | Questions where it cuts tables | Recall | Tables shown |
|---|---|---|---|
| Spider, the 10 held-out databases | 174 | 100% | 5.5 of 6.9 |
| Chinook | 30 | 93% | 5.2 of 11 |

Accuracy, 3 runs each:

| | Without selection | With selection (K=5) | Schema prompt saved |
|---|---|---|---|
| spider-dev | 77% | 77% | |
| spider-test (held out) | 64% | 65% | 9% |
| Chinook (seen before) | 60% | **49%** | 51% |

- **On Spider it changes nothing:** most of its databases have 5 tables or fewer, so there is little to cut. 2 of 100 dev questions changed, in opposite directions.
- **On Chinook it halves the schema prompt (8,800 to 4,400 characters) but costs 11 points.** 10 questions changed: 3 better, 7 worse. **None of the 7 losses is a missing table.** In c08 the Genre table and its rows were in the prompt, the value check even listed 'Hip Hop/Rap', and the model still wrote 'Hip-Hop' twice. In c13 it counted tracks missing from playlists instead of from invoice lines, with both tables shown. The 3B model is sensitive to its prompt: change the context and different questions break. This is the same pattern as the prompting experiments above.
- **It's not faster either.** The run took 18 minutes instead of 21, but the median question went from 7.0 s to 8.3 s. A shorter prompt is cheaper to read, but it changes with every question, so Ollama can't reuse the previous one from its cache.
- **So it stays off (`select_tables=0`, the default).** Recall shows the selection itself works; a 3B model doesn't get better from a shorter, more focused prompt. It may still be needed for a database whose schema doesn't fit the context window at all, which none of these do. Chinook had already been run before, so its number isn't held out.

### Majority vote: the model is consistently wrong, not randomly wrong

Some questions come out right in one run and wrong in the next, so a natural fix is to ask several times and keep the answer most attempts agree on. With `--votes N` the agent writes up to N queries, each with its own retries and checks:

- The first is the usual query (temperature 0). The rest are sampled at temperature 0.7, each with its own seed.
- Results with the same rows count as the same answer, in any order and whatever the columns are called.
- It stops as soon as one answer has a majority. A tie goes to the first query.

Each run also records what the first query alone would have scored (the agent without voting), and whether *any* query was right, which is the most a vote could reach.

| 5 votes, one run each | First query alone | **The vote** | Any query right | Queries per question | Seconds per question (mean) |
|---|---|---|---|---|---|
| Shop dev (45) | 76% | **73%** | 80% | 3.6 | 41 (about 4× slower) |
| spider-dev (100) | 78% | **79%** | 82% | 3.4 | 32 |

- **The most voting could reach is only 4 points above the first query.** On 79 of 100 Spider questions, all the queries returned the same result. When the 3B model gets a question wrong, its other attempts mostly make the same mistake.
- **When the right answer did come up, the vote often lost it.** Across both sets, the vote fixed 3 questions and broke 3: a right first query outvoted by wrong ones that agreed with each other (d37 on the shop, sd060 and sd066 on Spider).
- **So it stays off (`votes=1`, the default).** It costs 3 to 4 times the time for no gain. I didn't spend the held-out spider-test on it, because only changes that are kept get a held-out run.

**A bug the voting runs found.** On sd069 ("which address holds the most students"), qwen2.5:3b writes `SELECT address_id, line_1, line_2, line_3, ...` and never stops: Ollama has no limit on reply length by default. In the Spider baseline that reply grew to 65,000 characters and took about 1.5 hours per try. The baseline's accuracy is unaffected, but it took 5 hours instead of 40 minutes. Replies are now capped at 1,024 tokens, three times the longest real query in all saved runs (about 350 tokens), so the cap changes no earlier result. A cut-off reply is broken SQL, which the retry loop already handles. A 10-minute timeout per request, retried once, is a second safety net.

### Follow-up questions: 70%, against 5% without the conversation

In a conversation people don't repeat themselves: after "How many orders were placed in 2024?" they ask "What about 2023?". The agent now takes the earlier turns, each question with the SQL that answered it, and puts them in the prompt before the new question. (This section is the first version, `--handling turns`; the next one improves on it.)

[eval/followup_questions.jsonl](../eval/followup_questions.jsonl) has 20 two-turn conversations on the shop database, written and committed ([`96bb3bd`](https://github.com/youssefmohammedex-code/text-to-sql-agent/commit/96bb3bd)) before any of the follow-up code. They cover five kinds of follow-up:

- **change-filter:** "What about 2023?", "And from France?"
- **narrow:** "Which of them signed up in 2024?"
- **refer-back:** "Which category is it in?"
- **change-measure:** "And the lowest?"
- **reorder:** "Sort them from cheapest to most expensive."

A test checks that no follow-up's answer equals its first question's, so repeating the first query can't pass. Writing that test caught two of my questions whose answers were the same.

[eval/run_followups.py](../eval/run_followups.py) asks each follow-up three ways:

- **alone**, as the agent worked before;
- **after its own answer** to the first question, as in the app;
- **after the reference answer**, which measures the follow-up step by itself.

3 runs each:

| | All | change-filter | narrow | refer-back | change-measure | reorder |
|---|---|---|---|---|---|---|
| Follow-up asked alone | 5% | 0% | 0% | 0% | 25% | 0% |
| **After the agent's own first answer** | **70%** | 80% | 60% | 25% | 100% | 100% |
| After the reference first answer | 80% | 100% | 80% | 50% | 75% | 100% |

The first questions themselves were right 95% of the time. Every question gave the same verdict in all 3 runs.

- **Follow-ups need the conversation:** asked alone, only one of the 20 can be answered (f15, "the average rating per category instead", which says everything it needs).
- **Changing a filter, the measure or the order works almost every time.** These are small edits to the earlier SQL.
- **"Of them" and "it" are the weak spot.**
  - Narrowing sometimes drops the earlier filter: "How many of them have no comment?" after the 1-star reviews counted every review with no comment.
  - Referring back works half the time at best: "How many times has it been ordered?" after the product with the most stock grouped all products by name instead.
- **The worked examples leak into the conversation.** In f12, "What is their average rating?" after the Toys products, the model filtered on customers from Canada in every run. Canada comes from one of the three worked examples, which reach the model the same way the conversation does: as earlier questions with their SQL. The model can't tell them apart.
- **A wrong first answer costs 10 points** (80% → 70%), and one follow-up is ambiguous: "What was the total revenue?" (f16) was answered both with and without cancelled and returned orders, so it's right or wrong depending on the run.

### "Of them" and "it": 80% instead of 67% on held-out follow-ups

The weak spots above got their own round. First I wrote 44 more conversations and committed them ([`e8d965f`](https://github.com/youssefmohammedex-code/text-to-sql-agent/commit/e8d965f)) before any fix: 14 for tuning, which with the first 20 makes 34, and 30 held out. 20 of the held-out ones are "of them" (narrow) or "it" (refer-back) questions. For those, a test checks that a query that ignores the earlier question gets a wrong answer.

Five ways to ask a follow-up, on the 34 tuning conversations, after the agent's own first answer:

| | All (34) | "of them" (12) | "it" (11) |
|---|---|---|---|
| As before: worked examples, then the conversation, as earlier questions | 22 | 7 | 5 |
| Worked examples moved to the system prompt, so only the real conversation comes before the question | 26 | 10 | 6 |
| The same, with the previous question and query repeated and a rule to keep its filters | 26 | 12 | 5 |
| Only the follow-up rewritten as a full question, without the conversation | 28 | 10 | 7 |
| **Rewritten question and real conversation, examples in the system prompt** | **29** | **12** | **7** |

In the last two, the model first turns "How many of them are from Brazil?" into "How many customers who signed up in 2023 are from Brazil?" ([sqlagent/followup.py](../sqlagent/followup.py)), in a call of its own with examples from a small library database. When the rewrite loses a condition, the original question and the earlier SQL are still there to correct it.

**The version that won here did real harm elsewhere.** People also change the topic in the middle of a conversation. I asked each of the 45 dev questions right after an unrelated one (`--topic-change`):

| | Right after an unrelated question |
|---|---|
| As before | 76% |
| Rewriting every question | **51%** |

The model worked the old question into the new one, or repeated the old one: "How many customers live in the US?" became the previous question about cancelled orders. So a wording rule now decides: a question is rewritten only if it has words such as "of them", "it", "that city" or "what about". Every other question is asked exactly as before, which brings back the 76%. The rule flags none of the 225 shop, Chinook and unanswerable questions and 2 of the 200 from Spider. It misses 2 of the 34 tuning follow-ups, which were right without a rewrite.

The held-out conversations, run once per version, with the code committed first:

| Held out (30) | Before | Now |
|---|---|---|
| **After the reference first answer** | 67% | **80%** |
| **After the agent's own first answer** | 63% | **70%** |
| "of them" (10), own first answer | 80% | **100%** |
| "it" (10), own first answer | 20% | 30% |
| The other 10, own first answer | 90% | 80% |

- **"Of them" is fixed:** 10 of 10 after either first answer.
- **"It" is still weak** ([improved later](#it-looked-up-in-the-earlier-answer-27-of-33-held-out-instead-of-22)). The rewriting usually works; the full question is what's too hard for the model. "How many reviews does the most expensive product in the Books category have?" is the right question, and the query for it is wrong.
- **After its own first answer, the gain is small, and part of it is luck.** It went from 19 to 21 right: 4 follow-ups gained, 2 lost. One of the 4 (h12) was gained because the agent got the *first* question right this time, which this change doesn't touch. The reference row doesn't have that problem: 7 gained, 3 lost.
- **What it broke:** "And the year after?" was rewritten as both questions in one, and the query returned both years.
- **Cost:** a follow-up takes 17 s instead of 7 s (median), because of the extra call and because Ollama has to read both prompts again each time.
- The app and the command line show the rewritten question ("Understood as: ..."), so a misreading is visible.

### Questions the database can't answer: 24 of 24 caught on the shop

Every benchmark above only asks questions that have an answer. Real users also ask for things the database doesn't hold, and a made-up answer is worse than none.

[eval/unanswerable_questions.jsonl](../eval/unanswerable_questions.jsonl) has 60 such questions, written and committed ([`ab11fdb`](https://github.com/youssefmohammedex-code/text-to-sql-agent/commit/ab11fdb)) before any of the check's code: 24 for tuning, 24 held out, and 12 on Chinook, also held out. There are three kinds:

- **attribute:** a detail that isn't stored ("What is the average age of our customers?");
- **entity:** a thing that isn't stored ("Which supplier provides the most products?");
- **outside:** not about the data, or a prediction ("Who is the president of France?").

| Unanswerable questions, one run each | Made up a result without the check | **Warned** | Still made up | SQL error, no warning |
|---|---|---|---|---|
| Shop, tuning (24) | 75% | 92% | 8% | 0% |
| **Shop, held out (24)** | 88% | **100%** | 0% | 0% |
| **Chinook, held out (12)** | 58% | **83%** | 8% | 8% |

A check that says no to everything would score 100% there, so the other half of the measurement is how often it doubts questions that do have an answer:

| Answerable questions | Wrongly doubted |
|---|---|
| Tuning: shop dev (45), follow-ups (20), spider-dev (100) | 2, 0, 12 |
| **Held out: shop test, test2 and test3 (90)** | **2** |
| **Held out: spider-test (100)** | **14** |
| **Held out: Chinook (30)** | **4** |

"Held out" here means not used for this check: the answerable sets had been run before for other features.

- **The examples in the check's prompt decide everything.** With instructions only, the 3B model caught all 24 tuning questions by saying no to almost anything: it also doubted 26 of the 45 normal ones. Asking after the SQL was written was worse (41 of 45). Eight worked examples on a small library database brought that down to 2.
- **Wrong doubts are common on databases it hasn't seen (12–14%),** mostly because the model misreads the schema ("there is no table named `country`" when there is one) or doubts a value it doesn't see in the sample rows. I tried four fixes on the tuning sets and kept none:

  | Change to the check | Caught (of 24) | Shop dev doubted (of 45) | spider-dev doubted (of 100) |
  |---|---|---|---|
  | **Kept: eight worked examples** | 22 | 2 | 12 |
  | Name the columns that hold the answer | 22 | 5 | 15 |
  | Say that the rows shown are only samples; a second look before saying no changed nothing | 21 | 3 | 15 |
  | Only doubt when a word of the question appears nowhere in the database | 21 | 2 | 8 |
  | Look the question's values up and tell the model where they are stored | 21 | 3 | 15 |

  The word rule was the only one that lowered the wrong doubts, but it needed a hand-made word list and was set off by typos in the questions.
- **So it warns instead of refusing.** The SQL is written with the same prompt as before, so the check can't make an answer worse: a wrong doubt costs the user one click.
- **What it misses is information that looks computable.** "How many days did it take for an order to be delivered?" passes because there are order dates, and "What is our profit?" because there are prices. On Chinook it missed the country of AC/DC and the stock of vinyl records.
- **Cost:** one more model call, about 2.5 s per question on the shop and 12 s on Chinook, where the schema is three times as long. The benchmarks above run without it (`answer_check=False`), so their times don't include it.

### Falling back to a bigger model: 14 of 53 failed runs fixed

qwen2.5:7b is more accurate than the 3B but about twice as slow, so the idea was to use it only when the 3B struggles. The question is how the agent knows. In the 1,035 saved 3B runs behind the tables above, 330 answers were wrong, and I counted what the agent itself could see:

- **Some check or error fired in 113 of the 330 wrong runs (34%).** The rest ran cleanly and looked fine, so nothing would have called the bigger model.
- **Every query failed in 64 runs (6%), and all 64 were wrong.** There the user gets an error and no answer.

So the fallback is narrow: the 7B is asked only when every query from the 3B failed. It starts from scratch, without seeing the failed queries, and gets its own retries. [eval/run_fallback.py](../eval/run_fallback.py) asks it just those questions, once each, and works out the new score from the saved runs.

| | Failed runs | Fixed by the 7B | Ran, but wrong | Failed again | Accuracy |
|---|---|---|---|---|---|
| Shop dev (tuning) | 6 | 0 | 6 | 0 | 76% → 76% |
| spider-dev (tuning) | 5 | 5 | 0 | 0 | 77% → 79% |
| **test2 (held out)** | 3 | 0 | 3 | 0 | 54% → 54% |
| **test3 (held out)** | 11 | 6 | 2 | 3 | 60% → 67% |
| **Chinook (held out)** | 6 | 2 | 4 | 0 | 60% → 62% |
| **spider-test (held out)** | 33 | 6 | 21 | 6 | 64% → 66% |
| **All held out** | **53** | **14 (26%)** | **30 (57%)** | **9 (17%)** | |

"Held out" means not used for this feature: these sets had been run before for others. The 53 runs are only 21 different questions, 7 of them fixed, so the percentages are rough.

- **The score can only go up, but that hides a cost.** A failed run already counts as wrong. For a user, though, an error is honest, and in 30 of 53 runs the 7B replaced it with a wrong answer that looks fine.
- **So its answers come with a warning.** The app and the command line say that every query from the 3B failed, that the 7B answered, and that the query needs checking. Of the held-out runs where the 7B gave an answer, 14 of 44 were right.
- **It's on by default when qwen2.5:7b is installed.** `--no-fallback` turns it off, and so does "None" in the app. The other results in this README are for the 3B alone.
- **Cost:** nothing on the 94% of runs where a 3B query ran. When it's needed, about 39 s more per question on average, and the 7B has to fit in memory (4.7 GB).

### Naming the column that holds the value: more fixed, but right answers broken

Trying the agent on two CSV files turned up a value check that made things worse. "How many child tickets were sold in Leeds?" was looked up as `Store_Name = 'Leeds'`, and the check answered with the list of store names, so the model picked a store in York. The database knew better: 'Leeds' is in `City`. So I tried a hint that says so: "stores.Store_Name = 'Leeds' matches no rows, but stores.City has the value 'Leeds'".

The saved runs couldn't show whether it helps: the check fired 203 times in them, but the value was in another column for only 9 questions, 8 of them already right. So I wrote 56 new questions ([eval/elsewhere_questions.jsonl](../eval/elsewhere_questions.jsonl)), committed before the hint: 26 for tuning and 30 held out, on different databases. 17 of them are traps, where the first query is right and the value is in another column by coincidence ("How many stores are named Leeds?" has the answer 0). [eval/run_elsewhere.py](../eval/run_elsewhere.py) asks each one in two ways: with the first query given, to measure the retry itself, and with the model writing its own, as in the app.

The first version broke 3 of the 8 tuning traps. After that the hint was left out when the question itself names the column or thing the query looked in ("stores named Leeds", "the Bulgarian commander"), and no tuning trap got a hint anymore. Then the held-out questions were run, once, 3 times each:

| Right answers, held out | Without the hint | With the hint |
|---|---|---|
| First query given, wrong column (63 runs) | 27 | **53** |
| First query given, traps (27 runs) | **27** | 17 |
| Model's own first query, wrong column (63 runs) | 42 | **45** |
| Model's own first query, traps (27 runs) | **21** | 12 |

- **It does what it was built for.** Told where the value is, the model fixed most of the wrong queries it was given.
- **But it breaks right answers, so it's off by default** (`AgentConfig.value_elsewhere`). The rule set beforehand was to keep it only if it made no other answers worse. The model is told to repeat its query if it already looks in the right column, and often doesn't: "How many cartoons did Steven Melching direct?" (none) became the ones he wrote.
- **The wording rule didn't carry over.** It matched every tuning trap and only 4 of the 9 held-out ones. It doesn't connect "direct" with `Directed_by`, doesn't see that a column called `Orchestra` holds names, and allows a hint to a column of the same name in another table.
- **The mistake is rarer than one bad example suggested.** Writing its own first query, the model got a hint on 2 of the 21 held-out wrong-column questions, and it helped on 1. Traps are a bigger share of these questions than of real ones, so the table shows that the harm is real, not how often it would happen.
- **The question that started this is still wrong**, for another reason. In these runs the model picked `City` by itself, but added up the ticket numbers instead of counting the tickets.

### "It" looked up in the earlier answer: 27 of 33 held out instead of 22

"How many reviews does it have?" after "What is the most expensive book?" needs two steps in one query: find the book, then count its reviews. The rewritten question is usually right, but the query for it is too hard for a 3B model. And the first step is already done: the agent has just found the book.

So now the earlier query is run again, the row it showed is found in its table, and the model gets it with its key next to the question: "The earlier answer was: name = '...' (the row of products with product_id = ...)". That needs no call to the model ([sqlagent/referent.py](../sqlagent/referent.py)). The key matters because names aren't unique: the shop has 220 customers and 190 different names, and the customer with the most orders has the same name as someone else. If the earlier answer isn't one thing (a list, a count), the question is rewritten as before.

I wrote 48 new conversations ([eval/it_questions.jsonl](../eval/it_questions.jsonl)) and committed them before the fix: 15 for tuning and 33 held out, on different databases except for two on the shop. Some are meant to break the idea: names that two rows share, conversations of three questions, and an "it" that isn't the earlier answer. The 21 "it" conversations from the earlier rounds joined the tuning set. After the agent's own first answer:

| Tuning (36) | Right | Median time |
|---|---|---|
| Rewritten as a full question (before) | 16 | 12.0 s |
| The looked-up row, without the conversation | 22 | 7.0 s |
| The looked-up row and the conversation | 24 | 4.6 s |
| **The same, and "return only what this question asks for"** | **26** | **4.5 s** |

The last line was added because the model sometimes found the right row and then returned the earlier query's columns again. Other kinds of follow-ups scored the same as before on the tuning set, and so did ordinary questions after a change of subject (34 of 45).

The rule, committed with the code before the held-out run: it becomes the default if it gets more of the held-out conversations right than before, after the agent's own answers. They were run once:

| Held out (33) | Before | Now |
|---|---|---|
| **After the agent's own first answer** | 22 | **27** |
| After the reference first answer | 22 | **28** |
| One thing (13), own first answer | 6 | **12** |
| A place or group (5), own | 5 | 5 |
| Shared names (3), own | 2 | 2 |
| Three questions (5), own | 3 | 3 |
| "It" is something else (4), own | **4** | 3 |
| Lists (3), own | 2 | 2 |
| Median time, own | 10.0 s | **3.6 s** |

- **It passed, so it's on by default.** All of the net gain is in the plain case it was built for.
- **33 conversations is a small set.** Seven were gained and two lost, which could still be partly luck. The tuning set points the same way.
- **What it broke:** "Which town is the branch with the most members in?", then "Who manages it?". "It" is the branch, but the earlier answer is the town, and the town has more than one branch. After the reference answers, two of the four conversations of this kind went wrong. The other loss is "Who conducts it?", answered with the orchestra's name again.
- **A wrong first answer is passed on.** The first answer was wrong in 6 of the 33. When it was right, the follow-up was right in 24 of 27, against 19 before.
- **Lists aren't helped.** "What is their average age?" after a list of singers still returns one row per singer. [Fixed in the next round](#return-their-names-left-out-when-it-no-longer-applies-26-of-30-held-out-instead-of-18).
- **One thing I changed after seeing the held-out questions, though not their results:** checking them showed that the wording rule missed "held there", "of their dogs" and "of its members", so I widened it. Both columns use the wider rule. It concerns three of the conversations; two were right both ways, and one (y02) is among the seven gained.
- The app and the command line show what "it" was taken to mean ("Taken from the earlier answer: ..."), so a misreading is visible.

### "Return their names" left out when it no longer applies: 26 of 30 held out instead of 18

"Which singers are from France? Return their names.", then "What is their average age?". The rewritten question was "What is the average age of the singers from France? Return their names.", so the answer was one row per singer. The instruction belongs to the first question, but the model copied it along.

Leaving it out every time would be wrong: "Which of them are older than 40?" still needs it. So it's left out only when the follow-up says itself what it wants (it starts with how, what, when, where or who). "Which of them...", "sort them", "what about..." and anything with "each" keep it. This is a wording rule in [sqlagent/followup.py](../sqlagent/followup.py), with no extra call to the model.

I wrote 48 new conversations ([eval/list_questions.jsonl](../eval/list_questions.jsonl)) and committed them before the fix: 18 for tuning and 30 held out, on different databases except for the shop. In 29 the follow-up asks for one number over the list; in the other 19 the instruction still applies. Seven list conversations from earlier rounds joined the tuning set.

The rule for keeping it was committed with the code before the held-out run: more of the 30 right than before, after the agent's own answers, and at most one lost among the 12 where the instruction still applies. They were run once:

| Conversations about a list | Before | Now |
|---|---|---|
| Tuning (25), own first answer | 14 | **22** |
| Tuning (25), reference first answer | 11 | **22** |
| **Held out (30), own first answer** | 18 | **26** |
| Held out (30), reference first answer | 18 | **25** |
| Held out, one number over the list (18), own | 8 | **16** |
| Held out, the instruction still applies (12), own | 10 | 10 |
| Median time, held out, own | 10.4 s | **6.2 s** |

- **It passed, so it's on by default.** After the agent's own answers it gained eight and lost none. After the reference answers it gained eight and lost one.
- **One of the eight is luck.** For "How many performances have they given in total?" the query counts the orchestras, and the two numbers happen to be the same.
- **The questions were written for this problem.** They show that it's fixed, not that follow-ups in general got this much better.
- **"Each of them" is still weak:** 2 of 4, the same as before. The model returns the hometowns without the names, or gets the join wrong. [Improved in the next round](#each-of-them-and-their-members-18-of-25-held-out-instead-of-10).
- **One question it can't help:** "What is the average monthly fee their members pay?" isn't recognised as a follow-up, so it's never rewritten. I knew that before the run and left it in.
- **What it does to the other follow-ups:** it can only reach 4 of the 69 earlier "it" conversations. After the agent's own answers one of them went from right to wrong; its first answer was already wrong. After the reference answers all four stayed right.

### "Each of them" and "their members": 18 of 25 held out instead of 10

Two weak spots were left in the follow-ups about a list:

- **"How old is each of them?"** often returned the ages without the names. Now the rewritten question also asks for the columns of the earlier answer: "Return Name and the answer, one row for each". For "how many", it adds "including those with none", because a customer without orders goes missing when the query joins the orders.
- **"What is the average fee their members pay?"** wasn't recognised as a follow-up, so the condition from the earlier question was lost. The hard part is telling it from "How many customers got their first order late?", where "their" means the customers in the same sentence. The new rule: it's a follow-up if none of the words before "their" or "its" names a table of the database. None of 679 ordinary questions from the benchmark files is taken for a follow-up by it.

I wrote 38 new conversations ([eval/each_questions.jsonl](../eval/each_questions.jsonl)) and committed them before the fix: 13 for tuning and 25 held out, on different databases except for the shop. Eight earlier conversations that the fixes can reach joined the tuning set; they reach none of the other 136. The rule for keeping them was committed before the held-out run: more of the 25 right than before, after the agent's own answers.

| Conversations | Before | Now |
|---|---|---|
| Tuning (21), own first answer | 7 | **16**, then 19 with "including those with none" |
| **Held out (25), own first answer** | 10 | **18** |
| Held out (25), reference first answer | 12 | **17** |
| Held out, "each of them" (14), own | 8 | **11** |
| Held out, "their" or "its" (11), own | 2 | **7** |
| Median time, held out, own | 7.8 s | 9.6 s |

- **They passed, so both are on by default.** After the agent's own answers they gained nine and lost one. The 19 is put together from two runs: the last wording was tried only on the six "how many" conversations.
- **What it broke:** "How many staff does each of them have?" The number is in the museum's own row, but "including those with none" made the model join another table. The same hint didn't help with "How many years has each of them worked?".
- **Two held-out questions still aren't recognised,** because they name a table before "their": "How many singers performed at their concerts?" and "How many different genres do their tracks belong to?". I saw that before the run and left the rule alone.
- **It takes about 2 seconds longer,** because more questions are rewritten first.

### Why the held-out answers were wrong

Every held-out question the agent didn't get right in every run (47 across the three shop held-out sets and Chinook), labeled by hand with its main cause after reading the model's SQL. [eval/errors.py](../eval/errors.py) holds the labels and prints this table (`python -m eval.errors`); a test fails if a miss in the saved runs has no label.

| Main cause | test | test2 | test3 | Chinook | All | Examples |
|---|---|---|---|---|---|---|
| Wrong level of aggregation | 1 | 5 | 5 | 2 | **13** | t17: averaged units per order *item*, not per order; n08: one count per order (59 rows) instead of a count of orders |
| Arithmetic: whole-number division, no rounding, wrong denominator | 1 | 2 | 2 | 2 | **7** | n24: `SUM / COUNT` on whole numbers, decimals lost; m16: a percentage divided by 100 again |
| SQL error the retries didn't fix | 0 | 1 | 2 | 4 | **7** | n27, m29: a PostgreSQL cast (`::numeric`); c25: `Milliseconds` looked for on Album instead of Track |
| Set logic ("both", "never", "but not") | 1 | 2 | 1 | 2 | **6** | t14: "both years" reduced to "ordered in 2024"; c22: artists with no albums instead of albums never sold |
| Ties and rankings | 1 | 2 | 2 | 0 | **5** | t11: listed all 169 reviewers, sorted; m19: `LIMIT 1` where 4 customers tie |
| First or latest by date | 1 | 1 | 1 | 1 | **4** | t18: lowest order ID instead of earliest date; n26: highest returned order instead of the latest order |
| A real value with the wrong meaning | 1 | 1 | 0 | 1 | **3** | t22: "on their way" became 'pending'; c10: "electronic dance music" became a media type |
| Invented a condition or formula | 0 | 0 | 0 | 2 | **2** | c12: added `WHERE ReportsTo IS NULL`; c16: `MAX(Milliseconds / 30000)` for "number of tracks" |
| **All misses** | 6 | 14 | 13 | 14 | **47** | |

- **The most common error is the wrong level of aggregation (13 of 47):** the right calculation over the wrong unit, such as items instead of orders or orders instead of customers. It's also the hardest to check from outside, because the result usually has the right shape.
- **SQL errors are rare on the database the agent was built on** (3 of 33 shop misses). Retries fix almost every query that fails there. On Chinook, with no worked examples and a bigger schema, they're the second most common cause (4 of 14).
- **Ties and arithmetic are partly checkable.** The shape check catches ties answered with a whole list; ties answered with `LIMIT 1` and unrounded or mis-divided numbers have the right shape and slip through.

## Everything that was tried

- Grow the benchmark to 100 questions, keeping the dev/test split (105, with a second held-out set).
- Ablation table: the gain from each feature on dev.
- Questions whose wording differs from the stored values, to test value hints properly.
- Value check: retry when a text value in the query matches nothing in its column.
- Confirm the final settings once on the held-out test split (80%).
- Few-shot examples for ties, first-last, ratio and per-group aggregation, checked on dev: no net gain, kept off.
- Pick the worked examples per question by embedding similarity: no net gain, kept off.
- qwen2.5:3b against qwen2.5:7b and llama3.2:3b: accuracy against seconds per question.
- qwen2.5-coder:3b, a coding model of the same size: shop dev −7, spider-dev +6, not adopted.
- Shape check: send back results that don't fit the question (dev +5, held-out test3 +2).
- Shape check: also flag an empty result for a one-answer question: fired once on Chinook, correctly, but the retry didn't fix the query.
- A second, unseen database (Chinook) to check the agent wasn't tuned to this one: 60%, the same as the shop's held-out test3.
- Error analysis: every held-out miss labeled by cause (the most common is the wrong level of aggregation).
- A small Streamlit UI that shows the SQL, the result table and the retries.
- Run each benchmark question several times and report the spread, not one run.
- Rank the value check's suggestions by meaning (embeddings), not alphabetically: right order, no gain, kept off.
- A public benchmark: 200 Spider questions split by database (77% on the tuning half, 64% held out).
- Table selection: show only the tables a question needs. 100% recall on Spider, 93% on Chinook, but no accuracy gain (Chinook 60% → 49%), kept off.
- Majority vote: write several queries and keep the answer most of them agree on. No gain (shop dev −3, spider-dev +1), kept off.
- Follow-up questions in the app and the command line: 70% on 20 two-turn conversations, against 5% without the conversation.
- Follow-ups with "of them" and "it": rewrite the question first, 67% → 80% on 30 held-out conversations after a correct first answer (63% → 70% after the agent's own).
- A Docker image with the web app and the command line, built and tested on every push.
- Say so when the database doesn't hold the answer: a warning on 24 of 24 held-out shop questions, 2 of 90 normal ones wrongly doubted (14 of 100 on Spider).
- Fall back to the 7B model when every query from the 3B failed: 14 of 53 held-out failures fixed, 30 turned into wrong answers, so it shows a warning.
- Your own data in the web app and the command line: a SQLite file or CSV files.
- Charts in the web app, for results with one label and one number per row.
- Value check: name the column that does hold the value. It fixed more wrong columns (27 → 53 of 63 held-out runs) but broke right answers (27 → 17 of 27), kept off.
- Follow-ups with "it": look up the row the earlier answer showed instead of working it out again. 22 → 27 of 33 held-out conversations, and about 3 times as fast.
- Follow-ups about a list: leave out the earlier "Return their names." when the new question asks for a number. 18 → 26 of 30 held-out conversations.
- Follow-ups with "each of them" and "their members": ask for the names too, and recognise the second kind. 10 → 18 of 25 held-out conversations.

## Tests

```powershell
python -m pytest -q
```

832 tests, run on GitHub Actions without Ollama or the Chinook and Spider downloads (a scripted fake model stands in). They cover the read-only and timeout safeguards, the result-matching rules, the retry loop, the value check (aliases, `IN` lists, `LIKE`, case, CamelCase names, CTEs, unparseable SQL, values that are in another column), the shape check (including that it flags no reference answer), the web app (run headless with Streamlit's test runner), the benchmark itself (every reference query runs and has an answer, no ties at a "top N" cutoff, a perfect model scores 100%, every held-out miss has a labeled cause), the Chinook and Spider downloads' checksums, the Spider sample (no database in both halves), table selection (scoring, bridge tables, schema order), the majority vote (early stop, ties, failed queries don't vote), the reply cap and request timeout, follow-up questions (the prompt, the rewriting, the wording rule, what "it" is looked up as, the app and the benchmark), the answer check (only a clear no counts, the SQL prompt stays the same), the fallback (asked only when every query failed), the charts (which results get one, and that it holds the same numbers as the table), the recorded demo (its replies still fit the prompts, every question can be clicked through), loading your own files (types, dates, encodings, awkward names, broken files, nothing left on disk), and that the sample database is the same on every build.

## Project layout

```text
sqlagent/
  agent.py       prompt, SQL extraction, retry loop, plain-language answer
  db.py          read-only connection, safe query runner, schema description
  llm.py         Ollama client (any object with chat(messages) -> str works)
  matching.py    execution-accuracy comparison
  values.py      value check: text values in a query that match nothing
  shape.py       shape check: does the result have the shape the question asks for
  chart.py       charts: which results are worth drawing, and how
  embed.py       embeddings (nomic-embed-text) to rank values and pick examples by meaning
  sample_db.py   builds the seeded shop database
  chinook.py     downloads the Chinook database (fixed release, checksum checked)
  spider.py      downloads Spider (pinned revisions, checksums) and builds the 200-question sample
  tables.py      table selection: score each table against the question, keep the top K and bridges
  followup.py    follow-up questions: spot them and rewrite them as full questions
  referent.py    what "it" means: the row an earlier answer showed
  answerable.py  answer check: does the database hold what the question asks for
  own_data.py    your own data: loads SQLite and CSV files, fits them into the model's context
  __main__.py    command line
eval/
  questions.jsonl          benchmark questions with reference SQL (shop database)
  chinook_questions.jsonl  30 questions on Chinook
  spider_questions.jsonl   200 Spider questions, split by database
  table_recall.py          does table selection keep the tables each answer needs (no model)
  followup_questions.jsonl 64 two-turn conversations: 34 for tuning, 30 held out
  run_followups.py         asks each follow-up alone, after the agent's own answer and after the reference
  it_questions.jsonl       48 conversations with "it" or "they": 15 for tuning, 33 held out
  list_questions.jsonl     48 conversations about a list: 18 for tuning, 30 held out
  each_questions.jsonl     38 conversations with "each of them" or "their": 13 for tuning, 25 held out
  run_it.py                runs these three sets, before and after each fix
  unanswerable_questions.jsonl  60 questions the databases can't answer
  run_unanswerable.py      does the agent warn about those, and only those
  run_fallback.py          asks the bigger model the questions where every query failed
  elsewhere_questions.jsonl  56 questions whose value is easily looked up in the wrong column, 30 held out
  run_elsewhere.py         does naming the right column help, and does it break right answers
  csv/                     small CSV files for those questions
  run_eval.py              runs the benchmark and saves results
  errors.py                every held-out miss, labeled by cause
  summarize.py             Markdown table of saved runs
tests/             pytest suite (no Ollama needed)
app.py             Streamlit web app
demo_app.py        a demo that plays back recorded model replies; the SQL, checks, tables and charts run live
demo/              its questions with reference queries, the recorded replies, and the script that records them
Dockerfile         the web app and command line; Ollama stays on the host
docs/              demo GIF and the script that records it
```
