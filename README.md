# SQL Agent: ask a database questions in plain English

[![tests](https://github.com/youssefmohammedex-code/text-to-sql-agent/actions/workflows/tests.yml/badge.svg)](https://github.com/youssefmohammedex-code/text-to-sql-agent/actions/workflows/tests.yml)

A small local language model answers questions about a SQLite database. It writes the SQL, runs it, checks the result, and fixes its own mistakes. Everything runs offline on a laptop CPU through [Ollama](https://ollama.com): no API keys, no cloud, no cost.

**[Try the demo in your browser](https://youssefmohammedex-code.github.io/text-to-sql-agent/)**: see how it answered 17 questions, mistakes included, then change its SQL and run it yourself. The answers were recorded on a laptop. To ask your own questions, [install the app](#quick-start).

![The SQL Agent web app: the question "What is the most expensive cosmetics product?" is answered with Sunscreen SPF 50 at 88.99. The first query used the category 'Cosmetics'; the value check sent it back with the real category names, and the second query used 'Beauty'. Asked how many orders were placed in each month of 2024, it answers with a line chart next to the table.](docs/demo.gif)

*Asked about "cosmetics", the model first looks for a category that doesn't exist. The agent notices, shows it the real category names, and the second query is right. This question was picked because the answer comes out right every time; [on others the fix is less reliable](docs/experiments.md#is-the-fix-repeatable). The second question gets a chart.*

- **Works on your own data:** open a SQLite file or some CSV files in the web app. They stay on your computer.
- **Checks its own work:** SQL errors, values that match nothing and results of the wrong shape go back to the model to fix.
- **Holds a conversation:** "How many of them are from Brazil?" builds on the question before it.
- **Draws a chart when it helps:** a line for months or years, bars for categories. Everything else stays a table.
- **Says when it can't answer:** if the data isn't in the database, it warns instead of passing off a made-up result.
- **Safe to run:** the database is opened read-only, and slow queries are stopped.
- **Measured:** 198 follow-up conversations, 60 unanswerable questions and 365 questions with reference answers, from three sources.

## Results

qwen2.5:3b (3 billion parameters) on a laptop CPU, about 6–8 seconds per question (17 for a follow-up that has to be rewritten first). An answer counts only if its result matches a reference query's. **Held out** means the questions were kept away from tuning and first run once the work they measure was finished.

| Held-out question set | Questions | Accuracy |
|---|---|---|
| Shop database, first set | 30 | [**80%**](docs/experiments.md#held-out-test-split-80) |
| Shop database, two harder sets aimed at its weak spots | 30 + 30 | [**54%**](docs/experiments.md#second-held-out-set-test2-54) and [**60%**](docs/experiments.md#the-shape-check-76-on-dev-60-on-test3) |
| Chinook, a database it was never tuned on | 30 | [**60%**](docs/experiments.md#a-second-database-the-agent-was-never-tuned-on-chinook-60) |
| [Spider](https://yale-lily.github.io/spider), a public benchmark, on 10 unseen databases | 100 | [**64%**](docs/experiments.md#spider-a-public-benchmark-64-on-held-out-databases) |
| Follow-up questions, after the agent's own first answer | 30 | [**70%**](docs/experiments.md#of-them-and-it-80-instead-of-67-on-held-out-follow-ups) |
| Follow-ups with "it" or "they", mostly on other databases | 33 | [**82%**](docs/experiments.md#it-looked-up-in-the-earlier-answer-27-of-33-held-out-instead-of-22) |
| Follow-ups about a list ("what is their average age?"), mostly on other databases | 30 | [**87%**](docs/experiments.md#return-their-names-left-out-when-it-no-longer-applies-26-of-30-held-out-instead-of-18) |
| Follow-ups with "each of them" or "their members", mostly on other databases | 25 | [**72%**](docs/experiments.md#each-of-them-and-their-members-18-of-25-held-out-instead-of-10) |
| Questions the shop database can't answer: warned | 24 | [**24 of 24**](docs/experiments.md#questions-the-database-cant-answer-24-of-24-caught-on-the-shop) |

### What I learned

- **Don't make a small model redo work.** Asked "how many reviews does it have?", it had to find "it" again inside the new query. Looking up the row it had just found took such follow-ups [from 22 to 27 of 33](docs/experiments.md#it-looked-up-in-the-earlier-answer-27-of-33-held-out-instead-of-22), about three times as fast.
- **What helped:** feeding errors back to the model (+15 points) and showing it worked examples (+15), each measured by [switching it off](docs/experiments.md#which-features-matter-ablations).
- **What didn't:** [showing only the relevant tables](docs/experiments.md#table-selection-half-the-prompt-no-gain), [a majority vote of 5 queries](docs/experiments.md#majority-vote-the-model-is-consistently-wrong-not-randomly-wrong), [more examples](docs/experiments.md#worked-examples-for-the-hard-patterns-no-net-gain) and [a coding model](docs/experiments.md#which-model-accuracy-against-speed). Each gave no clear gain, so none is on by default.
- **Where it fails:** questions with several steps. The most common mistake is [calculating at the wrong level](docs/experiments.md#why-the-held-out-answers-were-wrong), such as averaging over the items in an order instead of over orders. Easy questions score 74–100% on these sets, hard ones 23–46%.
- **Every fix needs a check for harm.** Rewriting each follow-up as a full question helped follow-ups, but took ordinary questions asked mid-conversation [from 76% to 51%](docs/experiments.md#of-them-and-it-80-instead-of-67-on-held-out-follow-ups). It now happens only when the wording refers back.
- **Warnings have a cost too.** The "can't answer" check also doubts 2 of 90 normal shop questions and 14 of 100 on Spider, so it warns rather than refuses.

**[All experiments and results](docs/experiments.md)**

### Why measure?

Here is a real answer that looks fine but is wrong:

```text
> python -m sqlagent "Which customers placed at least 20 orders? Return their first name, last name and number of orders."

SQL (1 attempt(s), 7.5 s):
SELECT first_name, last_name, COUNT(order_id) AS num_orders
FROM orders
JOIN customers ON customers.customer_id = orders.customer_id
GROUP BY first_name, last_name
HAVING num_orders >= 20;

first_name | last_name | num_orders
Chloe | Roy | 33
Emma | Santos | 30
... 10 rows
```

It groups by *name*, so different customers called "Sara Santos" are counted as one. The right answer has 4 customers, not 10. The query runs and the answer reads well, so only a check against a reference answer catches it.

## Quick start

Install [Ollama](https://ollama.com), then:

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
ollama pull qwen2.5:3b
python -m sqlagent.sample_db          # builds the sample shop database
streamlit run app.py                  # the web app
streamlit run demo_app.py             # a demo without Ollama: recorded replies, set questions
```

To ask about your own data, choose **Your own data** in the sidebar and add a SQLite file or some CSV files (each becomes a table). The data is copied into memory, and the file is never changed. Expect accuracy nearer the 60–64% of the unseen databases above than the shop's 80%, so check the query before relying on an answer. [How files are read](docs/experiments.md#your-own-data)

Or use the command line, on the sample shop or on any SQLite or CSV file:

```powershell
python -m sqlagent "Which customers placed at least 20 orders?"
python -m sqlagent                                             # interactive, with follow-up questions
python -m sqlagent --db path\to\other.db "Your question"
```

`ollama pull qwen2.5:7b` (optional, 4.7 GB) adds a bigger model that is asked only when every query from the small one failed. `--model qwen2.5:7b` uses it for everything: more accurate, about twice as slow.

<details>
<summary><b>With Docker</b></summary>

The image has the web app, the command line and the sample database. The model isn't in it: [Ollama](https://ollama.com) runs on your computer, with `ollama pull qwen2.5:3b` done once.

```powershell
docker build -t sql-agent .
docker run --rm -p 127.0.0.1:8501:8501 sql-agent          # the web app, at http://localhost:8501
docker run --rm -it sql-agent python -m sqlagent          # the command line
```

That is for Docker Desktop (Windows, macOS). On Linux, share the host's network so the container can reach Ollama:

```bash
docker run --rm --network host -e OLLAMA_HOST=http://127.0.0.1:11434 sql-agent
```

`OLLAMA_HOST` can also point to Ollama on another computer. GitHub Actions builds the image on every push, starts the web app, and sends a question from the container to a stand-in Ollama on the host.

</details>

## How it works

```mermaid
%%{init: {"flowchart": {"rankSpacing": 32, "nodeSpacing": 40}}}%%
flowchart TD
    Q[Question] --> S[Model writes a query]
    Q -- "refers back" --> W[Look up what 'it' is, or rewrite as a full question] --> S
    S --> X[Run it read-only, check the result]
    X -- "problem: up to 2 retries" --> S
    X -- "fine" --> A[Table and answer]
    X -- "every query failed" --> B[Ask the 7B model]
```

1. **Prompt:** the model sees the tables, some real values and rows, and (on the sample shop) three worked examples.
2. **Run and check:** a query that fails goes back with the error. A query that runs is checked for text values that match nothing in the database, and for a result that doesn't fit the question, such as 59 rows for "how many".
3. **Follow-ups:** if "it" means something the last answer showed, the agent looks up that row and gives the model its ID. Other questions that refer back are first rewritten as full questions.
4. **Answer check:** the model is also asked whether the database holds the answer at all, and the app warns if not.
5. **Fallback:** if every query failed, a bigger model is asked, and its answer carries a warning.

[Each step in detail](docs/experiments.md#how-it-works)

## Tests and benchmark

```powershell
python -m pytest -q                   # 836 tests, no Ollama needed
python -m eval.run_eval               # the benchmark, on the tuning questions
```

GitHub Actions runs the tests on Windows and Linux on every push, and builds and tries the Docker image. [Every benchmark command and the matching rules](docs/experiments.md#evaluation)

| Folder | What's in it |
|---|---|
| [sqlagent/](sqlagent) | the agent: prompts, safe query runner, checks, command line |
| [eval/](eval) | the questions, the benchmark and every saved result |
| [tests/](tests) | the test suite |
| [docs/](docs) | the experiments and the demo recording |
| [app.py](app.py) | the Streamlit web app |
| [web/](web) | the demo page: the agent's saved answers, and SQLite in the browser for your own queries |
| [demo_app.py](demo_app.py), [demo/](demo) | a demo with recorded model replies, for hosts that can't run the model |

## License

MIT
