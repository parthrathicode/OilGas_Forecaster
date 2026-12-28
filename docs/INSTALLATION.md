# Installation

## What you need

* Windows 10 or 11
* Python 3.11 from [python.org](https://www.python.org/downloads/), with "Add to PATH" ticked
* About 3 GB of free disk space
* Internet for the first start. After that it is optional

No GPU, Node.js or paid key is needed.

## Start

Double-click `run.bat`. It creates `.venv`, installs the packages once, starts the platform and opens the browser at `http://127.0.0.1:8600`. If that port is busy it takes the next free one and prints the address.

On the very first online start, FinBERT (about 440 MB) is downloaded from Hugging Face. Do this before the day of a presentation.

| Option | Effect |
|---|---|
| `--offline` | Use stored real data and download nothing |
| `--port 8700` | Choose the port |
| `--no-browser` | Do not open a browser |
| `--strict-port` | Stop if the port is busy |

Press Ctrl+C in the window to stop it.

## By hand

```powershell
py -3.11 -m venv .venv
```
```powershell
.venv\Scripts\python -m pip install -r requirements.txt
```
```powershell
.venv\Scripts\python src\server.py
```

## Optional settings

Set these as environment variables, or in a file called `.env` in the project folder. Git ignores that file.

| Name | Purpose |
|---|---|
| `GEMINI_API_KEY` | The analyst writes its answers with Gemini, using the platform's numbers. With a key set, questions are sent to Google |
| `GEMINI_MODEL` | Which Gemini model to use |
| `GC_OFFLINE=1` | Always start offline |
| `LOG_LEVEL` | `DEBUG`, `INFO` or `WARNING` |

## If something goes wrong

| What you see | What to do |
|---|---|
| "Python was not found" | Install Python 3.11, tick "Add to PATH", run `run.bat` again |
| Installation stops halfway | Check the connection and run it again. It continues where it stopped |
| An error about `numpy` or `pyarrow` | Another Python is being used. Delete `.venv` and run `run.bat` again |
| "partly stored" beside the date | One or more downloads failed. The last real values are shown. Press the refresh button later |
| The news engine reads "Domain signals (FinBERT offline)" | FinBERT could not be downloaded. Connect once and restart |
| The page stays on "Starting" | Read the message in the console window |
| Charts look cramped | Use a window at least 1,280 pixels wide, or press the full-screen button on a chart |

## Tests

```powershell
.venv\Scripts\python -m pip install -r requirements-dev.txt
```
```powershell
.venv\Scripts\python -m pytest tests
```

## Change the interface

This needs Node.js 20 or newer.

```powershell
cd frontend; npm install; npm run build
```

`npm run dev` starts a development server that passes `/api` requests to port 8600.

## Train again

Each script stores its result, and those in one row can run at the same time.

| Step | Command (from the project folder, after `.venv\Scripts\python`) |
|---|---|
| 1. Freeze the data | `src/training/make_dataset.py` |
| 2. Compare centre models | `src/training/short_candidates.py --family linear` (also `trees`, `boost`, `lstm`, `gru` and others) |
| 3. Compare range models | `src/training/density_candidates.py --part classic` (also `boost`, `net:<name>`), `src/training/tune_quantile_net.py` |
| 4. Compare 3-year models | `src/training/long_candidates.py --model extra_trees` (also `ridge`, `xgb`, `reversion`, `v3`) |
| 5. Score the test period once | `src/training/final_short.py --part v4` (also `v3`, `v3_crisis`) |
| 6. Collect the results | `src/training/report_short.py`, `src/training/final_short.py --part v3_fold --fold 0` (then 1, 2 and 3), `src/training/report_accuracy.py`, `src/training/report_long.py` |
| 7. News model | `src/training/train_nlp.py` |
| 8. Fit the released models | `src/training/train_production.py` |
| 9. Update the document | `src/training/write_performance.py` |

Changing a model after looking at step 5 makes the test period part of the choice. Its scores then stop being an honest test.
