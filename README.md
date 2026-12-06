# RAG source filtering experiment

CS6180 M3 · Sheng Qin · Team 31

Open the [experiment notebook](RAG_Deduplication_Experiment.ipynb) to see the
code, tables, and figures from the completed run. The notebook can also
regenerate the inputs and run the experiment from scratch.

## Set up on Windows

Install Python 3.12 and have a Vulkan-capable GPU and driver available. Download
`Qwen3.5-4B-Q4_K_M.gguf` and place it in the model folder below, or pass the path
to the launcher using `-ModelPath`. [Download the GGUF model](https://huggingface.co/lmstudio-community/Qwen3.5-4B-GGUF)

```text
%USERPROFILE%\.cache\lm-studio\models\lmstudio-community\Qwen3.5-4B-GGUF\Qwen3.5-4B-Q4_K_M.gguf
```

Open PowerShell in the folder containing this README. Create the environment,
install the saved package versions, and register the notebook kernel.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --no-cache-dir -r requirements-lock.txt
.\.venv\Scripts\python.exe -m ipykernel install --sys-prefix --name cs6180-local --display-name "CS6180 local Python"
```

Start the model server. The launcher downloads the pinned Windows Vulkan build
of llama.cpp the first time it needs it. Run the health command after the model
loads. Continue when the server returns `status: ok`.

```powershell
.\start_local_server.ps1
Invoke-RestMethod http://127.0.0.1:1689/health
```

The experiment uses the local server on port 1689. It returns the A/B token scores
used by the filtering rule.

## Run a small check first

```powershell
.\.venv\Scripts\python.exe .\run_notebook.py --smoke
```

This runs eight cases with 100 documents each, checks the A/B answers and source
grouping, and saves the output to `results/pilot_check.ipynb`.

## Run the full experiment

Run `.\.venv\Scripts\python.exe -m jupyter lab` and open the notebook with the
**CS6180 local Python** kernel. Run the cells from top to bottom. To run the same
notebook from the terminal and save cell outputs as it runs, use:

```powershell
.\.venv\Scripts\python.exe .\run_notebook.py
```

The notebook generates the dataset in `data/qwen35_4b_q4_source_v3/` and writes
model replies, scores, and figures to `results/qwen35_4b_q4_source_v3/`. It reuses
completed calls from the same run when restarted. The test stage alone took
about 207 minutes on the original machine. A fresh inference run can produce
slightly different answers.

After the full run, verify the saved answers, splits, filtering comparisons,
and figures.

```powershell
.\.venv\Scripts\python.exe .\verify_experiment.py
```

The checks are written to `results/qwen35_4b_q4_source_v3/audit.json`. To rebuild
the filtering-gain plot from the model replies saved by your run, use:

```powershell
.\.venv\Scripts\python.exe .\check_gain_figure.py saved --output .\results\gain_check
```

The report PDF is submitted separately.

