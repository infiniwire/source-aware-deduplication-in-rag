# News Check

Enter a claim or an article URL to find related reporting. The app reads the articles, groups likely copies, and asks local Qwen to find quotes that support or contradict the claim. Compare coverage by outlet or see what changes when the app removes repeated evidence. The app is a separate demo from the M3 experiment.

## Run locally

From the CS6180 project root, run:

~~~powershell
py -3.12 -m venv news_app\.venv
.\news_app\.venv\Scripts\python.exe -m pip install -r news_app\requirements.txt
.\news_app\start.ps1
~~~

Open [News Check](http://127.0.0.1:8501). The launcher uses [start_local_server.ps1](../start_local_server.ps1) to start Qwen3.5-4B Q4_K_M GGUF with llama.cpp and Vulkan. The default model endpoint is `http://127.0.0.1:1689/v1`. See the [project README](../README.md) for model paths and settings.

Set `NEWS_LLM_BASE_URL` to use another compatible model server. The app reads the model name from `/models` and requests quotes through `/chat/completions` using a JSON schema. Search keywords go to GDELT and, if the first search finds no matches, Bing News. Model requests stay on your machine with the default settings, which require no API key.

## Check a claim

1. Enter a claim or paste an article URL, then press **Enter** or click **Check**. If you paste a URL, the app checks the headline. To check a detail in the article, enter the specific claim and add the link under **Search options**.
2. Open **Search options** to change **Outlets to search**. Choose from CBC News, CTV News, Global News, CityNews, BBC News, The Guardian, Al Jazeera, NPR, PBS News, and ABC News. Clear the list to use only the article links you enter.
3. Open **By outlet** to compare headlines, dates, and source groups. Use **Check each outlet’s evidence** to run Qwen on each outlet’s articles separately. The same group number across outlets points to a likely shared source.
4. Select **Compare before and after deduplication** to see what changes when repeated evidence is removed. Both runs use the same model and the same evidence limit.

The app ranks up to two matches per outlet. It starts with recent publisher feeds and the GDELT index, then tries Bing News when the first search finds no matches. Some linked articles may be unavailable to the reader.

## When the app filters

In the [controlled experiment](../RAG_Deduplication_Experiment.ipynb), filtering raised accuracy by 9.3 percentage points for paraphrased documents and lowered it by 3.2 points for exact copies, on average. The text-repetition trigger reached the same 54.4% accuracy as the two-signal trigger while filtering 50.6% of cases instead of 52.6%.

For news, the app uses a rule based on that finding. It filters automatically when the selected excerpts contain near repeats from separate articles in the same source group and there is evidence from another group. Exact copies alone leave the first check on the unfiltered excerpts. The filter checks for changes in numbers or negation before removing similar text. The results page shows the excerpt counts before and after filtering and marks the set Qwen used. The comparison lets you run the other set.

The rule uses article text and source clues available before the check. Its accuracy and time savings on real news still need a separate evaluation.

## Code

| File | What it does |
|---|---|
| [app.py](app.py) | Runs the Streamlit interface and displays evidence, source groups, and the comparison. |
| [styles.css](styles.css) | Sets the system typography, page layout, and chart styles. |
| [articles.py](articles.py) | Searches news feeds and indexes, reads articles, and caches articles and model replies in `.runtime/`. |
| [evidence.py](evidence.py) | Groups related articles, filters repeated excerpts, and checks Qwen's quotes against the excerpts it received. |
| [start.ps1](start.ps1) | Starts or reuses the local model server and launches Streamlit. |

Source groups reflect clues such as shared links, wire credits, and similar text. Use the article links to read each quote in context. Accuracy on real news still needs evaluation against human-labeled examples.

## Tests

The tests cover source grouping, preservation of different numbers, quote verification, public URL validation, and title extraction.

~~~powershell
cd news_app
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
~~~

## Share a demo

To give selected visitors access, route the local app on port 8501 through an authenticated tunnel. Keep the app and model server running on your computer and keep the model endpoint on port 1689 local. [Cloudflare email access setup](https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/#restrict-access-by-email)
