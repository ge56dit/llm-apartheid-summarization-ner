# TRC LLM Experiments: Summarization & Information Extraction

This repository contains the results of our experiments on **abstractive summarization**, **named entity recognition (NER)**, and **crime-type classification** on Truth and Reconciliation Commission (TRC) human rights violation reports. It also includes the code required to reproduce and visualize all reported results.

The experiments were tested with **Python 3.10** and **CUDA 11.8** on a single GPU with **24 GB VRAM**.

---

## 1. Repository Structure

```
.
├── dataset
│   ├── annotation_guidelines.md   # Annotation instructions used by human annotators
│   ├── glossary.txt               # Historical terms and abbreviations assumed to be known
│   └── victim_metadata3.csv       # Catalogue of all TRC human rights violation reports
│
├── code
│   ├── main.py                    # Runs the experiment loop
│   ├── visualization.py           # Generates plots from stored results
│   ├── prompt_templates.py        # Prompt templates for all experiments
│   ├── models.py                  # Model class definitions
│   ├── evaluation.py              # Evaluation functions for model outputs
│   └── helper_functions.py        # Preprocessing, sentence splitting, etc.
│
└── results                         # One result file per experiment
```

---

## 2. Annotations

All annotations are stored in `dataset/victim_metadata3.csv`. These annotations were initially filled automatically by a parser using information from the TRC website.

Annotation reliability depends on the value of the `confirmed` column:

* `1`: Verified by a human annotator and includes a human-written reference summary according to our guidelines
* `2`: Verified by a human annotator and includes a summary from the TRC Final Report
* empty: Not verified

**Only confirmed entries are used by `main.py`.**

### Table Columns

* **link**: Web link to the corresponding TRC report (unique identifier)
* **victim**: Name(s) of the victim(s)
* **case_number**: Case number assigned by the TRC (if available)
* **violation**: Keywords describing the type(s) of violation
* **witness_names**: Names of the witnesses providing testimony
* **witness_roles**: Relationship of each witness to the victim (e.g. father, daughter, friend, eyewitness, ...)
* **location**: Location of the hearing
* **start_date**: Start date of the hearing
* **end_date**: End date of the hearing
* **confirmed**: Annotation status (see above)
* **summary**: Reference summary written by annotators or derived from the TRC Final Report

---

## 3. Inspecting the Results

The `results` folder contains output files for **12 experiments**:

* **sum_main**: Main summarization results
* **sum_input**: Summarization with limited input
* **sum_output**: Summarization with limited output
* **ner_main**: Main NER results (victim and witness names only)
* **ner_input**: NER with limited input
* **ner_llm**: NER using LLM combinations
* **ner_sum**: NER applied to reference summaries
* **ner_pipeline**: NER applied to summaries from `sum_main.json`
* **class_main**: Main crime-type classification results
* **class_input**: Crime-type classification with limited input
* **class_sum**: Crime-type classification on reference summaries
* **class_pipeline**: Crime-type classification on summaries from `sum_main.json

For details, see the experiment setup sections in the paper.

### Result File Structure

Results are indexed by:

1. **Report ID** – the row number in `victim_metadata3.csv` (starting from 0, excluding the header)
2. **Model name**

Model outputs are stored under:

* `"summary"` or `"prediction"` – model output
* `"eval"` or `"scores"` – evaluation metrics for that output

---

## 4. Visualizing the Results

To recreate all figures used in the paper, run:

```bash
python visualization.py
```

This generates all plots based on the results currently stored in the `results` folder.

---

## 5. Recreating the Results

### Requirements

* **OpenRouter** (used for all LLMs except OpenHermes and TinyLlama)
* **Ollama** (used for OpenHermes)
  * An active **Ollama server**
  * **Ollama authorization key**

Insert the required credentials into the global variables at the top of `models.py`:

```python
OLLAMA_SERVER
OLLAMA_AUTHORIZATION
OPENROUTER_KEY
```

### Dataset Preparation

1. Download the HTML files listed in `victim_metadata3.csv` using the provided links.
2. Save each file locally using the last two URL segments as the filename

   * Example:

     ```
     https://www.justice.gov.za/trc/hrvtrans/alex/bapela.htm
     → alex_bapela.htm
     ```
3. Convert each HTML file to plain text, keeping the same filename:

   ```
   alex_bapela.txt
   ```

### Running the Experiments

1. Set the `TEXT_DATASET_PATH` variable at the top of `main.py` (line 13) to the folder containing the `.txt` files.
2. Delete the contents of the specific result files you wish to regenerate.
3. Run:

   ```bash
   python main.py
   ```

⚠️ **Note:** Running all experiments may take multiple days. Model outputs and evaluation scores are saved incrementally for each report and model.


