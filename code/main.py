import csv
import gc
import json

import torch
from tqdm import tqdm

from minimal_version.evaluation import score_ner, score_sum
from minimal_version.helper_functions import check_completion, get_text, parse_json_answer, save_result, get_summary, \
    delete_results
from minimal_version.models import BART, Pegasus, T5, TinyLlama, RemoteModel, GPTModel

TEXT_DATASET_PATH = ""

# overall parameters:
# chunk size: each model's context window or limited to 1024
# Mistral with or without prompt formatting?
# model hyperparameters?

# summarization
# intermediate summaries: maximal 100 or 600 tokens?
# models:
# baseline: T5, BART, Pegasus
# LLM: TinyLlama, Mistral, GPT5
# evaluation: ROUGE, BERTScore, unsupervised scores?

# NER
# LLM or JSON combination
# models: TinyLlama, Mistral, OpenHermes, Phi-4, Gemma3, GPT5
# evaluation: macro or micro average f1

# violation classification
# LLM or JSON combination
# models: TinyLlama, Mistral, OpenHermes, Phi-4, Gemma3, GPT5
# evaluation: macro or micro average f1

# --------------------------------------------------------------
# Parameters
# csv table with file urls, metadata and labels
file = "dataset/victim_metadata3.csv"
# path to the dataset as text files
text_dataset_path = TEXT_DATASET_PATH
# path to save result files
result_path = "../results"

experiments = ["sum_main", "sum_input", "sum_output", "ner_main", "ner_llm", "ner_input", "ner_sum", "ner_pipeline",
               "class_main", "class_input",
               "class_sum", "class_pipeline"]
experiments = ["sum_main", "ner_main", "class_main", "ner_sum", "ner_pipeline", "class_sum", "class_pipeline", "sum_output", "sum_input", "ner_input", "class_input", "ner_llm"]

classes = ["killing", "torture", "detention", "serious injuries", "assassination", "shooting", "disappearance",
           "context statement", "beating", "assault",
           "harassment", "bombing", "destruction of property", "arson", "human burning", "blackmail", "theft"]

summarization_baselines = ["facebook/bart-large-cnn",
                           "google/pegasus-cnn_dailymail",
                           "google/long-t5-tglobal-base"]

all_model_names = ["TinyLlama/TinyLlama-1.1B-Chat-v0.6", "mistralai/Mistral-7B-Instruct-v0.3",
                   "mistralai/Mistral-7B-Instruct-v0.3-u",
                   "teknium/OpenHermes-2.5-Mistral-7B", "google/gemma-3-4b-it", "microsoft/phi-4",
                   "mistralai/Mixtral-8x7B-Instruct-v0.1", "openai/gpt-4o-mini"]
model_names = ["TinyLlama/TinyLlama-1.1B-Chat-v0.6", "teknium/OpenHermes-2.5-Mistral-7B", "mistralai/Mistral-7B-Instruct-v0.3",
                   "mistralai/Mistral-7B-Instruct-v0.3-u", "google/gemma-3-4b-it", "microsoft/phi-4",
                   "mistralai/Mixtral-8x7B-Instruct-v0.1", "openai/gpt-4o-mini"]

# set to True if the references in the result files should be updated
check_references = True
# override old results in the file
override = False
# run baseline models too
include_baselines = True


# ------------------------------------------------------

def add_references():
    # add references to the result file
    for exp in experiments:
        out_file = result_path + exp + ".json"
        #c = check_completion(out_file, ["reference"], paper_set)
        #for _, report in tqdm(c):
        for report in tqdm(paper_set):
            if "sum_" in exp:
                i_text = get_text(rows[report][0], text_dataset_path)
                ref_scores = score_sum(rows[report][-1], i_text)
                ref_summary = {"summary": rows[report][-1], "eval": ref_scores}
                save_result(result_dict=ref_summary, file_name=out_file, model_name="reference", text_id=report)
            if "ner_" in exp:
                reference = {"prediction": {"victims": rows[report][1], "witnesses": rows[report][4]}}
                save_result(result_dict=reference, file_name=out_file, model_name="reference", text_id=report)
            if "class_" in exp:
                reference = rows[report][3]
                save_result(result_dict={"prediction": reference}, file_name=out_file, model_name="reference", text_id=report)


model_to_class = {
    "facebook/bart-large-cnn": BART,
    "google/pegasus-cnn_dailymail": Pegasus,
    "google/long-t5-tglobal-base": T5,
    "TinyLlama/TinyLlama-1.1B-Chat-v0.6": TinyLlama,
    "mistralai/Mistral-7B-Instruct-v0.3": RemoteModel,
    "mistralai/Mistral-7B-Instruct-v0.3-u": RemoteModel,
    "teknium/OpenHermes-2.5-Mistral-7B": RemoteModel,
    "google/gemma-3-4b-it": RemoteModel,
    "microsoft/phi-4": RemoteModel,
    "mistralai/Mixtral-8x7B-Instruct-v0.1": RemoteModel,
    "openai/gpt-4o-mini": GPTModel
}

# load dataset
with open(file, 'r') as f:
    csvreader = csv.reader(f)
    csv_header = next(csvreader)
    rows = []
    for row in csvreader:
        rows.append(row)


paper_set = [i for i, row in enumerate(rows) if row[-1] != "" and row[-2] == "1"]
print("Dataset size:", len(paper_set))

# add references to the result file
if check_references:
    add_references()


# check which experiments are still missing
missing = []
for experiment in experiments:
    result_file = result_path + experiment + ".json"
    models_to_check = model_names.copy()
    if "sum_" in experiment and include_baselines:
        models_to_check += summarization_baselines
    if override:
        c = [(experiment, m, report) for m in models_to_check for report in paper_set]
    else:
        c = [(experiment, m, report) for m, report in check_completion(result_file, models_to_check, paper_set)]
    missing = missing + c

#missing = sorted(missing, key=lambda x: x[1])
print(len(missing), "missing results")
print(missing)

token_count = 0

user_input = input("Do you want to continue?")
if user_input in ["y", "yes"]:
    old_model_name = ""
    model = None
    for experiment, model_name, report in tqdm(missing):
        print("\n", experiment, model_name, report)
        result_file = result_path + experiment + ".json"
        # Load Model
        # if the experiment and model name are unchanged, it is not necessary to load the model again
        if model_name != old_model_name:
            old_model_name = model_name
            # delete old model
            del model
            gc.collect()
            torch.cuda.empty_cache()
            model = model_to_class[model_name](model_name=model_name)

        # set correct maximal input size
        if "_input" in experiment:
            model.max_input_size = 1024
        else:
            model.max_input_size = model.get_model_max_tokens()

        input_text = get_text(rows[report][0], text_dataset_path)
        if "sum_" in experiment:
            max_interm_sum_length = 100 if "_output" in experiment else 600
            summary = model.fast_chunked_summarization(input_text, max_interm_output=max_interm_sum_length)
            print("Summary", summary)
            eval_scores = score_sum(summary, input_text, rows[report][-1])
            summary = {"summary": summary, "eval": eval_scores}
            save_result(result_dict=summary, file_name=result_file, model_name=model_name, text_id=report)
        if "ner_" in experiment:
            combine_method = "llm" if "_llm" in experiment else "fuzzy"
            if "_sum" in experiment:
                input_text = rows[report][-1]
            if "_pipeline" in experiment:
                sum_file = result_path + "sum_main.json"
                input_text = get_summary(sum_file, model_name, report)
            names = model.extract_names(input_text)
            ref_victims = rows[report][1]
            ref_witnesses = rows[report][4]
            # try to parse llm answer as json
            answer_dict = parse_json_answer(names)
            # score the answer
            scores = score_ner(answer_dict, ref_victims, ref_witnesses)
            # save answer and scores
            result_dict = {"prediction": names, "scores": scores}
            save_result(result_file, result_dict, model_name, report)
        if "class_" in experiment:
            if "_sum" in experiment:
                input_text = rows[report][-1]
            if "_pipeline" in experiment:
                sum_file = result_path + "sum_main.json"
                input_text = get_summary(sum_file, model_name, report)
            classes = {"prediction": model.classify(input_text)}
            save_result(result_file, classes, model_name, report)

