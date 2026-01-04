import csv
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
from matplotlib import rcParams

rcParams['font.family'] = 'STIXGeneral'
rcParams['mathtext.fontset'] = 'cm'  # Computer Modern for math
rcParams['font.size'] = 6 * 2  # 10 is \small
width_pt = 219.08614 * 2
inch_per_pt = 1 / 72.27
width_in = width_pt * inch_per_pt
height_in = width_in * 1.62

result_path = "/media/pauline/WDFD1TB/Pauline/working/apartheid_witness/results/"

classes = ["killing", "torture", "detention", "serious injuries", "shooting", "disappearance",
           "context statement", "assault",
           "harassment", "bombing", "destruction of property", "arson", "human burning"]
removed_classes = ["blackmail", "theft", "assassination"]

experiments = ["sum_main", "sum_input", "sum_output", "ner_main", "ner_llm", "ner_input", "ner_sum", "ner_pipeline",
               "class_main", "class_input",
               "class_sum", "class_pipeline"]

summarization_baselines = ["facebook/bart-large-cnn",
                           "google/pegasus-cnn_dailymail",
                           "google/long-t5-tglobal-base"]

all_model_names = [
    "facebook/bart-large-cnn",
    "google/long-t5-tglobal-base",
    "google/pegasus-cnn_dailymail",
    "TinyLlama/TinyLlama-1.1B-Chat-v0.6",
    "mistralai/Mistral-7B-Instruct-v0.3",
    "mistralai/Mistral-7B-Instruct-v0.3-u",
    "mistralai/Mixtral-8x7B-Instruct-v0.1",
    "teknium/OpenHermes-2.5-Mistral-7B",
    "google/gemma-3-4b-it",
    "microsoft/phi-4",
    "openai/gpt-4o-mini"
]

ner_model_names = [
    "TinyLlama/TinyLlama-1.1B-Chat-v0.6",
    "mistralai/Mistral-7B-Instruct-v0.3",
    "mistralai/Mistral-7B-Instruct-v0.3-u",
    "mistralai/Mixtral-8x7B-Instruct-v0.1",
    "teknium/OpenHermes-2.5-Mistral-7B",
    "google/gemma-3-4b-it",
    "microsoft/phi-4",
    "openai/gpt-4o-mini"
]

model_names_short = {
    "facebook/bart-large-cnn": "BART",
    "google/long-t5-tglobal-base": "T5",
    "google/pegasus-cnn_dailymail": "Pegasus",
    "TinyLlama/TinyLlama-1.1B-Chat-v0.6": "TinyLlama",
    "mistralai/Mistral-7B-Instruct-v0.3": "Mistral",
    "mistralai/Mistral-7B-Instruct-v0.3-u": "uMistral",
    "mistralai/Mixtral-8x7B-Instruct-v0.1": "Mixtral",
    "teknium/OpenHermes-2.5-Mistral-7B": "OpenHermes",
    "google/gemma-3-4b-it": "Gemma3",
    "microsoft/phi-4": "Phi-4",
    "openai/gpt-4o-mini": "GPT-4"
}

all_metrics = ['victims_f1', 'victims_fp', 'witnesses_tp', 'unique_3grams_ratio', 'victims_fn', 'witnesses_f1',
               'reference_similarity', 'witnesses_fp', 'rougeL', 'witnesses_precision', 'witnesses_fn',
               'victims_recall', 'unique_2grams_ratio', 'victims_tp', 'semantic_overlap', 'rouge1', 'victims_precision',
               'witnesses_recall', 'summarization_ratio', 'rouge2', "class_tp", "class_fp", "class_fn", "class_prec",
               "class_rec", "class_f1", "nice_tp", "nice_fp", "nice_fn", "nice_prec", "nice_rec", "nice_f1",
               "strict_tp", "strict_fp", "strict_fn", "strict_prec", "strict_rec", "strict_f1"]

# file = "dataset/victim_metadata3.csv"
file = Path(__file__).resolve().parent.parent / "dataset" / "victim_metadata3.csv"

with open(file, 'r') as f:
    csvreader = csv.reader(f)
    csv_header = next(csvreader)
    rows = []
    for row in csvreader:
        rows.append(row)
paper_set = [i for i, row in enumerate(rows) if row[-1] != "" and row[-2] == "1"]


def create_tensor():
    # structure experiment, metric, model, report
    result_dict = {}
    for experiment in experiments:
        experiment_result = {}
        result_file = result_path + experiment + ".json"
        with open(result_file, 'r') as f1:
            results = json.load(f1)
        for report_id, report_results in results.items():
            for model_name, model_results in report_results.items():
                if "summary" in model_results.keys():
                    experiment_result = dict_set_create(experiment_result, ["output", model_name, report_id],
                                                        model_results["summary"])
                if "prediction" in model_results.keys():
                    experiment_result = dict_set_create(experiment_result, ["output", model_name, report_id],
                                                        model_results["prediction"])
                if "eval" in model_results.keys():
                    for metric, value in model_results["eval"].items():
                        if isinstance(value, dict):
                            for rouge_type, rouge_value in value.items():
                                experiment_result = dict_set_create(experiment_result,
                                                                    [rouge_type, model_name, report_id],
                                                                    rouge_value[-1])
                        else:
                            experiment_result = dict_set_create(experiment_result, [metric, model_name, report_id],
                                                                value)
                if "scores" in model_results.keys() and "victims" in model_results["scores"].keys():
                    for ner_target in ["victims", "witnesses"]:
                        for metric, value in model_results["scores"][ner_target].items():
                            metric_name = ner_target + "_" + metric
                            experiment_result = dict_set_create(experiment_result, [metric_name, model_name, report_id],
                                                                value)
                elif "scores" in model_results.keys():
                    for metric, value in model_results["scores"].items():
                        experiment_result = dict_set_create(experiment_result, [metric, model_name, report_id],
                                                            value)
        result_dict[experiment] = experiment_result
    return result_dict


def dict_set_create(dictionary, tree_branch, value):
    # set value in nested dictionary at position tree_branch and create any nodes that do not exist
    node = dictionary
    for key in tree_branch[:-1]:
        if key not in node or not isinstance(node[key], dict):
            node[key] = {}
        node = node[key]

    node[tree_branch[-1]] = value
    return dictionary


def filter_and_accumulate(tensor, axes=0, filter_keywords=None, accumulate_type="average"):
    # average over models and reports
    if accumulate_type == "average":
        accumulate_function = np.mean
    elif accumulate_type == "std":
        accumulate_function = np.std
    else:
        accumulate_function = np.sum
    result = {}
    chosen_experiments = [keyword for keyword in filter_keywords if keyword in tensor.keys()]
    if not chosen_experiments:
        chosen_experiments = tensor.keys()
    for experiment in chosen_experiments:
        chosen_metrics = [keyword for keyword in filter_keywords if keyword in tensor[experiment].keys()]
        if not chosen_metrics:
            chosen_metrics = tensor[experiment].keys()
        for metric in chosen_metrics:
            chosen_models = [keyword for keyword in filter_keywords if keyword in tensor[experiment][metric].keys()]
            if not chosen_models:
                chosen_models = tensor[experiment][metric].keys()
            for model in chosen_models:
                chosen_set = tensor[experiment][metric][model]
                result = dict_set_create(result, [experiment, metric, model], chosen_set)
                if axes > 0:
                    chosen_values = np.array(list(chosen_set.values()))
                    acc_value = accumulate_function(chosen_values)
                    result = dict_set_create(result, [experiment, metric, model], acc_value)
            if axes > 1:
                chosen_values = np.array(list(result[experiment][metric].values()))
                acc_value = accumulate_function(chosen_values)
                result = dict_set_create(result, [experiment, metric], acc_value)
    while isinstance(result, dict) and len(result.keys()) == 1:
        result = result[list(result.keys())[0]]
    return result


def get_mean_rouge(df, experiment="sum_main", mean_function=np.mean):
    filter_keywords = [experiment, "rouge1", "rouge2", "rougeL"]
    rouge_scores = filter_and_accumulate(df, axes=1, filter_keywords=filter_keywords, accumulate_type="average")
    rouge_names = list(rouge_scores.keys())
    model_names = sorted({k2 for v in rouge_scores.values() for k2 in v.keys()})
    rouge_array = np.full((len(rouge_names), len(model_names)), np.nan)
    for i, k1 in enumerate(rouge_names):
        for j, k2 in enumerate(model_names):
            if k2 in rouge_scores[k1]:
                rouge_array[i, j] = rouge_scores[k1][k2]
    average = mean_function(rouge_array, axis=0)
    average = {model_names[i]: average[i] for i in range(len(model_names))}
    return average


def grouped_bertrouge(df, experiment="sum_main"):
    mean_rouge_f1 = get_mean_rouge(df, experiment)
    filter_keywords = [experiment, "reference_similarity"]
    bert_scores = filter_and_accumulate(df, axes=1, filter_keywords=filter_keywords, accumulate_type="average")
    titles = [model_names_short[model] for model in all_model_names]
    mean_rouge_f1 = [mean_rouge_f1[model] for model in all_model_names]
    sim_scores = [bert_scores[model] for model in all_model_names]

    x = np.arange(len(titles))  # positions
    width = 0.4  # bar width

    fig, ax = plt.subplots(figsize=(height_in, width_in))
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='lightgrey', linestyle='--')
    # color darkred and darkblue?
    colors = ["#A5C4D4", "#7B6D8D"]
    bar1 = ax.bar(x - width / 2, mean_rouge_f1, width, label='ROUGE', color=colors[0])
    bar2 = ax.bar(x + width / 2, sim_scores, width, label='BERTScore', color=colors[1])

    ax.bar_label(bar1, fmt='%.2f', fontsize=6 * 2, padding=2)
    ax.bar_label(bar2, fmt='%.2f', fontsize=6 * 2, padding=2)

    # Labels & Formatting
    ax.set_ylabel('Score', fontsize=11 * 2)
    ax.tick_params(axis="y", labelsize=11 * 2)
    ax.set_xticks(x)
    ax.set_xticklabels(titles, rotation=15, fontsize=7 * 2)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper left", fontsize=10 * 2)

    plt.tight_layout()
    # plt.savefig(graph_dir + "summarization_final2.png", dpi=500)
    plt.show()


def grouped_bar_chart(df, experiment="sum_main"):
    filter_keywords = [experiment, "unique_2grams_ratio"]
    unique_2grams = filter_and_accumulate(df, axes=1, filter_keywords=filter_keywords, accumulate_type="average")
    unique_2grams = [unique_2grams[model] for model in all_model_names]
    filter_keywords = [experiment, "summarization_ratio"]
    summ_ratio = filter_and_accumulate(df, axes=1, filter_keywords=filter_keywords, accumulate_type="average")
    summ_ratio = [summ_ratio[model] for model in all_model_names]
    filter_keywords = [experiment, "semantic_overlap"]
    sim_original = filter_and_accumulate(df, axes=1, filter_keywords=filter_keywords, accumulate_type="average")
    sim_original = [sim_original[model] for model in all_model_names]

    titles = [model_names_short[model] for model in all_model_names]
    x = np.arange(len(titles))  # positions
    width = 0.25 * 1.12  # bar width

    # fig, ax = plt.subplots(figsize=(8, 5.3))
    fig, ax = plt.subplots(figsize=(height_in, width_in))
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='lightgrey', linestyle='--')

    # Plot bars
    colors = ["#A5C4D4", "#8499B1", "#7B6D8D"]
    darker_colors = ["#839CAF", "#687A8E", "#615871"]
    bar1 = ax.bar(x - width, unique_2grams, width, label='Unique Bigrams', color=colors[0])
    bar2 = ax.bar(x, summ_ratio, width, label='Summarization Ratio', color=colors[1])
    bar3 = ax.bar(x + width, sim_original, width, label='Similarity to Source', color=colors[2])

    ax.bar_label(bar1, fmt='%.2f', fontsize=5.5 * 2, padding=2)
    ax.bar_label(bar2, fmt='%.2f', fontsize=5.5 * 2, padding=2)
    ax.bar_label(bar3, fmt='%.2f', fontsize=5.5 * 2, padding=2)

    # Labels & Formatting
    ax.set_ylabel('Value', fontsize=11 * 2)
    ax.tick_params(axis="y", labelsize=11 * 2)
    ax.set_xticks(x)
    ax.set_xticklabels(titles, rotation=16, fontsize=8 * 2)
    ax.set_ylim(0, 1)

    offset = 0
    # Baseline line
    ref_2grams = filter_and_accumulate(df, axes=1, filter_keywords=[experiment, "unique_2grams_ratio", "reference"],
                                       accumulate_type="average")
    ax.axhline(ref_2grams, color=darker_colors[0], linestyle='--')
    ax.text(-0.95, ref_2grams + offset, f"{ref_2grams:.2f}", color=darker_colors[0], va='bottom', fontsize=7.5 * 2)
    ref_sumratio = filter_and_accumulate(df, axes=1, filter_keywords=[experiment, "summarization_ratio", "reference"],
                                         accumulate_type="average")
    ax.axhline(ref_sumratio, color=darker_colors[1], linestyle='--')
    ax.text(-0.95, ref_sumratio + offset, f"{ref_sumratio:.2f}", color=darker_colors[1], va='bottom', fontsize=7.5 * 2)
    ref_sim = filter_and_accumulate(df, axes=1, filter_keywords=[experiment, "semantic_overlap", "reference"],
                                    accumulate_type="average")
    ax.axhline(ref_sim, color=darker_colors[2], linestyle='--')
    ax.text(-0.95, ref_sim + offset, f"{ref_sim:.2f}", color=darker_colors[2], va='bottom', fontsize=7.5 * 2)

    # add black dashed line to legend
    dummy_line = mlines.Line2D([], [], color='black', linestyle='--', label='Human reference')
    handles, labels = ax.get_legend_handles_labels()
    handles.append(dummy_line)
    labels.append("Human Reference")

    # ax.legend(handles, labels, loc=(0.01, 0.73), fontsize=9 * 2, framealpha=0.8)
    ax.legend(handles, labels, bbox_to_anchor=(0., 1.02, 1., .102), loc='lower left',
              ncols=2, mode="expand", borderaxespad=0., fontsize=8 * 2, framealpha=0.8)

    plt.tight_layout()
    # plt.savefig(graph_dir + "summarization_final1.png", dpi=500)
    plt.show()


def multi_experiment_bert(df):
    chosen_experiments = ["sum_main", "sum_input", "sum_output"]
    filter_keywords = chosen_experiments + ["reference_similarity"]
    bert_scores = filter_and_accumulate(df, axes=1, filter_keywords=filter_keywords, accumulate_type="average")
    bar_groups = []
    for experiment in chosen_experiments:
        bar_group = [bert_scores[experiment]["reference_similarity"][model] for model in all_model_names]
        bar_groups.append(bar_group)

    titles = [model_names_short[model] for model in all_model_names]
    x = np.arange(len(titles))  # positions
    width = 0.3  # bar width

    #fig, ax = plt.subplots(figsize=(8, 4.5))
    fig, ax = plt.subplots(figsize=(height_in, width_in))
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='lightgrey', linestyle='--')

    bars = []
    offsets = [-width, 0, width]
    colors = ["#A5C4D4", "#8499B1", "#7B6D8D"]
    labels = ["Main Experiment", "Limited Input", "Limited Output"]
    #fmts = ['%.2f  ', '%.2f', '  %.2f']
    for i, bar_group in enumerate(bar_groups):
        bar = ax.bar(x + offsets[i], bar_group, width, label=labels[i], color=colors[i])
        #ax.bar_label(bar, fmt=fmts[i], fontsize=8 * 2, padding=2)
        bars.append(bar)

    label_positions = np.zeros((len(bars), len(bars[0])))
    offset = 0.002
    for i, container in enumerate(bars):  # bars = list of BarContainers
        patches = container.patches
        for j, bar in enumerate(patches):
            label_positions[i, j] = bar.get_height() + offset
    for i, container in enumerate(bars):  # bars = list of BarContainers
        patches = container.patches
        for j, bar in enumerate(patches):
            bar_position = bar.get_x() + bar.get_width() / 2

            if i < len(bars) - 1:
                # right neighbor slightly lower => put label higher
                if 0.0 < label_positions[i, j] - label_positions[i + 1, j] < 0.05:
                    label_positions[i, j] = label_positions[i + 1, j] + 0.03
                # right neighbor slightly higher => put right label higher
                if 0.0 <= label_positions[i + 1, j] - label_positions[i, j] < 0.05:
                    label_positions[i + 1, j] = label_positions[i, j] + 0.03

            if i > 0:
                # left neighbor slightly lower => put label higher
                if 0.0 <= label_positions[i, j] - label_positions[i - 1, j] < 0.05:
                    label_positions[i, j] = label_positions[i - 1, j] + 0.03
                # left neighbor slightly higher => put left label higher
                if 0.0 < label_positions[i - 1, j] - label_positions[i, j] < 0.05:
                    label_positions[i - 1, j] = label_positions[i, j] + 0.03

            h = bar.get_height()
            fmts = [f"{h:.2f} ", f"{h:.2f}", f" {h:.2f}"]
            fmt = fmts[i]
            ax.text(bar_position, label_positions[i, j], fmt, ha="center", va="bottom", fontsize=5.5 * 2)

    ax.set_ylabel('BERTScore', fontsize=11 * 2)
    ax.tick_params(axis="y", labelsize=11 * 2)
    ax.set_xticks(x)
    ax.set_xticklabels(titles, rotation=15, fontsize=7 * 2)
    ax.set_ylim(0, 1)

    ax.legend(loc="upper left", fontsize=9 * 2)
    plt.tight_layout()
    # plt.savefig(graph_dir + "summarization_final3.png", dpi=500)
    plt.show()


def victims_witnesses_average(result_dict, experiment_names, metric):
    filter_keyword = experiment_names + ["witnesses_" + metric]
    result_dict1 = filter_and_accumulate(result_dict, axes=1, filter_keywords=filter_keyword, accumulate_type="average")
    filter_keyword = experiment_names + ["victims_" + metric]
    result_dict2 = filter_and_accumulate(result_dict, axes=1, filter_keywords=filter_keyword, accumulate_type="average")
    result = {k: (result_dict1[k] + result_dict2[k]) / 2 for k in result_dict1.keys()}
    return result


def ner_plot(df, experiment="ner_main"):
    # plot f1, precision and recall
    precision = [victims_witnesses_average(df, ["ner_main"], "precision")[model] for model in ner_model_names]
    recall = [victims_witnesses_average(df, ["ner_main"], "recall")[model] for model in ner_model_names]
    f1 = [victims_witnesses_average(df, ["ner_main"], "f1")[model] for model in ner_model_names]
    titles = [model_names_short[model] for model in ner_model_names]
    x = np.arange(len(titles))  # positions
    width = 0.25 * 1.09  # bar width

    fig, ax = plt.subplots(figsize=(height_in, width_in))
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='lightgrey', linestyle='--')

    # Plot bars
    colors = ["#A5C4D4", "#8499B1", "#7B6D8D"]
    bar1 = ax.bar(x - width, precision, width, label='Precision', color=colors[0])
    bar2 = ax.bar(x, recall, width, label='Recall', color=colors[1])
    bar3 = ax.bar(x + width, f1, width, label='F1-score', color=colors[2])

    ax.bar_label(bar1, fmt='%.2f  ', fontsize=6 * 2, padding=2)
    ax.bar_label(bar2, fmt='%.2f', fontsize=6 * 2, padding=2)
    ax.bar_label(bar3, fmt='  %.2f', fontsize=6 * 2, padding=2)

    ax.set_ylabel('Value', fontsize=11 * 2)
    ax.tick_params(axis="y", labelsize=11 * 2)
    ax.set_xticks(x)
    ax.set_xticklabels(titles, rotation=15, fontsize=10 * 2)
    ax.set_ylim(0, 1)
    plt.legend(loc="upper left", fontsize=10 * 2, framealpha=0.0, ncols=2)

    plt.tight_layout()
    # plt.savefig(graph_dir + "ner_final1.png", dpi=500)
    plt.show()


def victims_witnesses_plot(df, experiment="ner_main"):
    # victim-witness f1
    filter_keyword = [experiment, "witnesses_f1", "victims_f1"]
    f1_scores = filter_and_accumulate(df, axes=1, filter_keywords=filter_keyword, accumulate_type="average")
    victims_f1 = [f1_scores["victims_f1"][model] for model in ner_model_names]
    witnesses_f1 = [f1_scores["witnesses_f1"][model] for model in ner_model_names]

    titles = [model_names_short[model] for model in ner_model_names]
    x = np.arange(len(titles))  # positions
    width = 0.4  # bar width

    fig, ax = plt.subplots(figsize=(height_in, width_in))
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='lightgrey', linestyle='--')
    # colors darkred, darkblue
    bar1 = ax.bar(x - width / 2, victims_f1, width, label='Victims')
    bar2 = ax.bar(x + width / 2, witnesses_f1, width, label='Witnesses')

    ax.bar_label(bar1, fmt='%.2f', fontsize=11, padding=2)
    ax.bar_label(bar2, fmt='%.2f', fontsize=11, padding=2)

    # Labels & Formatting
    ax.set_ylabel('F1-score', fontsize=14)
    ax.tick_params(axis="y", labelsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels(titles, rotation=15, fontsize=12)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper left", fontsize=12)

    plt.tight_layout()
    # plt.savefig(graph_dir + "ner_final2.png", dpi=500)
    plt.show()


def multi_experiment_f1(dfs):
    chosen_experiments = ["ner_main", "ner_llm"]
    bar_group1 = [victims_witnesses_average(dfs, ["ner_main"], "f1")[model] for model in ner_model_names]
    bar_group2 = [victims_witnesses_average(dfs, ["ner_llm"], "f1")[model] for model in ner_model_names]
    bar_group3 = [victims_witnesses_average(dfs, ["ner_sum"], "f1")[model] for model in ner_model_names]
    bar_group4 = [victims_witnesses_average(dfs, ["ner_pipeline"], "f1")[model] for model in ner_model_names]
    bar_groups = [bar_group1, bar_group2, bar_group3, bar_group4]

    titles = [model_names_short[model] for model in ner_model_names]
    x = np.arange(len(titles))  # positions
    width = 0.2 * 1.08  # bar width

    fig, ax = plt.subplots(figsize=(height_in, width_in))
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='lightgrey', linestyle='--')

    bars = []
    offsets = [-1.5 * width, -0.5 * width, 0.5 * width, 1.5 * width]
    colors = ["darkgreen", "darkorange", "purple", "blue"]
    labels = ["main", "LLM combination", "Reference summary", "LLM summary"]
    for i, bar_group in enumerate(bar_groups):
        bar = ax.bar(x + offsets[i], bar_group, width, label=labels[i])
        bars.append(bar)

    ax.bar_label(bars[0], fmt='%.2f  ', fontsize=8, padding=2)
    ax.bar_label(bars[1], fmt='%.2f', fontsize=8, padding=2)
    ax.bar_label(bars[2], fmt='%.2f', fontsize=8, padding=2)
    ax.bar_label(bars[3], fmt='  %.2f', fontsize=8, padding=2)

    ax.set_ylabel('F1-score', fontsize=14)
    ax.tick_params(axis="y", labelsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels(titles, rotation=15, fontsize=12)
    ax.set_ylim(0, 1)

    ax.legend(loc="upper left", fontsize=11, ncol=2)
    plt.tight_layout()
    # plt.savefig(graph_dir + "ner_experiments.png", dpi=300)
    # plt.savefig(graph_dir + "ner_final3.png", dpi=500)
    plt.show()


def three_experiment_plot(dfs):
    ner_main = [victims_witnesses_average(dfs, ["ner_main"], "f1")[model] for model in ner_model_names]
    ner_llm = [victims_witnesses_average(dfs, ["ner_llm"], "f1")[model] for model in ner_model_names]
    ner_input = [victims_witnesses_average(dfs, ["ner_input"], "f1")[model] for model in ner_model_names]
    class_main = [class_micro_f1(dfs, "class_main", mode="class")[-1][model] for model in ner_model_names]
    class_input = [class_micro_f1(dfs, "class_input", mode="class")[-1][model] for model in ner_model_names]
    bar_group1 = np.mean([ner_main, class_main], axis=0)
    bar_group3 = np.mean([ner_input, class_input], axis=0)
    bar_groups = [bar_group1, ner_llm, bar_group3]

    total_mean_main = np.mean(bar_group1)
    total_mean_input = np.mean(bar_group3)
    print("Difference in Average between main and input experiments:", total_mean_main - total_mean_input)

    titles = [model_names_short[model] for model in ner_model_names]
    x = np.arange(len(titles))  # positions
    width = 0.3  # bar width

    fig, ax = plt.subplots(figsize=(height_in, width_in))
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='lightgrey', linestyle='--')

    bars = []
    offsets = [-width, 0, width]
    labels = ["Main Experiment", "LLM Combination", "Limited Input"]
    colors = ["#A5C4D4", "#8499B1", "#7B6D8D"]
    for i, bar_group in enumerate(bar_groups):
        bar = ax.bar(x + offsets[i], bar_group, width, label=labels[i], color=colors[i])
        bars.append(bar)

    ax.bar_label(bars[0], fmt='%.2f  ', fontsize=6.5 * 2, padding=2)
    ax.bar_label(bars[1], fmt='%.2f', fontsize=6.5 * 2, padding=2)
    ax.bar_label(bars[2], fmt='%.2f', fontsize=6.5 * 2, padding=2)

    ax.set_ylabel('F1-score', fontsize=11 * 2)
    ax.tick_params(axis="y", labelsize=11 * 2)
    ax.set_xticks(x)
    ax.set_xticklabels(titles, rotation=13, fontsize=9 * 2)
    ax.set_ylim(0, 1)

    ax.legend(loc="upper left", fontsize=10 * 2, ncol=2, framealpha=0)
    plt.tight_layout()
    # plt.savefig(graph_dir + "ner_experiments.png", dpi=300)
    # plt.savefig(graph_dir + "ner_final3.png", dpi=500)
    plt.show()


def pipeline_approach(dfs):
    bar_group1 = [victims_witnesses_average(dfs, ["ner_sum"], "f1")[model] for model in ner_model_names]
    bar_group2 = [victims_witnesses_average(dfs, ["ner_main"], "f1")[model] for model in ner_model_names]
    bar_group3 = [victims_witnesses_average(dfs, ["ner_pipeline"], "f1")[model] for model in ner_model_names]
    bar_groups = [bar_group1, bar_group2, bar_group3]

    titles = [model_names_short[model] for model in ner_model_names]
    x = np.arange(len(titles))  # positions
    width = 0.3  # bar width

    fig, ax = plt.subplots(figsize=(height_in, width_in))
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='lightgrey', linestyle='--')

    bars = []
    offsets = [-width, 0, width]
    labels = ["NER on Reference Summary", "NER on Source Text", "Pipeline Approach"]
    colors = ["#A5C4D4", "#8499B1", "#7B6D8D"]
    for i, bar_group in enumerate(bar_groups):
        bar = ax.bar(x + offsets[i], bar_group, width, label=labels[i], color=colors[i])
        bars.append(bar)

    label_positions = np.zeros((len(bars), len(bars[0])))
    offset = 0.002
    for i, container in enumerate(bars):  # bars = list of BarContainers
        patches = container.patches
        for j, bar in enumerate(patches):
            label_positions[i, j] = bar.get_height() + offset
    for i, container in enumerate(bars):  # bars = list of BarContainers
        patches = container.patches
        for j, bar in enumerate(patches):
            bar_position = bar.get_x() + bar.get_width() / 2

            if i < len(bars) - 1:
                # right neighbor slightly lower => put label higher
                if 0.0 < label_positions[i, j] - label_positions[i + 1, j] < 0.05:
                    label_positions[i, j] = label_positions[i + 1, j] + 0.03
                # right neighbor slightly higher => put right label higher
                if 0.0 <= label_positions[i + 1, j] - label_positions[i, j] < 0.05:
                    label_positions[i + 1, j] = label_positions[i, j] + 0.03

            if i > 0:
                # left neighbor slightly lower => put label higher
                if 0.0 <= label_positions[i, j] - label_positions[i - 1, j] < 0.05:
                    label_positions[i, j] = label_positions[i - 1, j] + 0.03
                # left neighbor slightly higher => put left label higher
                if 0.0 < label_positions[i - 1, j] - label_positions[i, j] < 0.05:
                    label_positions[i - 1, j] = label_positions[i, j] + 0.03

            h = bar.get_height()
            ax.text(bar_position, label_positions[i, j], f"{h:.2f}", ha="center", va="bottom")

    ax.set_ylabel('F1-score', fontsize=11 * 2)
    ax.tick_params(axis="y", labelsize=11 * 2)
    ax.set_xticks(x)
    ax.set_xticklabels(titles, rotation=18, fontsize=8 * 2)
    ax.set_ylim(0, 1)

    ax.legend(loc="upper left", fontsize=8 * 2, ncols=2, framealpha=0)
    # ax.legend(loc="upper left")
    # plt.tight_layout()
    # plt.savefig(graph_dir + "ner_experiments.png", dpi=300)
    # plt.savefig(graph_dir + "ner_final3.png", dpi=500)
    plt.show()


def class_micro_f1(result_dict, experiment, mode="class"):
    metric_names = [mode + "_" + m for m in ["tp", "fp", "fn"]]
    filter_keywords = [experiment] + metric_names
    filter_results = filter_and_accumulate(result_dict, axes=1, filter_keywords=filter_keywords, accumulate_type="sum")
    tp = np.array([filter_results[mode + "_tp"][model] for model in ner_model_names])
    fp = np.array([filter_results[mode + "_fp"][model] for model in ner_model_names])
    fn = np.array([filter_results[mode + "_fn"][model] for model in ner_model_names])
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    f1 = 2 * precision * recall / (precision + recall)
    precision = {ner_model_names[i]: precision[i] for i in range(len(ner_model_names))}
    recall = {ner_model_names[i]: recall[i] for i in range(len(ner_model_names))}
    f1 = {ner_model_names[i]: f1[i] for i in range(len(ner_model_names))}
    return precision, recall, f1


def ner_micro_f1(result_dict, experiment_name, names_type="victims"):
    metric_names = [names_type + "_" + metric for metric in ["tp", "fp", "fn"]]
    filter_keywords = metric_names + [experiment_name]
    filter_results = filter_and_accumulate(result_dict, axes=1, filter_keywords=filter_keywords, accumulate_type="sum")
    tp = np.array([filter_results[names_type + "_tp"][model] for model in ner_model_names])
    fp = np.array([filter_results[names_type + "_fp"][model] for model in ner_model_names])
    fn = np.array([filter_results[names_type + "_fn"][model] for model in ner_model_names])
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    f1 = 2 * precision * recall / (precision + recall)
    precision = {ner_model_names[i]: precision[i] for i in range(len(ner_model_names))}
    recall = {ner_model_names[i]: recall[i] for i in range(len(ner_model_names))}
    f1 = {ner_model_names[i]: f1[i] for i in range(len(ner_model_names))}
    return precision, recall, f1


def overall_micro_f1(result_dict, experiment_names):
    tp = 0
    fp = 0
    fn = 0
    for experiment in experiment_names:
        if "class_" in experiment:
            metric_names = ["class_" + m for m in ["tp", "fp", "fn"]]
            filter_keywords = [experiment] + metric_names
            filter_results = filter_and_accumulate(result_dict, axes=1, filter_keywords=filter_keywords,
                                                   accumulate_type="sum")
            tp += np.array([filter_results["class_tp"][model] for model in ner_model_names])
            fp += np.array([filter_results["class_fp"][model] for model in ner_model_names])
            fn += np.array([filter_results["class_fn"][model] for model in ner_model_names])
        if "ner_" in experiment:
            metric_names = ["victims_tp", "victims_fp", "victims_fn", "witnesses_tp", "witnesses_fp", "witnesses_fn"]
            filter_keywords = [experiment] + metric_names
            filter_results = filter_and_accumulate(result_dict, axes=1, filter_keywords=filter_keywords,
                                                   accumulate_type="sum")
            tp += np.array([filter_results["victims_tp"][model] for model in ner_model_names])
            fp += np.array([filter_results["victims_fp"][model] for model in ner_model_names])
            fn += np.array([filter_results["victims_fn"][model] for model in ner_model_names])
            tp += np.array([filter_results["witnesses_tp"][model] for model in ner_model_names])
            fp += np.array([filter_results["witnesses_fp"][model] for model in ner_model_names])
            fn += np.array([filter_results["witnesses_fn"][model] for model in ner_model_names])
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    f1 = 2 * precision * recall / (precision + recall)
    precision = {ner_model_names[i]: precision[i] for i in range(len(ner_model_names))}
    recall = {ner_model_names[i]: recall[i] for i in range(len(ner_model_names))}
    f1 = {ner_model_names[i]: f1[i] for i in range(len(ner_model_names))}
    return precision, recall, f1


def class_metrics_plot(result_dict, experiment="class_main"):
    strict_f1 = [class_micro_f1(result_dict, experiment, mode="strict")[-1][model] for model in ner_model_names]
    class_f1 = [class_micro_f1(result_dict, experiment, mode="class")[-1][model] for model in ner_model_names]
    nice_f1 = [class_micro_f1(result_dict, experiment, mode="nice")[-1][model] for model in ner_model_names]

    bar_groups = [strict_f1, class_f1, nice_f1]

    titles = [model_names_short[model] for model in ner_model_names]
    x = np.arange(len(titles))  # positions
    width = 0.3  # bar width

    fig, ax = plt.subplots(figsize=(height_in, width_in))
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='lightgrey', linestyle='--')

    bars = []
    offsets = [-width, 0, width]
    labels = ["strict", "class", "nice"]
    colors = ["#A5C4D4", "#8499B1", "#7B6D8D"]
    for i, bar_group in enumerate(bar_groups):
        bar = ax.bar(x + offsets[i], bar_group, width, label=labels[i], color=colors[i])
        bars.append(bar)

    label_positions = np.zeros((len(bars), len(bars[0])))
    offset = 0.002
    for i, container in enumerate(bars):  # bars = list of BarContainers
        patches = container.patches
        for j, bar in enumerate(patches):
            label_positions[i, j] = bar.get_height() + offset
    for i, container in enumerate(bars):  # bars = list of BarContainers
        patches = container.patches
        for j, bar in enumerate(patches):
            bar_position = bar.get_x() + bar.get_width() / 2

            if i < len(bars) - 1:
                # right neighbor slightly lower => put label higher
                if 0.0 < label_positions[i, j] - label_positions[i + 1, j] < 0.05:
                    label_positions[i, j] = label_positions[i + 1, j] + 0.04
                # right neighbor slightly higher => put right label higher
                if 0.0 <= label_positions[i + 1, j] - label_positions[i, j] < 0.05:
                    label_positions[i + 1, j] = label_positions[i, j] + 0.04

            if i > 0:
                # left neighbor slightly lower => put label higher
                if 0.0 <= label_positions[i, j] - label_positions[i - 1, j] < 0.05:
                    label_positions[i, j] = label_positions[i - 1, j] + 0.04
                # left neighbor slightly higher => put left label higher
                if 0.0 < label_positions[i - 1, j] - label_positions[i, j] < 0.05:
                    label_positions[i - 1, j] = label_positions[i, j] + 0.04

            h = bar.get_height()
            ax.text(bar_position, label_positions[i, j], f"{h:.2f}", ha="center", va="bottom")

    ax.set_ylabel('Micro F1-score', fontsize=11 * 2)
    ax.tick_params(axis="y", labelsize=11 * 2)
    ax.set_xticks(x)
    ax.set_xticklabels(titles, rotation=18, fontsize=8 * 2)
    ax.set_ylim(0, 1)

    ax.legend(loc="upper left", fontsize=8 * 2, ncols=2, framealpha=0)
    # ax.legend(loc="upper left")
    # plt.tight_layout()
    # plt.savefig(graph_dir + "ner_experiments.png", dpi=300)
    # plt.savefig(graph_dir + "ner_final3.png", dpi=500)
    plt.show()


def final_pipeline_plot(result_dict, average_type="micro"):
    if average_type == "micro":
        average_sum = [overall_micro_f1(result_dict, ["class_sum", "ner_sum"])[-1][model] for model in ner_model_names]
        average_main = [overall_micro_f1(result_dict, ["class_main", "ner_main"])[-1][model] for model in
                        ner_model_names]
        average_pipeline = [overall_micro_f1(result_dict, ["class_pipeline", "ner_pipeline"])[-1][model] for model in
                            ner_model_names]
    else:
        ner_sum = [victims_witnesses_average(result_dict, ["ner_sum"], "f1")[model] for model in ner_model_names]
        ner_main = [victims_witnesses_average(result_dict, ["ner_main"], "f1")[model] for model in ner_model_names]
        ner_pipeline = [victims_witnesses_average(result_dict, ["ner_pipeline"], "f1")[model] for model in
                        ner_model_names]
        filter_keyword = ["class_main", "class_sum", "class_pipeline", "class_f1"]
        filtered_results = filter_and_accumulate(result_dict, axes=1, filter_keywords=filter_keyword,
                                                 accumulate_type="average")
        class_sum = [filtered_results["class_sum"]["class_f1"][model] for model in ner_model_names]
        class_main = [filtered_results["class_main"]["class_f1"][model] for model in ner_model_names]
        class_pipeline = [filtered_results["class_pipeline"]["class_f1"][model] for model in ner_model_names]
        average_sum = np.mean([ner_sum, class_sum], axis=0)
        average_main = np.mean([ner_main, class_main], axis=0)
        average_pipeline = np.mean([ner_pipeline, class_pipeline], axis=0)
    bar_groups = [average_sum, average_main, average_pipeline]

    titles = [model_names_short[model] for model in ner_model_names]
    x = np.arange(len(titles))  # positions
    width = 0.3  # bar width

    fig, ax = plt.subplots(figsize=(height_in, width_in))
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='lightgrey', linestyle='--')

    bars = []
    offsets = [-width, 0, width]
    labels = ["NER on Reference Summary", "NER on Source Text", "Pipeline Approach"]
    colors = ["#A5C4D4", "#8499B1", "#7B6D8D"]
    for i, bar_group in enumerate(bar_groups):
        bar = ax.bar(x + offsets[i], bar_group, width, label=labels[i], color=colors[i])
        bars.append(bar)

    label_positions = np.zeros((len(bars), len(bars[0])))
    offset = 0.002
    for i, container in enumerate(bars):  # bars = list of BarContainers
        patches = container.patches
        for j, bar in enumerate(patches):
            label_positions[i, j] = bar.get_height() + offset
    for i, container in enumerate(bars):  # bars = list of BarContainers
        patches = container.patches
        for j, bar in enumerate(patches):
            bar_position = bar.get_x() + bar.get_width() / 2

            if i < len(bars) - 1:
                # right neighbor slightly lower => put label higher
                if 0.0 < label_positions[i, j] - label_positions[i + 1, j] < 0.05:
                    label_positions[i, j] = label_positions[i + 1, j] + 0.03
                # right neighbor slightly higher => put right label higher
                if 0.0 <= label_positions[i + 1, j] - label_positions[i, j] < 0.05:
                    label_positions[i + 1, j] = label_positions[i, j] + 0.03

            if i > 0:
                # left neighbor slightly lower => put label higher
                if 0.0 <= label_positions[i, j] - label_positions[i - 1, j] < 0.05:
                    label_positions[i, j] = label_positions[i - 1, j] + 0.03
                # left neighbor slightly higher => put left label higher
                if 0.0 < label_positions[i - 1, j] - label_positions[i, j] < 0.05:
                    label_positions[i - 1, j] = label_positions[i, j] + 0.03

            h = bar.get_height()
            ax.text(bar_position, label_positions[i, j], f"{h:.2f}", ha="center", va="bottom")

    ax.set_ylabel('F1-score', fontsize=11 * 2)
    ax.tick_params(axis="y", labelsize=11 * 2)
    ax.set_xticks(x)
    ax.set_xticklabels(titles, rotation=18, fontsize=10 * 2)
    ax.set_ylim(0, 1)

    ax.legend(loc="upper left", fontsize=10 * 2, ncols=2, framealpha=0)
    # ax.legend(loc="upper left")
    plt.tight_layout()
    # plt.savefig(graph_dir + "ner_experiments.png", dpi=300)
    # plt.savefig(graph_dir + "ner_final3.png", dpi=500)
    plt.show()


def ner_split_plot(result_dict):
    victims_f1 = [ner_micro_f1(result_dict, "ner_main", names_type="victims")[-1][model] for model in ner_model_names]
    witnesses_f1 = [ner_micro_f1(result_dict, "ner_main", names_type="witnesses")[-1][model] for model in
                    ner_model_names]
    class_f1 = [class_micro_f1(result_dict, "class_main")[-1][model] for model in ner_model_names]

    bar_groups = [victims_f1, witnesses_f1, class_f1]

    titles = [model_names_short[model] for model in ner_model_names]
    x = np.arange(len(titles))  # positions
    width = 0.3  # bar width

    fig, ax = plt.subplots(figsize=(height_in, width_in))
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='lightgrey', linestyle='--')

    bars = []
    offsets = [-width, 0, width]
    labels = ["Victim Names", "Witness Names", "Type of Crime"]
    colors = ["#A5C4D4", "#8499B1", "#7B6D8D"]
    for i, bar_group in enumerate(bar_groups):
        bar = ax.bar(x + offsets[i], bar_group, width, label=labels[i], color=colors[i])
        bars.append(bar)

    label_positions = np.zeros((len(bars), len(bars[0])))
    offset = 0.002
    for i, container in enumerate(bars):  # bars = list of BarContainers
        patches = container.patches
        for j, bar in enumerate(patches):
            label_positions[i, j] = bar.get_height() + offset
    for i, container in enumerate(bars):  # bars = list of BarContainers
        patches = container.patches
        for j, bar in enumerate(patches):
            bar_position = bar.get_x() + bar.get_width() / 2

            if i < len(bars) - 1:
                # right neighbor slightly lower => put label higher
                if 0.0 < label_positions[i, j] - label_positions[i + 1, j] < 0.05:
                    label_positions[i, j] = label_positions[i + 1, j] + 0.03
                # right neighbor slightly higher => put right label higher
                if 0.0 <= label_positions[i + 1, j] - label_positions[i, j] < 0.05:
                    label_positions[i + 1, j] = label_positions[i, j] + 0.03

            if i > 0:
                # left neighbor slightly lower => put label higher
                if 0.0 <= label_positions[i, j] - label_positions[i - 1, j] < 0.05:
                    label_positions[i, j] = label_positions[i - 1, j] + 0.03
                # left neighbor slightly higher => put left label higher
                if 0.0 < label_positions[i - 1, j] - label_positions[i, j] < 0.05:
                    label_positions[i - 1, j] = label_positions[i, j] + 0.03

            h = bar.get_height()
            ax.text(bar_position, label_positions[i, j], f"{h:.2f}", ha="center", va="bottom")

    ax.set_ylabel('F1-score', fontsize=11 * 2)
    ax.tick_params(axis="y", labelsize=11 * 2)
    ax.set_xticks(x)
    ax.set_xticklabels(titles, rotation=18, fontsize=10 * 2)
    ax.set_ylim(0, 1)

    ax.legend(loc="upper left", fontsize=10 * 2, ncols=2, framealpha=0)
    # ax.legend(loc="upper left")
    plt.tight_layout()
    # plt.savefig(graph_dir + "ner_experiments.png", dpi=300)
    # plt.savefig(graph_dir + "ner_final3.png", dpi=500)
    plt.show()


def print_sum_scores(result_dict):
    filter_keyword = ["sum_main", 'unique_2grams_ratio', 'summarization_ratio', 'semantic_overlap',
                      'reference_similarity']
    filtered_results = filter_and_accumulate(result_dict, axes=1, filter_keywords=filter_keyword,
                                             accumulate_type="average")
    unique_2grams = filtered_results["unique_2grams_ratio"]
    sum_ratio = filtered_results["summarization_ratio"]
    semantic_overlap = filtered_results["semantic_overlap"]
    bert = filtered_results["reference_similarity"]
    rouge = get_mean_rouge(result_dict)
    filter_keyword = ["sum_main", 'unique_2grams_ratio', 'summarization_ratio', 'semantic_overlap',
                      'reference_similarity']
    filtered_results = filter_and_accumulate(result_dict, axes=1, filter_keywords=filter_keyword,
                                             accumulate_type="std")
    unique_2grams_std = filtered_results["unique_2grams_ratio"]
    sum_ratio_std = filtered_results["summarization_ratio"]
    semantic_overlap_std = filtered_results["semantic_overlap"]
    bert_std = filtered_results["reference_similarity"]
    rouge_std = get_mean_rouge(result_dict, mean_function=np.std)
    format = lambda mean, std: f"{mean:.4f}\\std" + "{" + f"{std:.3f}" + "}"
    s = ""
    for model in all_model_names:
        s += model_names_short[model]
        s += " & " + format(bert[model], bert_std[model])
        s += " & " + format(rouge[model], rouge_std[model])
        s += " & " + format(unique_2grams[model], unique_2grams_std[model])
        s += " & " + format(sum_ratio[model], sum_ratio_std[model])
        s += " & " + format(semantic_overlap[model], semantic_overlap_std[model]) + "\\\\\n"
    s += "\\hline\n"
    s += "Reference & 1.0 & 1.0 & " + format(unique_2grams["reference"], unique_2grams_std["reference"])
    s += " & " + format(sum_ratio["reference"], sum_ratio_std["reference"])
    s += " & " + format(semantic_overlap["reference"], semantic_overlap_std["reference"]) + "\\\\\n"
    print(s)


def print_ner_scores(result_dict):
    prec, rec, f1 = overall_micro_f1(result_dict, experiment_names=["ner_main", "class_main"])
    s = ""
    format = lambda mean: f"{mean:.4f}"
    for model in ner_model_names:
        s += model_names_short[model]
        s += " & " + format(prec[model]) + " & " + format(rec[model]) + " & " + format(f1[model]) + "\\\\\n"
    print(s)


def main():
    result_dict = create_tensor()
    grouped_bar_chart(result_dict)
    multi_experiment_bert(result_dict)
    # victims_witnesses_plot(result_dict)
    multi_experiment_f1(result_dict)
    # three_experiment_plot(result_dict)
    # pipeline_approach(result_dict)
    grouped_bertrouge(result_dict)
    ner_plot(result_dict)
    # class_metrics_plot(result_dict)
    final_pipeline_plot(result_dict=result_dict, average_type="micro")
    ner_split_plot(result_dict)
    # print_sum_scores(result_dict)
    # print_ner_scores(result_dict)


main()
