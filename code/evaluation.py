import json

import nltk
from collections import Counter

import re
import torch.nn

from rouge_score import rouge_scorer
from transformers import AutoTokenizer, AutoModel

from helper_functions import fuzzy_matching, save_result


def unique_ngrams_ratio(text, n=2):
    # should be around 0.7-0.9 for good summaries. Too high means incoherent text, too low means repetetive
    tokens = nltk.word_tokenize(text)
    # all ngrams in the text
    ngrams = [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]
    # Counter creates dictionary of n-gram : count
    ngram_counts = Counter(ngrams)
    # count how many of them appear exactly once
    unique_ngrams = sum(1 for count in ngram_counts.values() if count == 1)

    total_ngrams = len(ngrams)
    if total_ngrams == 0:
        return 0
    return unique_ngrams / total_ngrams


def summarization_ratio(summary, original):
    return len(summary) / len(original)


def semantic_overlap(summary, original):
    max_tokens = 512  # input limit of encoder
    model_name = "sentence-transformers/all-MiniLM-L6-v2"

    summary_embedding = sentencebert(summary, max_tokens, model_name)
    original_embedding = sentencebert(original, max_tokens, model_name)
    cos_sim_layer = torch.nn.CosineSimilarity()
    cos_sim = cos_sim_layer(summary_embedding, original_embedding)
    return float(cos_sim)


def sentencebert(text, max_tokens, model_name):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    sentences = nltk.sent_tokenize(text)
    chunks = []
    current_chunk = []
    for sentence in sentences:
        tokens = tokenizer.encode(sentence, truncation=False)
        # current chunk may already be larger than max tokens if there is a very, very long sentence. If so, split it inside the sentence
        while len(current_chunk) > max_tokens:
            chunks.append(current_chunk[:max_tokens - 10])
            current_chunk = current_chunk[max_tokens - 10:]
        if len(tokens) + len(current_chunk) > max_tokens:
            chunks.append(current_chunk)
            current_chunk = tokens
        else:
            current_chunk += tokens
    chunks.append(current_chunk)
    decoded = tokenizer.batch_decode(chunks, skip_special_tokens=True)

    embeddings = []
    for chunk in decoded:
        encoded_input = tokenizer(chunk, return_tensors='pt', padding=True, truncation=True)
        with torch.no_grad():
            model_output = model(**encoded_input)
        # this gives me an embedding for each token, do mean pooling to get embedding for whole chunk
        embedding = model_output.last_hidden_state.mean(dim=1)
        embeddings.append(embedding)
    # stack chunk embeddings, do mean pooling again, get rid of batch dimension
    text_embedding = torch.mean(torch.stack(embeddings), dim=0)
    return text_embedding


def rouge_score(summary, reference):
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    scores = scorer.score(reference, summary)
    return scores


def score_sum(summary, original, reference=""):
    scores = {
        "unique_2grams_ratio": unique_ngrams_ratio(summary),
        "unique_3grams_ratio": unique_ngrams_ratio(summary, n=3),
        "summarization_ratio": summarization_ratio(summary, original),
        "semantic_overlap": semantic_overlap(summary, original)
    }
    if len(reference) > 0:
        scores["reference_similarity"] = semantic_overlap(summary, reference)
        scores["rouge_score"] = rouge_score(summary, reference)
    return scores


def compare_name_lists(answer, reference):
    # calculate true positives etc., precision, recall and f1 for a single json and the reference from the victim_metadata file
    compare_function = fuzzy_matching
    # format the references in a similar list as the answer
    reference = reference.split(";")
    swapped_reference = []
    for n in reference:
        # swap first and last name
        ns = n.split(",")
        if len(ns) > 1:
            swapped_reference.append(" ".join([ns[1].strip(), ns[0].strip()]))
        else:
            swapped_reference.append(n)
    reference = swapped_reference

    # make sure answer is a list, even if there is only one name
    if not isinstance(answer, list):
        answer = [answer]
    # make sure each element of answer is a string:
    answer = [str(a) for a in answer]
    # sort names from longest to shortest. This way, unspecific names that may match multiple reference names are considered last
    answer = list(sorted(answer))

    # count matches (true positives)
    used_names = []  # remember reference names that already matched
    tp = 0
    for a in answer:
        for ref in reference:
            if ref not in used_names and compare_function(a, ref):
                tp += 1
                used_names.append(ref)
                break

    # everything that is in the answer list but did not match is a false positive
    fp = len(answer) - tp
    # everything that is in the reference list but did not match is a false negative
    fn = len(reference) - tp

    # an empty answer is just a false negative (null does not count as false positive)
    if answer == [] or answer == ["null"]:
        tp = 0
        fp = 0
        fn = len(reference)
    # empty answers count as true positives if no victims or witnesses are mentioned
    if ("No witness" in reference or "No victim" in reference) and (answer == [] or answer == ["null"]):
        tp = 1
        fp = 0
        fn = 0

    if tp + fp == 0:
        precision = 0.0
    else:
        precision = tp / (tp + fp)

    if tp + fn == 0:
        recall = 0.0
    else:
        recall = tp / (tp + fn)

    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = (2 * precision * recall) / (precision + recall)

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }


def score_ner(answer_dict, reference_victims, reference_witnesses):
    # get tp etc., precision, recall and f1 for a single answer for victims and witnesses
    # if the json does not contain the expected keys for witnesses and victims, just pass an empty result which will score to 0
    if "victims" not in answer_dict.keys():
        answer_dict["victims"] = []
    if "witnesses" not in answer_dict.keys():
        answer_dict["witnesses"] = []

    scores_victims = compare_name_lists(answer_dict["victims"], reference_victims)
    scores_witnesses = compare_name_lists(answer_dict["witnesses"], reference_witnesses)

    return {"victims": scores_victims, "witnesses": scores_witnesses}


def classification_preprocess(prediction_text, reference):
    # preprocess prediction (splitting, remove whitespace, ...)
    if isinstance(prediction_text, list) and len(prediction_text) == 1:
        prediction_text = prediction_text[0]
    if isinstance(prediction_text, str):
        # remove any comments in brackets
        prediction_text = re.sub(r"\([^)]*\)", "", prediction_text)
        markup_matches = re.findall(r"\*\*(.+?)\*\*", prediction_text)
        if markup_matches:
            prediction_list = markup_matches
        else:
            # split at , and ;
            prediction_list = re.split(r"; |, ", prediction_text)
    else:
        prediction_list = prediction_text
    for i, pred in enumerate(prediction_list):
        prediction_list[i] = prediction_list[i].strip()
        prediction_list[i] = re.sub(r"\([^)]*\)", "", prediction_list[i])
        if pred in ["beating or assault", "beating/assault", "beating"]:
            prediction_list[i] = "assault"
    prediction_list = list(set(prediction_list))

    if isinstance(reference, str):
        reference_list = [s.strip() for s in re.split(r"; |, ", reference)]
    else:
        reference_list = reference
    return prediction_list, reference_list


def classification_score(prediction_text, reference, all_classes):
    prediction_list, reference_list = classification_preprocess(prediction_text, reference)
    #print("Prediction", len(prediction_list), prediction_list)
    #print("Reference", reference_list)
    tp = 0
    fp = 0
    fn = 0
    for p in prediction_list:
        if p in reference_list and p in all_classes:
            tp += 1
        elif p in all_classes:
            # print("False positive", p)
            fp += 1
    for r in reference_list:
        if r not in prediction_list and r in all_classes:
            fn += 1
    precision = tp / (tp + fp) if tp > 0 else 0
    recall = tp / (tp + fn) if tp > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0
    return tp, fp, fn, precision, recall, f1


def nice_classification_score(prediction_text, reference, all_classes):
    #print("Prediction", prediction_text)
    #print("Reference", reference)
    tp = 0
    fp = 0
    fn = 0
    for c in all_classes:
        if c in prediction_text and c in reference:
            tp += 1
        elif c in prediction_text and c not in reference:
            #print("False positive", c)
            fp += 1
        elif c not in prediction_text and c in reference:
            fn += 1
    precision = tp / (tp + fp) if tp > 0 else 0
    recall = tp / (tp + fn) if tp > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0
    return tp, fp, fn, precision, recall, f1


def strict_classification_score(prediction_text, reference):
    prediction_list, reference_list = classification_preprocess(prediction_text, reference)
    #print("Prediction", len(prediction_list), prediction_list)
    #print("Reference", reference_list)
    tp = 0
    fp = 0
    fn = 0
    for p in prediction_list:
        if p in reference_list:
            tp += 1
        else:
            fp += 1
    for r in reference_list:
        if r not in prediction_list:
            fn += 1
    precision = tp / (tp + fp) if tp > 0 else 0
    recall = tp / (tp + fn) if tp > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0
    return tp, fp, fn, precision, recall, f1

def evaluate_classification(result_path):
    b = False
    for experiment in ["class_main", "class_input", "class_sum", "class_pipeline"]:
        result_file = result_path + experiment + ".json"
        with open(result_file, 'r') as f1:
            results = json.load(f1)
        for report_id, report_results in results.items():
            reference = report_results["reference"]["prediction"]
            for model_name, model_results in report_results.items():
                prediction = model_results["prediction"]
                if "scores" not in model_results.keys():
                    model_results["scores"] = {}
                #print(model_results["scores"].keys())
                if "class_f1" not in model_results["scores"].keys():
                    tp, fp, fn, prec, rec, f1 = classification_score(prediction, reference, classes)
                    model_results["scores"]["class_tp"] = tp
                    model_results["scores"]["class_fp"] = fp
                    model_results["scores"]["class_fn"] = fn
                    model_results["scores"]["class_prec"] = prec
                    model_results["scores"]["class_rec"] = rec
                    model_results["scores"]["class_f1"] = f1
                    #print("class", tp, fp, fn, prec, rec, f1)
                if "nice_f1" not in model_results["scores"].keys():
                    tp, fp, fn, prec, rec, f1 = nice_classification_score(prediction, reference, classes)
                    model_results["scores"]["nice_tp"] = tp
                    model_results["scores"]["nice_fp"] = fp
                    model_results["scores"]["nice_fn"] = fn
                    model_results["scores"]["nice_prec"] = prec
                    model_results["scores"]["nice_rec"] = rec
                    model_results["scores"]["nice_f1"] = f1
                    #print("nice", tp, fp, fn, prec, rec, f1)
                if "strict_f1" not in model_results["scores"].keys():
                    tp, fp, fn, prec, rec, f1 = strict_classification_score(prediction, reference)
                    model_results["scores"]["strict_tp"] = tp
                    model_results["scores"]["strict_fp"] = fp
                    model_results["scores"]["strict_fn"] = fn
                    model_results["scores"]["strict_prec"] = prec
                    model_results["scores"]["strict_rec"] = rec
                    model_results["scores"]["strict_f1"] = f1
                    #print("strict", tp, fp, fn, prec, rec, f1)
                #print(model_results["scores"])
                #k = input("Continue?")
                #if k != "y":
                #    b = True
                #    break
                #else:
                save_result(result_file, model_results, model_name, report_id)
            #if b:
            #    break
        #if b:
        #    break
