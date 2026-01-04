import json
import os
import re
from rapidfuzz import fuzz


def check_completion(file_name, model_names, text_ids):
    with open(file_name, 'r') as f:
        data = json.load(f)
    missing = []
    for model_name in model_names:
        for text_id in text_ids:
            if str(text_id) in data.keys() and model_name in data[str(text_id)].keys():
                # check if an empty string was stored after a model error
                if "prediction" in data[str(text_id)][model_name].keys() and data[str(text_id)][model_name][
                    "prediction"] in ["", "error"]:
                    missing.append((model_name, text_id))
                if "summary" in data[str(text_id)][model_name].keys() and data[str(text_id)][model_name]["summary"] in [
                    "", "error"]:
                    missing.append((model_name, text_id))
            else:
                missing.append((model_name, text_id))
    return missing


def get_text(url, text_dataset_path, include_header=False):
    """
    Return text with or without the header given the url from the csv file
    :param include_header: whether or not to include the automatically generated header with metadata
    :param text_dataset_path: path to the dataset as text files
    :param url: url to the file to get the text for
    :return: str, text of the hearing file
    """
    filename = (text_dataset_path + "_".join(url.split("/")[-2:]))[:-4] + ".txt"
    with open(filename, "r") as f:
        text = f.read()
    if not include_header:
        text = text[re.search(r"------+", text).span()[1]:]
    return text


def manual_json_combination(texts):
    # combine all LLM answers in texts into a single json file
    victims = []
    witnesses = []
    for text in texts:
        dictionary = parse_json_answer(text)

        # add victims and witnesses to the list
        if "victims" in dictionary.keys():
            new_victims = dictionary["victims"]
            victims = add_names(new_victims, victims)

        if "witnesses" in dictionary.keys():
            new_witnesses = dictionary["witnesses"]
            witnesses = add_names(new_witnesses, witnesses)

    # make first letters of names uppercase
    victims = [v.title() for v in victims]
    witnesses = [w.title() for w in witnesses]
    return {
        "victims": victims,
        "witnesses": witnesses
    }


def add_names(new_persons, persons_list):
    # concatenate the two list and remove duplicates
    compare_function = fuzzy_matching

    if isinstance(new_persons, str):
        new_persons = [new_persons]
    if not isinstance(new_persons, list):
        return persons_list

    # remove additional stacked list
    new_persons_new = []
    for name in new_persons:
        if isinstance(name, list) and len(name) == 1:
            new_persons_new.append(str(name[0]))
        else:
            new_persons_new.append(str(name))
    new_persons = new_persons_new

    # make everything lowercase and remove descriptions like "John's mother"
    new_persons = [n.lower() for n in new_persons if '\'' not in n]

    # collect duplicates to later remove them
    duplicates = ["null", "none", "na", "0"]
    for new_person in new_persons:
        for compare_person in persons_list:
            if compare_function(compare_person, new_person):
                if len(new_person) > len(compare_person):  # new name is longer, replace the old one
                    duplicates.append(compare_person)
                elif len(new_person) == len(compare_person):  # perfect match, don't remove anything
                    pass
                else:  # new name is shorter, remove it
                    duplicates.append(new_person)

    # concatenate the list and remove duplicates
    new_list = list(set([p for p in persons_list + new_persons if p not in duplicates]))

    return new_list


def parse_json_answer(answer):
    if isinstance(answer, dict):
        return answer
    # check if there is a json somewhere in the answer
    if not ('{' in answer and '}' in answer):
        answer = "{" + answer + "}"
    else:
        # remove any additional text that might have been generated around the json
        answer = answer[answer.find('{'): answer.find('}') + 1]

    # make sure we're using double quotes
    answer = answer.replace("\'", "\"")

    answer = answer.lower()

    # try reading the answer as json
    try:
        dictionary = json.loads(answer)
    except json.decoder.JSONDecodeError as e:
        dictionary = {"victims": [], "witnesses": []}

    # models sometimes put key names in singular
    if "victim" in dictionary.keys():
        dictionary["victims"] = dictionary["victim"]
        del dictionary["victim"]
    if "witness" in dictionary.keys():
        dictionary["witnesses"] = dictionary["witness"]
        del dictionary["witness"]

    # convert None answers to []
    for key in dictionary.keys():
        if not dictionary[key]:
            dictionary[key] = []
        elif isinstance(dictionary[key], list):
            dictionary[key] = [v for v in dictionary[key] if v]
    return dictionary


def fuzzy_matching(name1, name2, threshold=0.75, return_score=False):
    # token set ratio, fuzzy metric that is robust to adding/removing tokens (e.g. middle names)
    # remove common prefixes and '.'
    common_prefixes = ["ms", "mr", "mrs", "mama", "father", "reverend", "dr", "adv", ""]
    name1 = name1.lower()
    name2 = name2.lower()
    name1 = " ".join([n for n in name1.replace(".", "").split(" ") if n not in common_prefixes])
    name2 = " ".join([n for n in name2.replace(".", "").split(" ") if n not in common_prefixes])
    score = fuzz.token_set_ratio(name1, name2) / 100.0  # normalize by dividing by 100
    # return True if the similarity is high
    if return_score:
        return score
    return score >= threshold


def extract_classes(texts, all_classes):
    detected_classes = []
    for cl in all_classes:
        for text in texts:
            if cl in text:
                detected_classes.append(cl)
    return list(set(detected_classes))


def save_result(file_name, result_dict, model_name, text_id):
    if not os.path.isfile(file_name):
        data = {str(text_id): {model_name: result_dict}}
    else:
        with open(file_name, 'r') as f:
            data = json.load(f)
        if str(text_id) not in data.keys():
            data[str(text_id)] = {}
        data[str(text_id)][model_name] = result_dict

    with open(file_name, 'w') as f:
        json.dump(data, f)


def get_summary(sum_file_name, model_name, text_id):
    with open(sum_file_name, 'r') as f:
        data = json.load(f)
    summaries = data[str(text_id)]
    if not model_name or model_name not in summaries.keys():
        raise Exception(f"No generated summary found for model {model_name}, text {text_id} in file {sum_file_name}")
    return summaries[model_name]["summary"]


def delete_results(file):
    k = input("Do you really want to delete the results?")
    if k in ["y", "yes"]:
        with open(file, 'w') as f:
            json.dump({}, f)
