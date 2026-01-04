import nltk
import requests
from openai import OpenAI
from transformers import AutoTokenizer, PegasusForConditionalGeneration, AutoConfig, AutoModelForCausalLM
import torch

from transformers import pipeline

from minimal_version.helper_functions import manual_json_combination
from minimal_version.prompt_templates import ner_template, combine_template, sum_template, class_template, \
    ner_system_prompt, combine_system_prompt, sum_system_prompt, class_system_prompt
import tiktoken

OLLAMA_SERVER = ""
OLLAMA_AUTHORIZATION = ""
OPENROUTER_KEY = ""



class Model:
    def __init__(self, model_name, max_input=None):
        self.model_name = model_name
        self.tokenizer_name = model_name
        if model_name != "openai/gpt-4o-mini":
            self.tokenizer = AutoTokenizer.from_pretrained(self.tokenizer_name)
        if max_input:
            self.max_input_size = max_input
        else:
            self.max_input_size = self.get_model_max_tokens()
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.llm = True  # set this to false later in the baseline models
        self.template = ""
        self.token_count = 0

    def get_max_input(self, max_output=0):
        return self.max_input_size

    def summarize(self, input_text, max_length):
        return []

    def sentence_chunk(self, text, max_tokens, decode=False, pad=False):
        assert max_tokens > 0
        # split text in chunks of maximal max_tokens tokens while not splitting within a sentence
        max_tokens = max_tokens - 5  # leave some margin for special tokens added by the tokenizer
        sentences = nltk.sent_tokenize(text)
        chunks = []
        current_chunk = []
        for sentence in sentences:
            # tokenize sentence
            tokens = self.tokenize(sentence)
            # current chunk may already be larger than max tokens if there is a very, very long sentence. If so, split it in the sentence
            while len(current_chunk) > max_tokens:
                chunks.append(current_chunk[:max_tokens - 10])
                current_chunk = current_chunk[max_tokens - 10:]
            # try adding the current sentence to the current chunk and check if this would be too long
            if len(tokens) + len(current_chunk) > max_tokens:
                # we can add nothing more, store the current chunk and open the next one for the current sentence
                chunks.append(current_chunk)
                current_chunk = tokens
            else:
                # there is still space in the chunk, simply add the current sentence
                current_chunk += tokens
        # add final chunk
        chunks.append(current_chunk)

        # pad all chunks with zeros to the same length
        if pad:
            max_len = max([len(s) for s in chunks])
            for i in range(0, len(chunks)):
                while len(chunks[i]) < max_len:
                    chunks[i].append(0)

        # decode sentences
        if decode:
            chunks = [self.untokenize(chunk) for chunk in chunks]

        return chunks

    def fast_chunked_summarization(self, text, max_interm_output=600, recursion_depth=0):
        maximal_input_size = self.get_max_input(max_output=max_interm_output)
        maximal_input_size_final = self.get_max_input(max_output=600)
        # chunking
        chunks = self.sentence_chunk(text, maximal_input_size, decode=True, pad=True)
        print(
            f"Summarizing text in {len(chunks)} chunks with max input {maximal_input_size} and max output {max_interm_output}")

        # discard last chunk if it is too short
        if len(chunks) > 1 and self.count_tokens(chunks[-1]) < max_interm_output:
            chunks = chunks[:-1]

        # if there is only one chunk, skip the intermediate step
        if len(chunks) == 1 and self.count_tokens(chunks[0]) <= maximal_input_size_final:
            joined_summaries = chunks[0]
        else:
            # create intermediate summaries
            summaries = self.summarize(chunks, max_length=max_interm_output)
            # abort if an error occurred
            if "error" in summaries or "" in summaries:
                return ""
            # join intermediate summaries to joined summary
            joined_summaries = "\n".join(f"{i + 1}.:{chunk}" for i, chunk in enumerate(summaries))

        if joined_summaries == "":
            return ""

        joined_length = self.count_tokens(joined_summaries)
        print("Joined summary of length", joined_length)

        if joined_length > maximal_input_size_final:
            print(f"Recursion with input {joined_length} and max input {maximal_input_size_final}")
            # if the joined summaries are too long for the model, we have to do recursion and split them again
            recursion_depth = recursion_depth + 1
            if recursion_depth >= 5:
                print("Reached max recursion depth")
                return ""
            summary = self.fast_chunked_summarization(joined_summaries, max_interm_output,
                                                      recursion_depth=recursion_depth)
        else:
            # final summarization, max length fixed to 600
            print(f"Final summarization with maximal input {maximal_input_size_final} and maximal output 600")
            summary = self.summarize([joined_summaries], max_length=600)[0]
            if len(summary) <= 10:
                return ""
        return summary

    def tokenize(self, text):
        tokens = self.tokenizer.encode(text, truncation=False)
        return tokens

    def untokenize(self, ids):
        text = self.tokenizer.decode(ids, skip_special_tokens=True)
        return text

    def count_tokens(self, text):
        return len(self.tokenize(text))

    def get_model_max_tokens(self):
        # fix output for gemma and gpt
        if self.model_name in ["google/gemma-3-4b-it", "openai/gpt-4o-mini"]:
            return 128000

        config = AutoConfig.from_pretrained(self.model_name)

        # Pull value from config if it exists
        if hasattr(config, "max_position_embeddings"):
            max_len = config.max_position_embeddings
        elif hasattr(config, "n_positions"):
            max_len = config.n_positions
        else:
            # Fall back to tokenizer
            tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            max_len = tokenizer.model_max_length
        return max_len


class BART(Model):
    def __init__(self, model_name="facebook/bart-large-cnn", max_input=None):
        super().__init__(model_name, max_input)
        self.llm = False
        self.pipeline = pipeline("summarization", model=model_name, device=self.device)

    def summarize(self, input_text, max_length):
        # ensure that the maximal output is smaller than the minimal input (summary should be shorter than input)
        min_input = min([self.count_tokens(t) for t in input_text])
        if max_length > min_input:
            # if not reduce the max length by 5 (but not lower than 60)
            max_length = max(60, min_input - 5)
        # summarize
        with torch.no_grad():
            summary = self.pipeline(input_text, max_length=max_length, temperature=0.5,
                                    do_sample=True)
        summary = [x['summary_text'] for x in summary]
        return summary


class LLM(Model):
    def __init__(self, model_name, max_input=None):
        super().__init__(model_name, max_input)
        self.template = ""
        self.system_prompt = ""
        self.template_length = 0
        self.system_prompt_length = 0
        self.structured = True

    def set_template(self, template_type="sum"):
        if template_type == "sum":
            self.template = sum_template
            self.system_prompt = sum_system_prompt
        if template_type == "ner":
            self.template = ner_template
            self.system_prompt = ner_system_prompt
        if template_type == "class":
            self.template = class_template
            self.system_prompt = class_system_prompt
        if template_type == "combine":
            self.template = combine_template
            self.system_prompt = combine_system_prompt
        self.template_length = self.count_tokens(self.template) + self.count_tokens(self.system_prompt)

    def get_max_input(self, max_output=0):
        # if max input is reduced manually, do not include the output in the calculations
        if self.max_input_size < self.get_model_max_tokens():
            max_input = self.max_input_size - self.template_length
        else:
            max_input = self.max_input_size - self.template_length - max_output
            if self.model_name == "microsoft/phi-4":
                max_input = max_input - 2000
        return max_input

    def fast_chunked_summarization(self, text, max_interm_output=600, recursion_depth=0):
        self.set_template("sum")
        return super().fast_chunked_summarization(text, max_interm_output, recursion_depth=recursion_depth)

    def query(self, inputs, maximal_output_length=100):
        return []

    def extract_names(self, text, combine_method="fuzzy"):
        self.set_template("ner")
        max_output_length = 200
        max_split_size = self.get_max_input(max_output=max_output_length)
        # print(f"Performing NER with max input {max_split_size} and max output {max_output_length}")

        # chunk the text
        chunks = self.sentence_chunk(text, max_split_size, decode=True, pad=False)

        # extract names from all chunks
        answers = self.query(chunks)

        # concatenate the answers
        joined = "\n".join(f"{i + 1}. file:\n{chunk}" for i, chunk in enumerate(answers))

        if len(answers) == 1:
            # only one input, no combination needed
            final_answer = answers[0]
        elif combine_method == "llm":
            # let LLM combine files
            self.set_template("combine")
            final_answer = self.query([joined], max_output_length)[0]
        elif combine_method == "fuzzy":
            # manually combine files
            final_answer = manual_json_combination(answers)
        else:
            # should not happen
            Exception(f"Unknown combine method {combine_method}")
            final_answer = ""
        return final_answer

    def classify(self, text):
        self.set_template("class")
        max_output_length = 200
        max_split_size = self.get_max_input(max_output=max_output_length)
        # print(f"Performing classification with max input {max_split_size} and max output {max_output_length}")

        # chunk the text
        chunks = self.sentence_chunk(text, max_split_size, decode=True, pad=False)

        # extract names from all chunks
        answers = self.query(chunks)

        classes = ", ".join(answers)
        return classes


class TinyLlama(LLM):
    def __init__(self, model_name="TinyLlama/TinyLlama-1.1B-Chat-v0.6", max_input=None):
        super().__init__(model_name, max_input)
        self.model = AutoModelForCausalLM.from_pretrained(model_name).to(self.device)
        # self.prompt_structure = "<|system|>\n<prompt_template>\n<|user|>\n<template>\n<|user|>\n<input>\n<|assistant|>\n"
        self.prompt_structure_length = self.count_tokens("<|system|>\n\n<|user|>\n<|user|>\n<|assistant|>\n") + 10
        self.structured = False

    def set_template(self, template_type="sum"):
        super().set_template(template_type=template_type)
        # self.system_prompt = self.prompt_structure.replace("<prompt_template>", self.system_prompt)

    def get_max_input(self, max_output=0):
        max_input = super().get_max_input(max_output) - self.prompt_structure_length
        return max_input

    def summarize(self, input_text, max_length):
        if isinstance(input_text, str):
            input_text = [input_text]
        # summarize each input chunk
        model_outputs = []
        for prompt in input_text:
            messages = [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": self.template},
                {"role": "user", "content": prompt},
            ]
            # tokenize
            input_ids = self.tokenizer.apply_chat_template(messages, tokenize=True, return_tensors="pt",
                                                           add_generation_prompt=True).to(self.device)
            prompt_length = input_ids.shape[1]
            max_length = min(prompt_length, max_length)
            # prompt_text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            # pass to model
            with torch.no_grad():
                model_output_ids = self.model.generate(
                    input_ids,
                    max_new_tokens=max_length,
                    length_penalty=2.0,
                    num_beams=4,
                    early_stopping=True,
                    repetition_penalty=1.2,
                    no_repeat_ngram_size=3,
                    temperature=0.3,
                    do_sample=True,
                    top_p=0.8

                )
            # remove input prompt
            model_output_ids = model_output_ids[:, prompt_length:]
            print(f"Generated answer of length {model_output_ids.shape[1]} with max new tokens {max_length}")
            # truncate to max length
            if max_length:
                model_output_ids = model_output_ids[:, :max_length]
            # untokenize
            model_output = self.tokenizer.batch_decode(model_output_ids, skip_special_tokens=True)[0]
            model_outputs.append(model_output)
        return model_outputs

    def query(self, inputs, maximal_output_length=100):
        answers = []
        for prompt in inputs:
            messages = [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": self.template},
                {"role": "user", "content": prompt},
            ]
            # tokenize
            input_ids = self.tokenizer.apply_chat_template(messages, tokenize=True, return_tensors="pt",
                                                           add_generation_prompt=True).to(self.device)
            input_length = input_ids.shape[1]
            # prompt_text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            with torch.no_grad():
                model_output_ids = self.model.generate(
                    input_ids,
                    max_new_tokens=maximal_output_length,
                    repetition_penalty=1.2
                )
                # remove input prompt
            model_output_ids = model_output_ids[:, input_length:]
            # untokenize
            model_output = self.tokenizer.batch_decode(model_output_ids, skip_special_tokens=True)[0]
            answers.append(model_output)
        return answers


class Pegasus(Model):
    def __init__(self, model_name="google/pegasus-cnn_dailymail", max_input=None):
        super().__init__(model_name, max_input)
        self.model = PegasusForConditionalGeneration.from_pretrained(self.model_name).to(self.device)

    def summarize(self, input_text, max_length):
        tokenizer = AutoTokenizer.from_pretrained(self.model_name, padding=True)
        max_batch_size = 5  # lower this if you run out of memory
        batched_input_text = []
        # split input into batches
        for i in range(0, len(input_text), max_batch_size):
            batched_input_text.append(input_text[i:i + max_batch_size])

        summaries = []
        for batch in batched_input_text:
            # tokenize
            inputs = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=512).to(
                self.device)
            # summarize
            with torch.no_grad():
                summary_ids = self.model.generate(
                    inputs["input_ids"],
                    attention_mask=inputs["attention_mask"],
                    num_beams=5,
                    max_length=max_length,
                    length_penalty=1.0,
                    early_stopping=True,
                    temperature=0.6,
                    do_sample=True
                )
            # truncate if necessary
            if max_length:
                summary_ids = summary_ids[:max_length]
            # untokenize
            summary_batch = tokenizer.batch_decode(summary_ids, skip_special_tokens=True,
                                                   clean_up_tokenization_spaces=False)
            for i, s in enumerate(summary_batch):
                summaries.append(s)
        return summaries


class T5(Model):
    def __init__(self, model_name="google/long-t5-tglobal-base", max_input=None):
        super().__init__(model_name, max_input)
        self.pipeline = pipeline("summarization", model_name, device=self.device)

    def summarize(self, input_text, max_length):
        with torch.no_grad():
            summaries = self.pipeline(input_text, max_length=max_length)
        summaries = [s["summary_text"] for s in summaries]
        return summaries


class RemoteModel(LLM):
    def __init__(self, model_name, max_input=None):
        if model_name == "mistralai/Mistral-7B-Instruct-v0.3-u":
            real_model_name = "mistralai/Mistral-7B-Instruct-v0.3"
        else:
            real_model_name = model_name
        super().__init__(real_model_name, max_input)
        if model_name == "mistralai/Mistral-7B-Instruct-v0.3-u":
            self.model_name = "mistralai/Mistral-7B-Instruct-v0.3"
            self.structured = False
        model_name_lookup = {
            "mistralai/Mixtral-8x7B-Instruct-v0.1": "mistralai/mixtral-8x7b-instruct",
            "mistralai/Mistral-7B-Instruct-v0.3": "mistralai/mistral-7b-instruct-v0.3",
            "microsoft/phi-4": "microsoft/phi-4",
            "teknium/OpenHermes-2.5-Mistral-7B": "openhermes:v2.5",
            "google/gemma-3-4b-it": "google/gemma-3-4b-it",
            "openai/gpt-4o-mini": "openai/gpt-4o-mini"
        }
        self.remote_name = model_name_lookup[self.model_name]
        self.remote_call = self.openrouter_post
        if model_name == "teknium/OpenHermes-2.5-Mistral-7B":
            self.remote_call = self.ollama_post

    def openrouter_post(self, prompt, options):
        max_tokens = -1
        if "num_predict" in options.keys():
            max_tokens = options["num_predict"]
        client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=OPENROUTER_KEY
        )

        if self.structured:
            messages = [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": self.template},
                {"role": "user", "content": prompt}
            ]
        else:
            messages = [{"role": "user", "content": prompt + self.template}]

        response = client.chat.completions.create(
            model=self.remote_name,
            messages=messages,
            max_tokens=max_tokens
        )
        # Check if there are choices and extract content
        if response.choices and response.choices[0].message:
            reply = response.choices[0].message.content
            #print("Reply\n", reply, "\nEnd reply")
            return reply
        else:
            print("error")
            return "error"

    def ollama_post(self, prompt, options):
        ollama_url = OLLAMA_SERVER

        headers = {
            'Authorization': OLLAMA_AUTHORIZATION,
            'Content-Type': 'application/x-www-form-urlencoded'
        }

        if self.structured:
            full_prompt = (
                "<|system|>\n"
                f"{self.system_prompt}\n"
                "<|user|>\n"
                f"{self.template}\n"
                "<|user|>\n"
                f"{prompt}\n"
                "<|assistant|>\n"
            )
        else:
            full_prompt = prompt + "\n" + self.template

        payload = {
            "model": self.remote_name,
            "prompt": full_prompt,
            "stream": False,
            "options": options,
            "stop": ["</s>", "###"]
        }

        # print(f"Asking Ollama...")
        response = requests.post(ollama_url, json=payload, headers=headers, stream=False, timeout=6000)

        if not response.ok:
            print("Error:", response.status_code, response.text)
            return "error"
        else:
            text_response = response.json()["response"]

        # print(f"Ollama answered with {len(text_response)} characters")
        # time.sleep(60)
        return text_response

    def summarize(self, input_text, max_length):
        options = {"num_predict": max_length}
        summaries = []
        for prompt in input_text:
            response = self.remote_call(prompt, options)
            summaries.append(response)
            if response == "error":
                break
        if "error" in summaries:
            return [""]
        return summaries

    def query(self, inputs, maximal_output_length=100):
        answers = []
        options = {"num_predict": maximal_output_length}
        for prompt in inputs:
            response = self.remote_call(prompt, options)
            answers.append(response)
        return answers


class GPTModel(RemoteModel):
    def __init__(self, model_name, max_input=None):
        super().__init__(model_name, max_input)
        self.tokenizer = tiktoken.get_encoding("cl100k_base")

    def count_tokens(self, text):
        enc = tiktoken.get_encoding("cl100k_base")
        prompt_tokens = enc.encode(text)
        return len(prompt_tokens)

    def tokenize(self, text):
        tokens = self.tokenizer.encode(text)
        return tokens

    def untokenize(self, ids):
        text = self.tokenizer.decode(ids)
        return text
