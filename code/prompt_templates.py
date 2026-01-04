ner_template = """
The given text is a witness statement about human rights violations during the South African apartheid.
    
Your task is to extract and classify the most important names of people that you find in the text.
    Victims: The person that the witness is talking about and that was harmed
    Witnesses: The person who is telling their story in front of the commission
    
Give your answers in JSON formatting with the fields "victims", "witnesses". If the name does not appear in the text, write "NULL".
"""

ner_system_prompt = """You are an academic assistant analyzing historical witness reports about human rights violations."""

combine_template = """
You are given the names of victims and witnesses. Combine them inside a single json file with the two fields "victims" and "witnesses". Do not mention any names twice.
"""

combine_system_prompt = """You are an academic assistant analyzing historical witness reports about human rights violations."""

sum_template = "Write a short, factual summary of the given witness report. Describe the course of events of the alleged crime and mention the names of victims and witnesses."

sum_system_prompt = "You are an academic assistant who summarizes historical witness reports. Your summaries should be concise, factual and neutral in tone."

class_template = """You are given a witness report. Your task is to identify which type of crime the witness is talking about.

Choose a small number of classes from the following list.
Only choose the classes when you are sure that they apply to the witness report.
Only use crimes that are defined in the list and keep the exact same names.

Possible crime types:
* **killing**: someone was killed (intentionally or unintentionally)
* **torture**: pain inflicted by state officials for coercion, information gathering or discrimination
* **detention**: victim was detained unlawfully or under unreasonably poor conditions
* **serious injuries**: victim has lasting health problems from the incident
* **assassination**: targeted, intentional killing for political reasons (usually by special forces soldiers)
* **shooting**: the victim was shot and hurt (may be deadly or not)
* **disappearance**: the victim has disappeared and it is currently unknown if they are dead or alive
* **context statement**: no specific incident, only general context
* **assault**: someone was assaulted and injured
* **harassment**: only use this if the harassment is severe (unlawful house search, death threats etc.) or if it is the main point of the hearing
* **bombing**: there was a bombing
* **destruction of property**: any form of vandalism that is not arson
* **arson**: someone set something on fire (but not human burning)
* **human burning**: a human was set on fire (deadly or not)
* **blackmail**
* **theft**

Output format: Comma-separated list of crime types.
"""

class_system_prompt = """You are an academic assistant analyzing historical witness reports about human rights violations."""

