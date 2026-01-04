---

# **Annotation Guideline**

**Dataset:**
[https://www.justice.gov.za/trc/hrvtrans/index.htm](https://www.justice.gov.za/trc/hrvtrans/index.htm)

**Annotations:**
This repository, file: `dataset/victim_metadata3.csv`

---

## **Fields in `victim_metadata3.csv`**

| Field             | Description                                                                      |
| ----------------- | -------------------------------------------------------------------------------- |
| **link**          | Link to the file on the TRC webpage                                              |
| **victim**        | Victim names                                                                     |
| **case number**   | Case number assigned by the TRC (if any)                                         |
| **violation**     | List of types of crime                                                           |
| **witness names** | Names of witnesses                                                               |
| **witness roles** | The witness’s role in relation to the victim                                     |
| **location**      | Location of the hearing                                                          |
| **start date**    | Start date of the hearing                                                        |
| **end date**      | End date of the hearing                                                          |
| **confirmed**     | Quality of labeling: **1 = manual**, **2 = automated**, **3 = problematic case** |
| **summary**       | Summary of the case                                                              |

---

# **Annotation Instructions**

## **1. Open the file using the link**

---

## **2. Identify victim and witness names**

### **Definitions**

* **Victims:**
  All named people harmed physically or mentally in the incident.
* **Witnesses:**
  Everyone who speaks in front of the commission.

### **Name formatting rules**

* Use names as completely as possible.
  If full names are not given, **partial names** (first or last) or **initials** are acceptable.
* **Remove titles** such as “Mrs”, “Mr”, “Dr”.
* If **no victims** exist → write `"NA"`.
* If a victim exists but the **name is not mentioned** → write `"NA"` for that victim.
* Names are separated as follows:

  ```
  <last name>, <first names>; <last name>, <first name>; ...
  ```

---

## **3. Write a summary**

The summary should:

* Mention the **full names of victims** and witnesses.
* Focus on the **course of events of the crime**, not the hearing procedure.
* Clarify:

  * Who was the **perpetrator**?
  * **Political affiliation** of victims and/or perpetrators (see `dataset/glossar.txt` for some abbreviations).
  * **Long-lasting effects of the crime**, including mental or physical health problems and ability to work.
* Place names can, but do not have to be mentioned.
* You don't have to mention what the witness wants the commission to do
* The witness's account is assumed to be correct. **Perpetrators** can be named in the summary if they are mentioned.
* Summary length should be between 30 and 300 words. The current summaries are on average 118 words long.

---

## **4. Fill out the "violation" field**

### **Violation classes**

* **killing**: someone was killed (intentionally or unintentionally)
* **torture**: pain inflicted by state officials for coercion, information gathering or discrimination (UN-definition)
* **detention**: victim was detained unlawfully or under unreasonably poor conditions
* **serious injuries**: victim has lasting health problems from the incident
* **assassination**: targeted, intentional killing for political reasons (usually by special forces soldiers)
* **shooting**: the victim was shot and hurt (may be deadly or not)
* **disappearance**: the victim has disappeared and it is currently unknown if they are dead or alive
* **context statement**: no specific incident, only general context
* **beating** or **assault**: someone was assaulted and injured (use any label, they are redundant)
* **harassment**: only use this if the harassment is severe (unlawful house search, death threats etc.) or if it is the main point of the hearing
* **bombing**: there was a bombing (counts even if the victim is only an eyewitness)
* **destruction of property**: any form of vandalism that is not arson
* **arson**: someone set something on fire (but not human burning)
* **human burning**: a human was set on fire (deadly or not)
* **blackmail**
* **theft**
* **You may add new classes if needed**

### **Formatting rules**

* Classes are **separated by semicolons**.
* Classes are **not mutually exclusive** — choose all that apply.

---
## **5. (Optional) Determine witness roles**

### Possible classes:
  * Family roles: **father, mother, sister, brother, son, daughter, husband, wife, uncle, aunt, sister-in-law, brother-in-law, ...**
  * **eyewitness**: witness unrelated to the victim who is questioned because they saw the incident
  * If the gender is not immediately clear, use neutral terms (**parent, sibling, child, spouse, relative**)
  * If the family situation is not clear, use **relative**

### Formatting rules
* Role descriptors are always the role of the witnesses in relation to the victim.
* For each separate incident, there are `#victims * #witnesses` roles
* Roles are named in the same order as the victim and witness names
* Multiple roles for a single person are separated with **commas**.
* The roles for different witnesses are separated with **semicolons**.
* Different, unrelated cases are separated with **brackets**.
* Example:
  * Father talks about Mother + Son: `husband, father`
  * Father + Mother talk about Son: `father; mother`
  * Father + Daughter talk about Mother + son: `husband, father; daughter, sister`
  * Mother1 talks about her daughter and Mother2 talks about her 2 sons: `(mother); (mother, mother)`
---

## **6. Set the `confirmed` field**

* Set **confirmed = 1** for newly manually annotated entries.
* If anything is written in **witness roles**, verify it or delete it.

### **Set `confirmed = 3` if:**

* The file contains **more than 3 distinct cases**.
* The transcript is in a **non-English language**.
* The file is **corrupted**.
* The content contains **only procedural matters** with no substantive case details.
* Any other issue makes annotation unreliable.

---

