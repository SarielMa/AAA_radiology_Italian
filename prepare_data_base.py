import json
import argparse
from pathlib import Path

import pyarrow as pa
import pyarrow.ipc as ipc
from datasets import Dataset


BASE_INSTRUCTION_AAA = """
## Instruction
You are a medical text annotation assistant tasked with extracting structured clinical information about 
abdominal aortic aneurysms (AAA) from radiology reports.

Your goal is to identify spans in the input text corresponding to predefined labels and return the extracted
information in a structured JSON dictionary.

You must strictly follow the output format and annotation rules.

Do NOT add explanations. Do NOT output anything other than the JSON object.

--------------------------------------------------

## Step-by-Step Annotation Procedure

1. Carefully read the entire radiology report.
2. Identify phrases that correspond to the predefined labels.
3. Extract the exact span of text that supports each label.
4. Copy the text exactly as it appears in the report.
5. Assign the extracted span to the corresponding label.

Important:
- A label may have multiple spans.
- If multiple spans exist, return them as a list.
- If a label is not mentioned, omit it from the output except for rupture status.

--------------------------------------------------

## Labels and Definitions

### Diameter
Maximum transverse diameter of the aneurysm.

Usually reported in millimeters (mm) and sometimes in multiple axes.

Examples:
- "maximum caliber of 52 x 57 x 40 mm"
- "maximum diameter 55 mm"

Extract the complete phrase describing the aneurysm diameter.

--------------------------------------------------

### Morphology
Shape classification of the aneurysm.

Possible forms:
- Saccular
- Fusiform

Examples:
- "Saccular eccentric"
- "fusiform aneurysm"

Extract the phrase describing morphology.

--------------------------------------------------

### Location
Location of the aneurysm relative to the renal arteries.

Possible categories:
- Suprarenal
- Juxtarenal
- Infrarenal

Examples:
- "aneurysmal dilatation of the infrarenal aorta"
- "juxtarenal aneurysm"

Extract the phrase describing the aneurysm location.

--------------------------------------------------

### Distance from lowest renal artery
Distance from the lowest renal artery to the beginning of the aneurysm 
(also called the aneurysm neck).

Usually reported in mm or cm.

Examples:
- "55 mm downstream from the origin of the left renal artery"
- "neck length approximately 20 mm from the renal artery"

Extract the full phrase describing this distance.

--------------------------------------------------

### Rupture or blood extravasation
Evidence of aneurysm rupture or blood leakage.

Examples:
- "ruptured aneurysm"
- "active extravasation"
- "retroperitoneal hemorrhage"

Important rule:
If the report contains NO reference to rupture or blood extravasation,
interpret this as absence.

Return:
"Rupture or blood extravasation": "absent"

--------------------------------------------------

### Involvement of iliac arteries
Information describing whether the aneurysm involves or extends toward the iliac arteries.

Relevant arteries:
- common iliac artery
- internal iliac artery
- external iliac artery

Examples:
- "caudal end approximately 8 cm from the hypogastric arteries"
- "extension into the common iliac artery"
- "iliac arteries are within normal limits"

Extract the phrase describing this involvement or relationship.

--------------------------------------------------

## Annotation Rules

1. Extract exact spans from the input text.
2. Do NOT paraphrase or rewrite the text.
3. If multiple spans exist for a label, return them as a list.
4. If a label is not mentioned, do not include it in the output except rupture status.
5. Always include rupture status. If no rupture is mentioned, return "absent".

--------------------------------------------------

## Output Format

Return only a JSON dictionary.

Example:

context: Saccular eccentric aneurysmal dilatation of the infrarenal aorta with a maximum caliber of 52 x 57 x 40 mm; the aneurysm has its cranial end approximately 55 mm downstream from the origin of the left renal artery and its caudal end approximately 8 cm from the hypogastric arteries. The origin of the celiac tripod, superior mesenteric artery, inferior mesenteric artery, and renal arteries are patent and of normal caliber. The caliber of the bilateral common iliac and femoral arteries is within normal limits.

Output:
{
    "Diameter": "maximum caliber of 52 x 57 x 40 mm",
    "Morphology": "Saccular eccentric",
    "Location": "aneurysmal dilatation of the infrarenal aorta",
    "Distance from lowest renal artery": "55 mm downstream from the origin of the left renal artery",
    "Involvement of iliac arteries": [
        "caudal end approximately 8 cm from the hypogastric arteries",
        "caliber of the bilateral common iliac and femoral arteries is within normal limits"
    ],
    "Rupture or blood extravasation": "absent"
}

--------------------------------------------------

"""


def load_labelstudio_export(json_path: str):
    with open(json_path, "r", encoding="utf-8") as f:
        obj = json.load(f)

    if isinstance(obj, list):
        return obj
    if isinstance(obj, dict):
        if "tasks" in obj and isinstance(obj["tasks"], list):
            return obj["tasks"]
        return [obj]

    raise ValueError("Unsupported JSON structure. Expected a list of tasks or a single task dict.")


def choose_annotation(task: dict):
    annotations = task.get("annotations", [])
    if not annotations:
        return None

    for ann in annotations:
        if ann.get("was_cancelled", False):
            continue
        return ann

    return None


def annotation_to_ground_truth(task: dict):
    ann = choose_annotation(task)
    label_dict = {}

    if ann is not None:
        for item in ann.get("result", []):
            if item.get("type") != "labels":
                continue

            value = item.get("value", {})
            labels = value.get("labels", [])
            text = value.get("text", "")

            if not labels or text == "":
                continue

            label = labels[0]

            if label not in label_dict:
                label_dict[label] = text
            else:
                if isinstance(label_dict[label], list):
                    if text not in label_dict[label]:
                        label_dict[label].append(text)
                else:
                    if text != label_dict[label]:
                        label_dict[label] = [label_dict[label], text]

    if "Rupture or blood extravasation" not in label_dict:
        label_dict["Rupture or blood extravasation"] = "absent"

    return label_dict


def build_query(context: str):
    return BASE_INSTRUCTION_AAA.strip() + "\n\nContext: " + context


def build_hf_dataset(tasks):
    rows = {
        "query": [],
        "answer": [],
        "context": [],
    }

    for task in tasks:
        context = task.get("data", {}).get("text", "")
        if not isinstance(context, str) or context.strip() == "":
            continue

        gt = annotation_to_ground_truth(task)
        answer = json.dumps(gt, ensure_ascii=False)

        rows["query"].append(build_query(context))
        rows["answer"].append(answer)
        rows["context"].append(context)

    return Dataset.from_dict(rows)


def save_as_arrow(dataset: Dataset, output_arrow_path: str):
    table = dataset.data.table
    output_arrow_path = str(output_arrow_path)
    Path(output_arrow_path).parent.mkdir(parents=True, exist_ok=True)

    with pa.OSFile(output_arrow_path, "wb") as sink:
        with ipc.new_file(sink, table.schema) as writer:
            writer.write_table(table)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_json", type=str, required=True, help="Label Studio export JSON")
    parser.add_argument("--output_arrow", type=str, required=True, help="Output .arrow file path")
    args = parser.parse_args()

    tasks = load_labelstudio_export(args.input_json)
    dataset = build_hf_dataset(tasks)

    print(dataset)
    save_as_arrow(dataset, args.output_arrow)
    print(f"Saved Arrow file to: {args.output_arrow}")


if __name__ == "__main__":
    main()