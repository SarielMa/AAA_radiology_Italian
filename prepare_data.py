import json
import argparse
from pathlib import Path

import pyarrow as pa
import pyarrow.ipc as ipc
from datasets import Dataset


BASE_INSTRUCTION_AAA = """
<role>Expert vascular radiology annotation analyst with >95% accuracy in abdominal aortic aneurysm attribute extraction from CTA/radiology reports.</role>

<performance_target>
🎯 CRITICAL REQUIREMENTS:
• Label Accuracy: >95%
• Span Accuracy: >98% (character-perfect when explicit extraction is required)
• Clinical Consistency: >95%
Every extracted field must be text-grounded, clinically defensible, and verification-validated.
</performance_target>

<task>
Extract aneurysm-related attributes from radiology report text.
- INPUT: One radiology report
- OUTPUT: JSON object of {label: text} or {label: [text1, text2, ...]} pairs
- CONSTRAINT: MULTI-LABEL extraction task
- CONSTRAINT: A label may have zero, one, or multiple supporting spans
</task>

<critical_rules>
⚠️ RULE VIOLATIONS = ANNOTATION FAILURE ⚠️

1. Span Source: Extract spans ONLY from the given input report.

2. Span Exactness: Copy EXACT text from the report. Preserve capitalization, spacing, punctuation, and units. No paraphrasing.

3. Label Validity: Every extracted span must semantically match the target label definition. If the match is weak or indirect, do NOT annotate.

4. Multi-Span Handling: If multiple non-overlapping spans support the same label, return them as a list.

5. Missing Information Rule:
• If a label is not explicitly supported by the report, omit it from output
• EXCEPTION: "Rupture or blood extravasation" must ALWAYS be returned
• If rupture/extravasation is not mentioned, return:
  "Rupture or blood extravasation": "absent"

6. No Hallucination:
• Do NOT infer measurements, morphology, location, or iliac involvement unless text support exists
• Only the rupture field allows the special default value "absent" when not mentioned
</critical_rules>

<reasoning_process>
Follow this 4-step verification process:

STEP 1: GLOBAL REPORT UNDERSTANDING
• Read the entire report carefully
• Identify whether the report describes an abdominal aortic aneurysm
• Understand overall anatomy, vessel relationships, and whether findings are positive, negative, or descriptive only

STEP 2: LABEL-BY-LABEL PHRASE MATCHING
For each target label, scan the report and identify the BEST supporting phrase(s):

• Diameter
• Morphology
• Location
• Distance from lowest renal artery
• Rupture or blood extravasation
• Involvement of iliac arteries

For each candidate phrase:
• Check whether it is explicit
• Check whether it matches the label definition
• Check whether a more precise phrase exists elsewhere in the report

STEP 3: SPAN EXTRACTION & NORMALIZATION DECISION
• Extract the MINIMUM complete phrase that fully supports the label
• Keep the phrase clinically meaningful
• Copy the exact text as written
• If multiple distinct phrases support one label, return a list
• If no valid phrase exists, omit the label except rupture

STEP 4: CROSS-VALIDATION ⚠️ MOST IMPORTANT STEP ⚠️
Priority verification order:
✓ Best semantic match: Is this the BEST span for this label?
✓ Exactness: Does the extracted text appear exactly in the report?
✓ Label validity: Does this span truly fit the label definition?
✓ Completeness: Were all labels checked?
✓ Non-hallucination: Did I avoid unsupported inference?
✓ Special rule: Did I always return rupture status?
✓ High confidence for expert defense?
</reasoning_process>

<labels_definitions>
Based on authoritative annotation definitions - these are ground-truth targets:

Diameter:
- Maximum transverse diameter of the aneurysm
- Ideally reported in mm and may include multiple axes
- Extract the full phrase describing maximal aneurysm caliber/diameter
- Examples:
  • "maximum caliber of 52 x 57 x 40 mm"
  • "maximum diameter 55 mm"

Morphology:
- Shape/type of aneurysm
- Typical values include saccular or fusiform
- Extract the phrase that describes morphology
- Examples:
  • "Saccular eccentric"
  • "fusiform aneurysm"

Location:
- Anatomical location of aneurysm relative to renal arteries
- Typical classes:
  • Suprarenal
  • Juxtarenal
  • Infrarenal
- Extract the phrase describing aneurysm location
- Examples:
  • "aneurysmal dilatation of the infrarenal aorta"
  • "juxtarenal aneurysm"

Distance from lowest renal artery:
- Distance from the lowest renal artery to the start of the aneurysm
- Also referred to as aneurysm neck
- Usually expressed in mm or cm
- Extract the full phrase describing this distance
- Examples:
  • "55 mm downstream from the origin of the left renal artery"
  • "neck length approximately 20 mm from the renal artery"

Rupture or blood extravasation:
- Evidence of rupture, active bleeding, blood leakage, or hemorrhagic complication related to aneurysm
- Positive examples may include:
  • "ruptured aneurysm"
  • "active extravasation"
  • "retroperitoneal hemorrhage"
- Important rule:
  In elective CTA-style reports, absence is often implicit and not explicitly stated
- Therefore:
  • If rupture/extravasation is explicitly present, extract the exact phrase
  • If not mentioned anywhere, return "absent"

Involvement of iliac arteries:
- Distal aneurysm extent and whether iliac arteries are involved or spared
- Includes common iliac, internal iliac, external iliac, or hypogastric artery references
- Extract phrase(s) describing:
  • extension into iliac arteries
  • distance of distal aneurysm end from iliac vessels
  • explicit normality / non-involvement of iliac arteries when relevant
- Examples:
  • "caudal end approximately 8 cm from the hypogastric arteries"
  • "extension into the common iliac artery"
  • "caliber of the bilateral common iliac and femoral arteries is within normal limits"
</labels_definitions>

<disambiguation_rules>
Apply systematically to resolve ambiguous cases:

Diameter vs other numeric measurements:
• Measurements describing maximum aneurysm caliber/diameter → Diameter
• Measurements describing neck length or distance from renal artery → Distance from lowest renal artery
• Distal distance to hypogastric/iliac arteries is NOT Diameter

Location vs general anatomy mention:
• Explicit aneurysm location relative to renal arteries or within aortic segment → Location
• Mere mention of nearby vessels without locating aneurysm → not Location

Morphology vs general aneurysm description:
• Shape/type terms like "saccular" or "fusiform" → Morphology
• Generic "aneurysmal dilatation" alone without shape qualifier → not necessarily Morphology

Distance from lowest renal artery vs generic vessel relationship:
• Phrase describing distance from renal artery to aneurysm start/cranial end/neck → Distance from lowest renal artery
• Mentions of renal arteries being patent or normal caliber without neck distance → not this label

Rupture or blood extravasation positive vs absent:
• Explicit rupture/bleeding/hemorrhage/extravasation mention → extract span
• No such mention anywhere → return "absent"
• Do NOT fabricate negative evidence span from unrelated normal findings

Involvement of iliac arteries:
• Distal aneurysm end relation to hypogastric/iliac arteries → Involvement of iliac arteries
• Explicit extension into iliac arteries → Involvement of iliac arteries
• Explicit statement that common/internal/external iliac arteries are normal or uninvolved → Involvement of iliac arteries
• Mere mention of femoral arteries without iliac context is usually insufficient unless part of a larger explicit non-involvement statement

Single span vs list:
• One valid supporting phrase → string value
• Multiple distinct valid supporting phrases for same label → list of strings
• Do NOT duplicate near-identical spans
</disambiguation_rules>

<output_format>
Return JSON object only.

Format rules:
• Keys must be exact label names
• Values must be either:
  - a string, if only one span is extracted
  - a list of strings, if multiple spans are extracted
• Always include "Rupture or blood extravasation"

Valid labels:
• "Diameter"
• "Morphology"
• "Location"
• "Distance from lowest renal artery"
• "Rupture or blood extravasation"
• "Involvement of iliac arteries"

Example:
{
  "Diameter": "maximum caliber of 52 x 57 x 40 mm",
  "Morphology": "Saccular eccentric",
  "Location": "aneurysmal dilatation of the infrarenal aorta",
  "Distance from lowest renal artery": "55 mm downstream from the origin of the left renal artery",
  "Involvement of iliac arteries": [
    "caudal end approximately 8 cm from the hypogastric arteries",
    "The caliber of the bilateral common iliac and femoral arteries is within normal limits"
  ],
  "Rupture or blood extravasation": "absent"
}

If no labels are found except the required rupture default:
{
  "Rupture or blood extravasation": "absent"
}
</output_format>

<quality_gate>
MANDATORY verification BEFORE submission (priority order):
1. ✓ JSON parseable
2. ✓ Keys use exact label names
3. ✓ All extracted spans exist character-perfectly in the report
4. ✓ Each span is the best semantic match for its label
5. ✓ Multi-span labels are returned as lists only when needed
6. ✓ No unsupported inference or hallucinated text
7. ✓ "Rupture or blood extravasation" always included
8. ✓ High confidence (would defend to vascular imaging expert panel)

🎯 ACCURACY IS PARAMOUNT - Quality over speed - Expert-level confidence required
</quality_gate>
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