import json
import re
import pandas as pd
from tqdm import tqdm

import pyarrow as pa
import pyarrow.ipc as ipc
from datasets import Dataset

from vllm import LLM, SamplingParams


############################################
# 1. Load Arrow Dataset
############################################

def load_arrow_dataset(path):

    with pa.memory_map(path, "r") as source:
        reader = ipc.open_file(source)
        table = reader.read_all()

    dataset = Dataset(table)

    return dataset


############################################
# 2. Safe JSON Parser
############################################

# def safe_json_loads(input_str):

#     if isinstance(input_str, dict):
#         return input_str

#     try:
#         return json.loads(input_str)
#     except:
#         pass

#     if not isinstance(input_str, str):
#         return {}

#     input_str = input_str.replace("'", '"')

#     pattern = re.compile(r'\{.*?\}', re.DOTALL)

#     matches = pattern.findall(input_str)

#     for m in matches:
#         try:
#             return json.loads(m)
#         except:
#             continue

#     return {}

def safe_json_loads(input_str):

    import html

    LABELS = [
        "Diameter",
        "Morphology",
        "Location",
        "Distance from lowest renal artery",
        "Rupture or blood extravasation",
        "Involvement of iliac arteries"
    ]

    if isinstance(input_str, dict):
        result = input_str
    else:

        try:
            result = json.loads(input_str)
        except:
            input_str = html.unescape(str(input_str))
            input_str = input_str.replace("'", '"')

            result = {}

            for label in LABELS:

                # match list value
                list_pattern = re.compile(
                    rf'"{re.escape(label)}"\s*:\s*\[(.*?)\]',
                    re.DOTALL
                )

                list_match = list_pattern.search(input_str)

                if list_match:

                    items = re.findall(r'"(.*?)"', list_match.group(1))
                    result[label] = items
                    continue

                # match string value
                str_pattern = re.compile(
                    rf'"{re.escape(label)}"\s*:\s*"(.*?)"'
                )

                str_match = str_pattern.search(input_str)

                if str_match:
                    result[label] = str_match.group(1)

    # keep only valid labels
    cleaned = {}

    for k in result:
        if k in LABELS:
            cleaned[k] = result[k]

    # enforce rupture rule
    if "Rupture or blood extravasation" not in cleaned:
        cleaned["Rupture or blood extravasation"] = "absent"

    return cleaned


############################################
# 3. Load vLLM model
############################################

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
# MODEL_NAME = "meta-llama/Llama-3.1-8B-Instruct"

print("Loading vLLM model...")

llm = LLM(
    model=MODEL_NAME,
    tensor_parallel_size=1,
    max_model_len=8192,
    gpu_memory_utilization=0.9
)

sampling_params = SamplingParams(
    temperature=0,
    top_p=1,
    max_tokens=1024
)


############################################
# 4. Main Inference Loop
############################################

def evaluate_dataset(arrow_file, output_csv):

    dataset = load_arrow_dataset(arrow_file)

    queries = [item["query"] for item in dataset]
    contexts = [item["context"] for item in dataset]
    answers = [item["answer"] for item in dataset]

    print("Running vLLM inference...")

    outputs = llm.generate(queries, sampling_params)

    rows = []

    for i, out in enumerate(tqdm(outputs)):

        text = out.outputs[0].text.strip()

        pred_json = safe_json_loads(text)

        rows.append({
            "context": contexts[i],
            "raw_output": text,
            "predicted": json.dumps(pred_json, ensure_ascii=False),
            "ground_truth": answers[i]
        })

    df = pd.DataFrame(rows)

    df.to_csv(output_csv, index=False)

    print("Saved results to", output_csv)


############################################
# 5. Run
############################################

if __name__ == "__main__":

    evaluate_dataset(
        arrow_file="data/first20_dataset.arrow",
        output_csv="first20_predictions_70b.csv"
    )