import json
import re
import pandas as pd
from tqdm import tqdm

import pyarrow as pa
import pyarrow.ipc as ipc
from datasets import Dataset

from transformers import AutoTokenizer, AutoModelForCausalLM
import torch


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
# 2. Safe JSON Parser (adapted from pv_utils)
############################################

def safe_json_loads(input_str):

    if isinstance(input_str, dict):
        return input_str

    try:
        return json.loads(input_str)
    except:
        pass

    input_str = input_str.replace("'", '"')

    pattern = re.compile(
        r'\{\s*"[^"]+"\s*:\s*("[^"]+"|\[[^\]]+\])\s*(,\s*"[^"]+"\s*:\s*("[^"]+"|\[[^\]]+\]))*\s*\}'
    )

    matches = pattern.findall(input_str)

    try:
        return json.loads(matches[0])
    except:
        return {}


############################################
# 3. Load LLM
############################################

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float16,
    device_map="auto"
)


############################################
# 4. Run LLM
############################################

def run_llm(prompt, max_new_tokens=512):

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        temperature=0.0
    )

    text = tokenizer.decode(outputs[0], skip_special_tokens=True)

    # remove prompt
    text = text[len(prompt):]

    return text.strip()


############################################
# 5. Main Inference Loop
############################################

def evaluate_dataset(arrow_file, output_csv):

    dataset = load_arrow_dataset(arrow_file)

    rows = []

    for item in tqdm(dataset):

        query = item["query"]
        context = item["context"]
        ground_truth = item["answer"]

        # run model
        output = run_llm(query)

        # parse json
        pred_json = safe_json_loads(output)

        rows.append({
            "context": context,
            "predicted": json.dumps(pred_json, ensure_ascii=False),
            "ground_truth": ground_truth
        })

    df = pd.DataFrame(rows)

    df.to_csv(output_csv, index=False)

    print("Saved results to", output_csv)


############################################
# 6. Run
############################################

if __name__ == "__main__":

    evaluate_dataset(
        arrow_file="data/first20_dataset.arrow",
        output_csv="first20_predictions.csv"
    )