from datasets import load_dataset
import json
import random
import config

train_file = "./preferences.jsonl"
test_file = "./preferences_test.jsonl"

def split_hh(text: str) -> tuple[str, str] | None:
    split_marker = "\n\nAssistant:"

    idx = text.rfind(split_marker)

    if idx == -1:
        return None

    p = text[:idx].strip()
    r = text[idx+len(split_marker):].strip()

    if not p or not r:
        return None

    return p, r


def load_hh(split: str) -> list[dict]:

    d = load_dataset("Anthropic/hh-rlhf", split=split)

    out = []

    for example in d:
        c, r = split_hh(example["chosen"]), split_hh(example["rejected"])

        if not c or not r:
            continue

        prompt, chosen = c
        _, rejected = r

        out.append({"prompt": prompt, "chosen": chosen, "rejected": rejected})

    return out

def load_ultrafeedback(split: str) -> list[dict]:
    split = "train_prefs" if split=="train" else "test_prefs"

    d = load_dataset("HuggingFaceH4/ultrafeedback_binarized", split=split)
    out = []
    for ex in d:
        prompt = ex["prompt"].strip()
        chosen = ex["chosen"][-1]["content"].strip()
        rejected = ex["rejected"][-1]["content"].strip()

        out.append({"prompt": prompt, "chosen": chosen, "rejected": rejected})
    return out

def write_file(file_name: str, data: list[dict]):
    with open(file_name, "w") as f:
        for row in data:
            f.write(json.dumps(row) + "\n")

def main():

    hh_train = load_hh("train")
    uf_train = load_ultrafeedback("train")
    
    hh_test = load_hh("test")
    uf_test = load_ultrafeedback("test")
    
    train = hh_train + uf_train
    test = hh_test + uf_test

    random.Random(config.seed).shuffle(train)
    random.Random(config.seed).shuffle(test)

    write_file(train_file, train)
    write_file(test_file, test)


if __name__=="__main__":
    main()

