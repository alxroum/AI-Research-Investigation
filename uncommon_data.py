import ast

from datasets import load_dataset

# WHOOPS!: 500 weird images with human captions. Test set only (see terms at
# https://huggingface.co/datasets/nlphuji/whoops). If asked to log in: huggingface-cli login


def to_caption_format(example):
    # same layout as Flickr8k: image, caption_0 ... caption_4
    crowd = example["crowd_captions"]
    if isinstance(crowd, str):  # stored as text in the CSV
        crowd = ast.literal_eval(crowd)
    captions = [example["selected_caption"]] + list(crowd)
    row = {"image": example["image"]}
    for i in range(5):
        row[f"caption_{i}"] = captions[i] if i < len(captions) else None
    return row


def load_whoops():
    data = load_dataset("nlphuji/whoops")
    data = data[list(data.keys())[0]]  # it only has one split (test)
    return data.map(to_caption_format, remove_columns=data.column_names)
