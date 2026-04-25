from datasets import load_dataset

dataset = load_dataset("nickpai/coco2017-colorization", split="train", streaming=True)
sample = next(iter(dataset))
print(f"Columns: {sample.keys()}")
