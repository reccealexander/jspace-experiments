import datasets
d = datasets.load_dataset("cais/mmlu", "all")
print(d)
print(d["test"][0])
