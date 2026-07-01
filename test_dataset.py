from utils.dataset import CloudDataset

dataset = CloudDataset(
    "data/cloudy",
    "data/clean"
)

print("Total Images:", len(dataset))

cloudy, clean = dataset[0]

print("Cloudy Shape:", cloudy.shape)
print("Clean Shape:", clean.shape)