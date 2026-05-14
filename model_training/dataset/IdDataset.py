from torch.utils.data import Dataset


class IdsDataset(Dataset):
    def __init__(self, dataset, id_list, transform=None):
        super().__init__()
        self.transform = transform
        self.id_list = id_list
        self.dataset = dataset
        self.labels = dataset.label_list

    def __len__(self):
        return len(self.id_list)

    # def get_coord(self, index):
    #     return self.dataset.id_list[self.id_list[index]]

    def __getitem__(self, index):
        assert index < len(self.id_list), f"{index} >= {len(self.id_list)}"

        img, label = self.dataset[self.id_list[index]]
        if self.transform is not None:
            img = self.transform(img)
        return img, label
