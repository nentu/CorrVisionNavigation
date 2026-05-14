from matplotlib import pyplot as plt
from tqdm.notebook import tqdm
import numpy as np
from test_utils.embeddings import EmbeddingReader


class TestVisual:
    def __init__(
        self,
        tensor_to_img,
        label_to_coord,
        er: EmbeddingReader,
        dataset_dict,
        best_ids,
        query_key,
    ):
        self.tensor_to_img = tensor_to_img
        self.label_to_coord = label_to_coord
        self.er = er
        self.dataset_dict = dataset_dict
        self.best_ids = best_ids
        self.query_key = query_key

    def draw_random(self, w, h):
        _, axis = plt.subplots(h, w, figsize=(w * 7, h * 8))

        for i, query_id in enumerate(
            tqdm(np.random.choice(len(self.dataset_dict[self.query_key]), h))
        ):
            query_img, query_label, closest_list = self.er.get_top_n(
                self.best_ids, query_id, w - 1, 100e3
            )
            axis[i][0].imshow(self.tensor_to_img(query_img))
            axis[i][0].set_title(self.label_to_coord(query_label))
            for j, (img, label) in enumerate(closest_list):
                axis[i][j + 1].imshow(self.tensor_to_img(img))
                axis[i][j + 1].set_title(
                    str(self.label_to_coord(label))
                    + " "
                    + str(self.er.label_comparation(query_label, label))
                )
            # print(query_id)
            # query_img, query_label = dataset_dict[QUERY_KEY][query_id]
            # axis[i][0].imshow(self.tensor_to_img(query_img))
            # axis[i][0].set_title(self.label_to_coord(query_label))

            # for j in range(w - 1):
            #     ref_id = best_ids[j][query_id]

            #     cur_item = dataset_dict[REF_KEY][ref_id]
            #     axis[i][j + 1].imshow(self.tensor_to_img(cur_item[0]))
            #     axis[i][j + 1].set_title(
            #         str(self.label_to_coord(cur_item[1]))
            #         + " "
            #         + str(self.er.label_comparation(query_label, cur_item[1]))
            # )
        plt.show()

    def draw_subset(self, id_list, dataset_key, w, correct_id):
        _, axis = plt.subplots(w, w, figsize=(w * 5, w * 5))
        axis = axis.flatten()
        for id, ax in zip(id_list[: len(axis)], axis):
            ax.imshow(self.tensor_to_img(self.dataset_dict[dataset_key][id][0]))
            ax.set_title(correct_id[id] + 1)
        plt.show()

    def draw_closest(self, query_id, n, radius):
        query_img, query_label, closest_list = self.er.get_top_n(
            self.best_ids, query_id, n, radius
        )
        n = len(closest_list)
        _, axis = plt.subplots(1, n + 1, figsize=(20, 20))

        axis[0].imshow(self.tensor_to_img(query_img))
        axis[0].set_title(self.label_to_coord(query_label))
        for j, (img, label) in enumerate(closest_list):
            axis[j + 1].imshow(self.tensor_to_img(img))
            axis[j + 1].set_title(
                str(self.label_to_coord(label))
                + " "
                + str(self.er.label_comparation(query_label, label))
            )

        plt.show()

    def draw_by_coord(self, req_coord, dataset_key):
        for i, label in enumerate(self.dataset_dict[dataset_key].label_list):
            coord = self.label_to_coord(label)
            if coord == req_coord:
                break
        else:
            return
        img = self.tensor_to_img(self.dataset_dict[dataset_key][i][0])
        plt.imshow(img)
        return img
        
