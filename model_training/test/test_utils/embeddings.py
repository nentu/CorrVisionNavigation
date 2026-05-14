import numpy as np
from tqdm import tqdm
from queue import Queue


class SelfClearQueue(Queue):
    def __init__(self, maxsize=0):
        super().__init__(maxsize)

    def put(self, item):
        if self.full():
            self.get()
        super().put(item)

    def data(self):
        return np.array(self.queue)


# ----START: NMS----
def contains_shift(coord_list, coord, shift):
    if coord_list.size == 0:
        return False
    shift = int(shift)
    dist = np.linalg.norm(coord_list - coord)
    return (dist < shift).any()


def ll2array(list_list):
    list_list2 = list_list.copy()

    w = max([len(i) for i in list_list2])

    for i in range(len(list_list2)):
        row = list_list2[i]
        row += [row[-1]] * (w - len(row))
    return np.array(list_list2)


# ----END: NMS----


def numpy_normalize(x, p=2, dim=1, eps=1e-12):
    norm = np.linalg.norm(x, ord=p, axis=dim, keepdims=True)
    return x / norm


def get_best_ids(embeddings_ref, embeddings_quer, distance):
    distance_matrix = np.zeros([embeddings_quer.shape[0], embeddings_ref.shape[0]])

    for r, ref in enumerate(tqdm(embeddings_ref, desc="Best ids")):
        for q, query in enumerate(embeddings_quer):
            distance_matrix[q][r] = distance(ref, query)

    return np.argsort(distance_matrix, 1), distance_matrix


def get_correct_id(best_ids):
    res = list()
    for i, row in enumerate(best_ids):
        res.append(np.where(row)[0][0])
    return np.array(res)


class EmbeddingReader:
    def __init__(
        self,
        tester,
        dataset_dict,
        trunk,
        embedder,
        query_key,
        ref_key,
        label_to_coord,
        valid_shift=3,
    ):
        self.tester = tester
        self.dataset_dict = dataset_dict
        self.trunk = trunk
        self.embedder = embedder
        self.query_key = query_key
        self.ref_key = ref_key
        self.label_to_coord = label_to_coord
        self.valid_shift = valid_shift

    def get_embeddings_labels(self, name):
        emb = self.tester.get_all_embeddings(
            dataset=self.dataset_dict[name],  # Any pytorch dataset
            trunk_model=self.trunk,  # your model
            embedder_model=self.embedder,  # by default this will be a no-op
            collate_fn=None,  # custom collate_fn for the dataloader
            eval=True,  # set models to eval mode
            return_as_numpy=True,
        )
        # emb = numpy_normalize(emb)
        return emb

    def label_comparation(self, label_a, label_b):
        _, a_x, a_y = self.label_to_coord(label_a)
        _, b_x, b_y = self.label_to_coord(label_b)
        return (np.abs(a_x - b_x) < self.valid_shift) & (
            np.abs(a_y - b_y) < self.valid_shift
        )

    def get_compare_table(self, best_ids):
        q_ds_ll = self.dataset_dict[self.query_key].label_list
        r_ds_ll = self.dataset_dict[self.ref_key].label_list
        start_y = 0

        res = np.full(best_ids.shape, False)

        if self.query_key == self.ref_key:
            start_y = 1

        for x in tqdm(range(best_ids.shape[0]), desc="Compare table"):
            for y in range(start_y, best_ids.shape[1]):
                origine_label = q_ds_ll[x]
                cur_label = r_ds_ll[best_ids[x][y]]
                res[x][y] = self.label_comparation(origine_label, cur_label)
        return res

    def get_top_n(self, best_ids, query_id, n, radius):
        query_img, query_label = self.dataset_dict[self.query_key][query_id]
        query_coord = np.array(self.label_to_coord(query_label))[1:]

        closest_list = list()
        j = -1
        while len(closest_list) < n and (j + 1) < best_ids.shape[0]:
            j += 1
            ref_id = best_ids[j][query_id]

            ref_label = self.dataset_dict[self.ref_key].label_list[ref_id]
            if (
                np.linalg.norm(self.label_to_coord(ref_label)[1:] - query_coord)
                > radius
            ):
                continue
            closest_list.append(self.dataset_dict[self.ref_key][ref_id])
        return query_img, query_label, closest_list

    def apply_nms(self, best_ids):
        best_ids_nms = list()

        label_list = self.dataset_dict[self.ref_key].label_list
        # label_list = np.array(self.dataset_dict[self.ref_key].label_list)

        for quer_i in tqdm(range(best_ids.shape[1]), desc="NMS"):
            cur_best_ids = best_ids[:, quer_i]
            coord_list = [
                self.label_to_coord(label_list[lbl_id]) for lbl_id in cur_best_ids
            ]

            # coord_list = self.label_to_coord(label_list[cur_best_ids])

            nms_coord_list = list()
            nms_id_list = list()

            for i, coord in enumerate(coord_list):
                if contains_shift(
                    np.array(nms_coord_list[-10:]), coord, self.valid_shift
                ):
                    continue
                cur_lbl_id = cur_best_ids[i]
                nms_coord_list.append(coord)
                nms_id_list.append(cur_lbl_id)
            best_ids_nms.append(nms_id_list)
        return ll2array(best_ids_nms)
