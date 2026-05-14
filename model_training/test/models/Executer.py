import os
import pickle
from test_utils.embeddings import EmbeddingReader, get_best_ids, get_correct_id


class Executor:
    def __init__(self, script_directory):
        self.script_directory = script_directory

    def cache_variable(self, var_name: str, compute_func, update_cache=False):
        """
        Cache a variable to a file named after var_name with a .pkl extension.
        If the file exists, load the variable from file.
        Otherwise, calculate it by calling compute_func, save it to file, and return it.

        Parameters:
        - var_name (str): The name of the variable (used as filename).
        - compute_func (callable): Function that returns the value to cache.

        Returns:
        - The cached or newly computed variable.
        """
        filename = f"{self.script_directory}/cache/{var_name}.pkl"

        if os.path.exists(filename) and not update_cache:
            with open(filename, "rb") as f:
                value = pickle.load(f)
                return value
        else:
            value = compute_func()
            with open(filename, "wb") as f:
                pickle.dump(value, f)
            return value

    def get_info(
        self,
        er: EmbeddingReader,
        query_key,
        ref_key,
        dist,
        update_cache=False,
        nms=True,
        valid_shift=3,
    ):
        embeddings_ref, labels_ref = self.cache_variable(
            ref_key + "_values",
            lambda: er.get_embeddings_labels(ref_key),
            update_cache,
        )
        embeddings_quer, labels_quer = self.cache_variable(
            query_key + "_values",
            lambda: er.get_embeddings_labels(query_key),
            update_cache,
        )

        best_ids, distance_matrix = self.cache_variable(
            f"{query_key}_{ref_key}_best_ids",
            lambda: get_best_ids(embeddings_ref, embeddings_quer, dist),
            update_cache,
        )

        if nms > 0:
            best_ids = self.cache_variable(
                f"{query_key}_{ref_key}_best_ids_nms",
                lambda: er.apply_nms(best_ids.T).T,
                update_cache,
            ).T

        comp_table = self.cache_variable(
            f"{query_key}_{ref_key}_{valid_shift}_comp_table" + "_nms" * nms,
            lambda: er.get_compare_table(best_ids),
            update_cache,
        )

        correct_id_list = self.cache_variable(
            f"{query_key}_{ref_key}_{valid_shift}_correct_id_list" + "_nms" * nms,
            lambda: get_correct_id(comp_table),
            update_cache,
        )

        return (
            embeddings_ref,
            labels_ref,
            embeddings_quer,
            labels_quer,
            best_ids,
            distance_matrix,
            comp_table,
            correct_id_list,
        )
