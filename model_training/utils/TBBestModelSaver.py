import os
import pandas as pd
from dataclasses import dataclass
from functools import lru_cache
import shutil


@dataclass
class SaveMetric:
    name: str
    max: bool


class BestModelSaver:
    def __init__(self, experiment_name, dataset_name, save_metric_list):
        self.dataset_name = dataset_name
        self.save_metric_list = save_metric_list

        self.tb_root = (
            "/home/artem/Documents/relocation/source/experiments/" + experiment_name
        )
        self.best_metric = dict()

    def end_epoch_hook(self):
        last_row = self.get_last_metric(self.dataset_name)
        model_name = os.path.join(
            self.tb_root, "example_saved_models", f"trunk_{int(last_row['epoch'])}.pth"
        )

        for save_metric in self.save_metric_list:
            metric_name, maximize = save_metric.name, save_metric.max
            self.mb_save(model_name, last_row, metric_name, maximize)

    def mb_save(self, model_name, last_row, metric_name, maximize):
        metric = last_row[metric_name]
        if metric_name not in self.best_metric.keys():
            self.best_metric[metric_name] = metric
            need_save = True
        else:
            if self.best_metric[metric_name] == metric:
                return

            need_save = False
            if maximize:
                need_save = self.best_metric[metric_name] < metric
            else:
                need_save = self.best_metric[metric_name] > metric
        if need_save:
            self.best_metric[metric_name] = metric
            shutil.copy(
                model_name,
                os.path.join(
                    self.tb_root,
                    "example_saved_models",
                    f"trunk_{metric_name}_{int(last_row['epoch'])}.pth",
                ),
            )

    def get_last_metric(self, dataset_name):
        metrics_root = os.path.join(self.tb_root, "example_logs")

        for fname in os.listdir(metrics_root):
            if dataset_name.lower() in fname.lower():
                csv_path = os.path.join(metrics_root, fname)
                df = pd.read_csv(csv_path)
                return df[df["epoch"] == df["epoch"].max()].iloc[0]
        return None
