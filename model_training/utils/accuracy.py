import torch
from pytorch_metric_learning.utils import accuracy_calculator
from matplotlib import pyplot as plt


def accuracy_at_k(
    knn_labels, gt_labels, k, avg_of_avgs, return_per_class, label_comparison_fn
):
    curr_knn_labels = knn_labels[:, :k]
    same_label = label_comparison_fn(gt_labels, curr_knn_labels)
    accuracy_per_sample = (torch.sum(same_label, dim=1) > 0).type(torch.float64)
    return accuracy_calculator.maybe_get_avg_of_avgs(
        accuracy_per_sample, gt_labels, avg_of_avgs, return_per_class
    )


def maybe_get_median_of_medians(
    accuracy_per_sample, sample_labels, avg_of_avgs, return_per_class
):
    if avg_of_avgs or return_per_class:
        unique_labels = accuracy_calculator.get_unique_labels(sample_labels)
        mask = accuracy_calculator.c_f.torch_all_from_dim_to_end(
            sample_labels == unique_labels.unsqueeze(1), 2
        )
        mask = torch.t(mask)
        acc_sum_per_class = torch.sum(accuracy_per_sample.unsqueeze(1) * mask, dim=0)
        mask_sum_per_class = torch.sum(mask, dim=0)
        average_per_class = acc_sum_per_class / mask_sum_per_class
        if return_per_class:
            return average_per_class.cpu().tolist()
        return torch.median(average_per_class).item()
    return torch.median(accuracy_per_sample).item()


def more_1_median_rank(
    knn_labels,
    gt_labels,
    avg_of_avgs,
    return_per_class,
    label_comparison_fn,
):
    device = gt_labels.device
    is_same_label = label_comparison_fn(gt_labels, knn_labels)

    indices = torch.arange(is_same_label.shape[1], 0, -1, device=device)
    tmp = is_same_label * indices
    indices = torch.argmax(tmp, 1, keepdim=True) + 1.0

    indices = indices.flatten()
    # indices = indices[indices > 1]

    return (
        maybe_get_median_of_medians(
            indices[indices > 1], gt_labels, avg_of_avgs, return_per_class
        )
        * len(indices[indices > 1])
        / len(indices)
    )


def save_coords_places(coords, places, name, step, tensorboard_writer):
    if tensorboard_writer is None:
        return
    coords = torch.concat(coords, 1)[:, 1:]
    coords = coords - coords.min(0).values
    coords = coords.cpu().to(torch.int32)
    heat_map = torch.ones((1 + coords.max(0).values).tolist()[::-1])

    for (x, y), place in zip(coords, places):
        heat_map[y][x] = min(place, 20)

    figure = plt.figure()
    ax = figure.add_subplot(111)  # Creates axes on the figure
    ax.imshow(heat_map)
    plt.close(figure)  # Clean up before plot_to_image

    tensorboard_writer.add_figure(name, figure, step)


def mean_rank(
    knn_labels,
    gt_labels,
    avg_of_avgs,
    return_per_class,
    label_comparison_fn,
    label_to_coord,
    tensorboard_writer,
    step,
):
    device = gt_labels.device
    is_same_label = label_comparison_fn(gt_labels, knn_labels)

    indices = torch.arange(is_same_label.shape[1], 0, -1, device=device)
    tmp = is_same_label * indices
    indices = torch.argmax(tmp, 1, keepdim=True) + 1.0

    indices = indices.flatten()
    places = accuracy_calculator.maybe_get_avg_of_avgs(
        indices, gt_labels, avg_of_avgs, return_per_class=True
    )
    coords = label_to_coord(gt_labels)

    save_coords_places(coords, places, str(len(places)), step, tensorboard_writer)

    return accuracy_calculator.maybe_get_avg_of_avgs(
        indices, gt_labels, avg_of_avgs, return_per_class
    )


class MyAccuracyCalculator(accuracy_calculator.AccuracyCalculator):
    def __init__(
        self,
        include=(),
        exclude=(),
        avg_of_avgs=False,
        return_per_class=False,
        k=None,
        label_comparison_fn=None,
        device=None,
        knn_func=None,
        kmeans_func=None,
        label_to_coord=None,
        tensorboard_writer=None,
    ):
        super().__init__(
            include,
            exclude,
            avg_of_avgs,
            return_per_class,
            k,
            label_comparison_fn,
            device,
            knn_func,
            kmeans_func,
        )
        self.label_to_coord = label_to_coord
        self.tensorboard_writer = tensorboard_writer

        self.query_cnt = dict()
        self.step = 0

    def calculate_accuracy_at_3(
        self, knn_labels, query_labels, not_lone_query_mask, label_counts, **kwargs
    ):
        knn_labels, query_labels = accuracy_calculator.try_getting_not_lone_labels(
            knn_labels, query_labels, not_lone_query_mask
        )
        if knn_labels is None:
            return accuracy_calculator.nan_accuracy(
                label_counts[0], self.return_per_class
            )
        return accuracy_at_k(
            knn_labels,
            query_labels[:, None],
            3,
            self.avg_of_avgs,
            self.return_per_class,
            self.label_comparison_fn,
        )

    def calculate_accuracy_at_10(
        self, knn_labels, query_labels, not_lone_query_mask, label_counts, **kwargs
    ):
        knn_labels, query_labels = accuracy_calculator.try_getting_not_lone_labels(
            knn_labels, query_labels, not_lone_query_mask
        )
        if knn_labels is None:
            return accuracy_calculator.nan_accuracy(
                label_counts[0], self.return_per_class
            )
        return accuracy_at_k(
            knn_labels,
            query_labels[:, None],
            10,
            self.avg_of_avgs,
            self.return_per_class,
            self.label_comparison_fn,
        )

    def calculate_accuracy_at_20(
        self, knn_labels, query_labels, not_lone_query_mask, label_counts, **kwargs
    ):
        knn_labels, query_labels = accuracy_calculator.try_getting_not_lone_labels(
            knn_labels, query_labels, not_lone_query_mask
        )
        if knn_labels is None:
            return accuracy_calculator.nan_accuracy(
                label_counts[0], self.return_per_class
            )
        return accuracy_at_k(
            knn_labels,
            query_labels[:, None],
            20,
            self.avg_of_avgs,
            self.return_per_class,
            self.label_comparison_fn,
        )

    def calculate_mean_rank(
        self,
        knn_labels,
        query_labels,
        not_lone_query_mask,
        label_counts,
        **kwargs,
    ):
        knn_labels, query_labels = accuracy_calculator.try_getting_not_lone_labels(
            knn_labels, query_labels, not_lone_query_mask
        )
        if knn_labels is None:
            return accuracy_calculator.nan_accuracy(
                label_counts[0], self.return_per_class
            )

        return mean_rank(
            knn_labels,
            query_labels[:, None],
            self.avg_of_avgs,
            self.return_per_class,
            self.label_comparison_fn,
            self.label_to_coord,
            self.tensorboard_writer,
            self.step,
        )

    def calculate_more_1_median_rank(
        self,
        knn_labels,
        query_labels,
        not_lone_query_mask,
        label_counts,
        **kwargs,
    ):
        knn_labels, query_labels = accuracy_calculator.try_getting_not_lone_labels(
            knn_labels, query_labels, not_lone_query_mask
        )
        if knn_labels is None:
            return accuracy_calculator.nan_accuracy(
                label_counts[0], self.return_per_class
            )

        return more_1_median_rank(
            knn_labels,
            query_labels[:, None],
            self.avg_of_avgs,
            self.return_per_class,
            self.label_comparison_fn,
        )

    def requires_knn(self):
        return super().requires_knn() + [
            "accuracy_at_3",
            "accuracy_at_10",
            "accuracy_at_20",
            "mean_rank",
            "more_1_median_rank",
        ]

    def get_accuracy(
        self,
        query,
        query_labels,
        reference=None,
        reference_labels=None,
        ref_includes_query=False,
        include=(),
        exclude=(),
    ):
        name = query.shape[0]
        if name not in self.query_cnt.keys():
            self.query_cnt[name] = 0
        self.step = self.query_cnt[name]

        res = super().get_accuracy(
            query,
            query_labels,
            reference,
            reference_labels,
            ref_includes_query,
            include,
            exclude,
        )

        self.query_cnt[name] += 1
        return res


def create_accuracy_calc(device, label_to_coord, tensorboard_writer=None):
    def my_label_comparison_fn(label_a, label_b):
        _, a_x, a_y = label_to_coord(label_a)
        _, b_x, b_y = label_to_coord(label_b)
        return (torch.abs(a_x - b_x) < 2) & (torch.abs(a_y - b_y) < 2)

    accCalculator = MyAccuracyCalculator(
        include=[
            "mean_reciprocal_rank",
            "mean_rank",
            "more_1_median_rank",
            "precision_at_1",
            "accuracy_at_3",
            "accuracy_at_10",
            "accuracy_at_20",
            "mean_average_precision",
        ],
        label_comparison_fn=my_label_comparison_fn,
        device=device,
        label_to_coord=label_to_coord,
        tensorboard_writer=tensorboard_writer,
    )
    return accCalculator
