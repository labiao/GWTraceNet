import numpy as np


class Evaluator:
    """Confusion-matrix evaluator for semantic segmentation."""

    def __init__(self, num_class: int):
        self.num_class = num_class
        self.confusion_matrix = np.zeros((self.num_class,) * 2, dtype=np.float64)
        self.eps = 1e-8

    def get_tp_fp_tn_fn(self):
        tp = np.diag(self.confusion_matrix)
        fp = self.confusion_matrix.sum(axis=0) - tp
        fn = self.confusion_matrix.sum(axis=1) - tp
        tn = tp.sum() - tp
        return tp, fp, tn, fn

    def Precision(self):
        tp, fp, _, _ = self.get_tp_fp_tn_fn()
        return np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)

    def Recall(self):
        tp, _, _, fn = self.get_tp_fp_tn_fn()
        return np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)

    def F1(self):
        precision = self.Precision()
        recall = self.Recall()
        return np.divide(
            2.0 * precision * recall,
            precision + recall,
            out=np.zeros_like(precision),
            where=(precision + recall) > 0,
        )

    def OA(self):
        return float(np.diag(self.confusion_matrix).sum() / (self.confusion_matrix.sum() + self.eps))

    def Intersection_over_Union(self):
        tp, fp, _, fn = self.get_tp_fp_tn_fn()
        return np.divide(tp, tp + fn + fp, out=np.zeros_like(tp), where=(tp + fn + fp) > 0)

    def _generate_matrix(self, gt_image, pre_image):
        mask = (gt_image >= 0) & (gt_image < self.num_class)
        label = self.num_class * gt_image[mask].astype(np.int64) + pre_image[mask].astype(np.int64)
        count = np.bincount(label, minlength=self.num_class ** 2)
        return count.reshape(self.num_class, self.num_class)

    def add_batch(self, gt_image, pre_image):
        assert gt_image.shape == pre_image.shape, (
            f"pre_image shape {pre_image.shape}, gt_image shape {gt_image.shape}"
        )
        self.confusion_matrix += self._generate_matrix(gt_image, pre_image)

    def reset(self):
        self.confusion_matrix = np.zeros((self.num_class,) * 2, dtype=np.float64)
