from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar, Dict, Optional

import numpy as np
import pandas as pd

from cleanlab.datalab.internal.issue_manager import IssueManager
from cleanlab.dataset import label_signal_pvalue

if TYPE_CHECKING:  # pragma: no cover
    from cleanlab.datalab.datalab import Datalab


class LabelSignalIssueManager(IssueManager):
    """Manages the dataset-level question of whether the labels carry *any* extractable signal.

    This issue is logically prior to the per-example ``label`` issue: label-error detection
    estimates *which* examples are mislabeled, which presupposes there is a meaningful signal for
    labels to deviate from. On a dataset with no real signal (e.g. shuffled labels), the
    confident-learning machinery is not designed to be trustworthy, yet can still return results
    that look informative. This manager runs an exact Poisson-binomial test of the null hypothesis
    H0 = "the labels carry no information beyond the class prior" and flags the dataset when that
    null *cannot* be rejected.

    Parameters
    ----------
    datalab :
        The Datalab instance that this issue manager searches for issues in.

    delta :
        Significance level for the test. The dataset is flagged as having a label-signal issue when
        the p-value exceeds ``delta``, i.e. when no signal could be detected at this level.
        Rejecting H0 iff ``p_value <= delta`` controls the false-positive rate at ``<= delta``.

    Note
    ----
    This class will only flag a single example as an issue if the dataset as a whole has no
    detectable label signal. This type of issue is a property of the entire dataset rather than of
    individual examples, so the p-value admits no per-example decomposition: every example receives
    the same score, and one representative example is flagged (mirroring
    :py:class:`NonIIDIssueManager <cleanlab.datalab.internal.issue_manager.noniid.NonIIDIssueManager>`,
    which handles the analogous dataset-level non-IID test the same way).

    Warning
    -------
    The underlying test runs in O(n_samples^2) time (a sequential Poisson-binomial convolution), so
    it can be slow on very large datasets (tens of thousands of examples or more). See
    `~cleanlab.dataset.label_signal_pvalue` for the algorithmic alternatives that are *not*
    implemented here.
    """

    description: ClassVar[
        str
    ] = """Whether the dataset's labels carry any statistically detectable
    signal at all, i.e. whether the given predictions match the given labels
    better than chance would explain.

    The test is an exact Poisson-binomial survival function for the null
    hypothesis that the labels are independent of the predictions and follow
    only the empirical class prior. Failing to reject that null means no
    label signal could be detected, and that downstream per-example label
    quality results should not be trusted.
    """
    issue_name: ClassVar[str] = "label_signal"
    verbosity_levels = {
        0: ["p-value"],
        1: [],
        2: [],
    }

    def __init__(
        self,
        datalab: Datalab,
        delta: float = 0.05,
        **_,
    ):
        super().__init__(datalab)
        self.delta = delta
        self.p_value: Optional[float] = None

    def find_issues(
        self,
        pred_probs: Optional[np.ndarray] = None,
        **kwargs,
    ) -> None:
        if pred_probs is None:
            raise ValueError(
                "The label_signal issue type requires `pred_probs` to be provided, since the "
                "underlying test needs per-example alignment between predictions and labels."
            )
        labels = self.datalab.labels
        if not isinstance(labels, np.ndarray):
            raise TypeError(
                f"Expected labels to be a numpy array of shape (n_samples,) to use with "
                f"LabelSignalIssueManager, but got {type(labels)} instead."
            )
        pred_probs = np.asarray(pred_probs)
        if len(pred_probs) != len(labels):
            raise ValueError(
                f"pred_probs and labels must have the same length, but got {len(pred_probs)} "
                f"and {len(labels)}."
            )

        self.p_value = label_signal_pvalue(
            predictions=pred_probs.argmax(axis=1),
            labels=labels,
        )

        # A large p-value means H0 ("no signal beyond the class prior") could not be rejected,
        # which is the problem this issue type reports. Hence the quality score is 1 - p_value:
        # near 0 when no signal was detected, near 1 when the signal is unambiguous.
        num_examples = len(labels)
        scores = np.full(num_examples, 1.0 - self.p_value, dtype=float)

        issue_mask = np.zeros(num_examples, dtype=bool)
        no_signal_detected = self.p_value > self.delta
        if no_signal_detected:
            issue_mask[scores.argmin()] = True

        self.issues = pd.DataFrame(
            {
                f"is_{self.issue_name}_issue": issue_mask,
                self.issue_score_key: scores,
            },
        )

        self.summary = self.make_summary(score=1.0 - self.p_value)

        self.info = self.collect_info()

    def collect_info(self) -> dict:
        if self.p_value is None:
            raise ValueError("collect_info() must be called after find_issues().")

        issues_dict = {
            "p-value": self.p_value,
            "signal_detected": bool(self.p_value <= self.delta),
        }

        params_dict = {
            "delta": self.delta,
        }

        info_dict: Dict[str, Any] = {
            **issues_dict,
            **params_dict,
        }
        return info_dict
