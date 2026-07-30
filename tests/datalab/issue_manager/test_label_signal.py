import numpy as np
import pytest

from cleanlab.datalab.internal.issue_manager.label_signal import LabelSignalIssueManager

SEED = 42


class TestLabelSignalIssueManager:
    """Tests for the Datalab wiring of the label-signal test.

    The statistical properties of the test itself (exactness, Type-I error calibration)
    are covered in tests/test_dataset.py against the pure function.
    """

    K = 3
    N = 200

    @pytest.fixture
    def labels(self):
        rng = np.random.RandomState(SEED)
        return rng.randint(0, self.K, self.N)

    @pytest.fixture
    def strong_signal_pred_probs(self, labels):
        pred_probs = np.full((self.N, self.K), 0.1)
        pred_probs[np.arange(self.N), labels] = 0.8
        return pred_probs

    @pytest.fixture
    def no_signal_pred_probs(self):
        rng = np.random.RandomState(SEED + 1)
        return rng.dirichlet(np.ones(self.K), size=self.N)

    @pytest.fixture
    def create_issue_manager(self, lab, labels, monkeypatch):
        def manager(labels=labels, **kwargs):
            monkeypatch.setattr(lab._labels, "labels", labels)
            return LabelSignalIssueManager(datalab=lab, **kwargs)

        return manager

    def test_find_issues_with_strong_signal(self, create_issue_manager, strong_signal_pred_probs):
        issue_manager = create_issue_manager()
        issue_manager.find_issues(pred_probs=strong_signal_pred_probs)
        issues, summary = issue_manager.issues, issue_manager.summary

        # H0 ("no signal") is decisively rejected, so nothing is flagged.
        assert np.sum(issues["is_label_signal_issue"]) == 0
        assert issue_manager.p_value < 1e-10
        assert summary["issue_type"][0] == "label_signal"
        assert summary["score"][0] == pytest.approx(1.0)
        np.testing.assert_allclose(issues["label_signal_score"], np.ones(self.N))

    def test_find_issues_with_no_signal(self, create_issue_manager, no_signal_pred_probs):
        issue_manager = create_issue_manager()
        issue_manager.find_issues(pred_probs=no_signal_pred_probs)
        issues, summary = issue_manager.issues, issue_manager.summary

        # H0 cannot be rejected: exactly one representative example is flagged, mirroring
        # NonIIDIssueManager's handling of a dataset-level issue.
        assert issue_manager.p_value > 0.05
        assert np.sum(issues["is_label_signal_issue"]) == 1
        assert summary["score"][0] == pytest.approx(1.0 - issue_manager.p_value)
        np.testing.assert_allclose(
            issues["label_signal_score"], np.full(self.N, 1.0 - issue_manager.p_value)
        )

    def test_score_is_one_minus_pvalue(self, create_issue_manager, no_signal_pred_probs):
        """A large p-value (no detectable signal) must map to a *low* quality score."""
        issue_manager = create_issue_manager()
        issue_manager.find_issues(pred_probs=no_signal_pred_probs)
        assert 0.0 <= issue_manager.summary["score"][0] <= 1.0
        assert issue_manager.summary["score"][0] == pytest.approx(1.0 - issue_manager.p_value)

    def test_delta_controls_flagging(self, create_issue_manager, no_signal_pred_probs):
        """With delta above the observed p-value, H0 is rejected and nothing is flagged."""
        lenient = create_issue_manager(delta=0.0)
        lenient.find_issues(pred_probs=no_signal_pred_probs)
        assert np.sum(lenient.issues["is_label_signal_issue"]) == 1

        permissive = create_issue_manager(delta=1.0)
        permissive.find_issues(pred_probs=no_signal_pred_probs)
        assert np.sum(permissive.issues["is_label_signal_issue"]) == 0

    def test_missing_pred_probs_raises(self, create_issue_manager):
        issue_manager = create_issue_manager()
        with pytest.raises(ValueError, match="requires `pred_probs`"):
            issue_manager.find_issues()

    def test_mismatched_length_raises(self, create_issue_manager, strong_signal_pred_probs):
        issue_manager = create_issue_manager()
        with pytest.raises(ValueError, match="same length"):
            issue_manager.find_issues(pred_probs=strong_signal_pred_probs[:-1])

    def test_collect_info(self, create_issue_manager, strong_signal_pred_probs):
        issue_manager = create_issue_manager(delta=0.05)
        issue_manager.find_issues(pred_probs=strong_signal_pred_probs)
        info = issue_manager.info
        assert info["p-value"] == issue_manager.p_value
        assert info["signal_detected"] is True
        assert info["delta"] == 0.05

    def test_report(self, create_issue_manager, strong_signal_pred_probs):
        issue_manager = create_issue_manager()
        issue_manager.find_issues(pred_probs=strong_signal_pred_probs)
        report = issue_manager.report(
            issues=issue_manager.issues,
            summary=issue_manager.summary,
            info=issue_manager.info,
        )
        assert isinstance(report, str)
        assert (
            "------------------- label_signal issues --------------------\n\n"
            "Number of examples with this issue:"
        ) in report
        assert "p-value" in report


class TestLabelSignalIssueManagerInDatalab:
    """The manager must participate in Datalab.find_issues() via the registry."""

    def test_registered_for_classification(self):
        from cleanlab.datalab.internal.issue_manager_factory import (
            _IssueManagerFactory,
            list_default_issue_types,
            list_possible_issue_types,
        )
        from cleanlab.datalab.internal.task import Task

        assert "label_signal" in list_possible_issue_types(Task.CLASSIFICATION)
        assert "label_signal" in list_default_issue_types(Task.CLASSIFICATION)
        assert (
            _IssueManagerFactory.from_str("label_signal", Task.CLASSIFICATION)
            is LabelSignalIssueManager
        )

    def test_runs_via_datalab_find_issues(self):
        # Import from the canonical module, not the `cleanlab` top-level re-export:
        # tests/datalab/test_init.py reloads `cleanlab` under a mocked ImportError and
        # leaves cleanlab.Datalab as a DatalabUnavailable stub for the rest of the
        # session. Sibling datalab tests import from cleanlab.datalab.datalab for the
        # same reason.
        from cleanlab.datalab.datalab import Datalab

        rng = np.random.RandomState(SEED)
        N, K = 150, 3
        labels = rng.randint(0, K, N)
        pred_probs = np.full((N, K), 0.1)
        pred_probs[np.arange(N), labels] = 0.8

        lab = Datalab(data={"y": labels}, label_name="y")
        lab.find_issues(pred_probs=pred_probs, issue_types={"label_signal": {}})

        assert "label_signal" in lab.issue_summary["issue_type"].values
        assert lab.get_info("label_signal")["signal_detected"] is True
        assert "is_label_signal_issue" in lab.get_issues("label_signal").columns
