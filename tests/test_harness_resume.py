import pytest

from agentopt import ModelHarnessPair, ModelSelector
from agentopt.model_selection.checkpoint import CheckpointError
from tests.test_harness_pairs import RecordingTracker


@pytest.mark.parametrize("automatic", [False, True])
def test_pair_checkpoint_distinguishes_plain_label_and_config(tmp_path, monkeypatch, automatic):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    tracker = RecordingTracker()

    class Agent:
        def __init__(self, combo):
            self.pair = combo["solver"]

        def run(self, question):
            tracker.record("m", 4)
            return int(isinstance(self.pair, ModelHarnessPair))

    def run(candidate):
        kwargs = {} if automatic else {"checkpoint_path": tmp_path / "cells.db"}
        selector = ModelSelector(agent=Agent, models={"solver": [candidate]},
                                 eval_fn=lambda _, x: x, dataset=[(1, None)], tracker=tracker,
                                 model_prices={"m": {"input_price": 1, "output_price": 0}},
                                 upload=False, checkpoint_id="test", **kwargs)
        assert selector.checkpoint_path is not None
        results = selector.select_best(show_ui=False)
        assert results.get_best().accuracy == int(isinstance(candidate, ModelHarnessPair))
        return selector.restored_cells

    pair = ModelHarnessPair("m", "h", "1", "fast")
    assert run(pair) == 0
    assert run(pair) == 1
    for changed in (str(pair), ModelHarnessPair("m", "h", "1", "slow")):
        if automatic:
            assert run(changed) == 0
        else:
            with pytest.raises(CheckpointError, match="setup differs"):
                run(changed)
    assert run(pair) == 1
    assert len(tracker.records) == (3 if automatic else 1)
