from itertools import count
from unittest.mock import Mock

import pytest

from lm_eval.models.huggingface import HFLM


@pytest.mark.parametrize(("schedule", "groups"), [(1, 3), (2, 4), (2, 3), (4, 7)])
def test_auto_batch_probes_are_bounded_by_schedule(schedule, groups):
    # Ranks with equally many requests can have different numbers of contexts
    # after grouping. Each detection requires a matching gather on every rank.
    lm = HFLM.__new__(HFLM)
    lm.batch_schedule = schedule
    lm.batch_sizes = {}
    lm.max_batch_size = 16
    lm._detect_batch_size = Mock(side_effect=count(1))

    requests = range(groups)
    sizes = [lm._batch_scheduler(pos, requests) for pos in requests]

    assert lm._detect_batch_size.call_count == schedule
    assert sizes[-1] == schedule
