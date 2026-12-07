import pytest

from desk_core.fist_bump import LOAD_LIMIT, LOAD_SPIKE, load_limit_reached


@pytest.mark.parametrize(("baseline", "sample", "reached"), [
    (0, LOAD_SPIKE - 1, False),
    (0, LOAD_SPIKE, True),
    (LOAD_LIMIT - 1, LOAD_LIMIT - 1, False),
    (LOAD_LIMIT - 1, LOAD_LIMIT, True),
    (LOAD_LIMIT, LOAD_LIMIT, True),
])
def test_load_guard_stops_on_either_spike_or_absolute_limit(baseline, sample, reached):
    assert load_limit_reached({1: 0, 2: sample}, {1: 0, 2: baseline}) is reached
