import pytest

from demo.navigation import ScanSchedule


def test_scan_completes_fixed_steps_and_settles():
    scan = ScanSchedule(
        step_deg=60.0, yaw_rate=0.4, settle_s=0.2, max_steps=2, direction=1
    )
    dt = 0.01
    yaw_values = set()
    saw_settle = False
    for _ in range(5000):
        vx, yaw = scan.step(dt)
        assert vx == 0.0
        if yaw != 0.0:
            yaw_values.add(round(yaw, 6))
        if scan.at_settle:
            saw_settle = True
        if scan.done:
            break

    assert scan.done
    assert scan.phase == "done"
    assert scan.step_index == 2
    assert yaw_values == {0.4}
    assert saw_settle


def test_scan_after_done_is_stationary():
    scan = ScanSchedule(
        step_deg=60.0, yaw_rate=0.4, settle_s=0.0, max_steps=1, direction=1
    )
    scan.step(10.0)
    assert scan.done
    assert scan.step(1.0) == (0.0, 0.0)


def test_scan_direction_and_validation():
    scan = ScanSchedule(
        step_deg=60.0, yaw_rate=0.4, settle_s=0.1, max_steps=1, direction=-1
    )
    _, yaw = scan.step(0.01)
    assert yaw == pytest.approx(-0.4)

    with pytest.raises(ValueError):
        ScanSchedule(step_deg=0.0)
    with pytest.raises(ValueError):
        ScanSchedule(yaw_rate=0.0)
    with pytest.raises(ValueError):
        ScanSchedule(max_steps=0)
