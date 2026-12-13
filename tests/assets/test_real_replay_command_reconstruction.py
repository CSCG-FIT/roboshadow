"""Captured control inputs keep the delivery raw CAN clock and references."""

import io
import zipfile

import numpy as np
import pytest

from sim_exam.paths import sources_root
from sim_exam.tasks.common.real_replay import recording as asset_recording
from sim_exam.tasks.common.real_replay import teleop

pytestmark = pytest.mark.sources


@pytest.mark.parametrize("recording", ["clean_table", "hannuo"])
def test_reconstructed_inputs_match_raw_can_outside_local_edit_windows(
    tmp_path, recording
):
    package = "mujoco_replays_9tasks_20261021"
    prefix = f"{package}/tasks/{recording}/"
    with zipfile.ZipFile(
        sources_root() / "tasks" / "real-replay" / f"{package}.zip"
    ) as archive:
        raw = {
            side: np.load(io.BytesIO(archive.read(prefix + f"joints_side{side}.npz")))
            for side in (0, 1)
        }
        with np.load(
            io.BytesIO(archive.read(prefix + "raw/cameras/top/frames.npz"))
        ) as top:
            first_frame = top["rgb_s"][0]
    task = {"clean_table": "R6", "hannuo": "R8"}[recording]
    commands = teleop(task)
    time = commands["source_time_s"]
    assert np.all(np.diff(time) > 0)
    # Absolute SDK timestamps have sub-microsecond float64 quantization.
    # Require a millisecond grid to within one representable clock increment.
    np.testing.assert_allclose(
        np.diff(time), 0.001, atol=np.spacing(np.max(np.abs(time))), rtol=0
    )
    # Both recordings' documented local corrections start later than 10s.
    # Their first second must therefore reproduce the original per-joint CAN
    # values, rather than the controller's later simulated tracking response.
    early = time < first_frame + 1
    assert early.any()
    for index, side in enumerate(("left", "right")):
        targets = commands["source_position_commands"][:, 7 * index : 7 * index + 6]
        assert targets.shape == (len(time), 6)
        expected = np.stack(
            [
                np.interp(time[early], raw[index][f"t{j}"], raw[index][f"v{j}"])
                for j in range(6)
            ],
            axis=1,
        )
        np.testing.assert_allclose(targets[early], expected, atol=1e-12, rtol=0)
        opening = commands["source_position_commands"][:, 7 * index + 6]
        assert opening.shape == time.shape
        assert np.all((opening >= 0) & (opening <= 0.1))
    provenance = asset_recording(task)["source"]["control_reconstruction"]
    assert provenance["physics_steps"] > 0
    assert {
        "replay.py",
        "common.py",
        "traj_edit.py",
        "accepted_edits.json",
        "raw/state_samples.npz",
        "gripper_can.npz",
    } <= provenance["source_file_sha256"].keys()
