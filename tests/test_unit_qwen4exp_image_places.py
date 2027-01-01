"""Where the tokens and index blocks of a Qwen4Exp prompt with images stand for the rotation."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from hipengine.core.memory import DeviceBuffer
from hipengine.runtime import qwen4_exp_runner as runner_module
from hipengine.runtime.qwen4_exp_runner import Qwen4ExpGGUFResidentModelRunner


@pytest.fixture
def runner(monkeypatch):
    runner = object.__new__(Qwen4ExpGGUFResidentModelRunner)
    runner.runtime = None
    runner.index_states = [SimpleNamespace(block_starts=DeviceBuffer(64, 5 * 8), compression_ratio=4)]
    runner.uploads = []
    monkeypatch.setattr(runner_module, "copy_host_array_to_device",
                        lambda buffer, values, nbytes, runtime: runner.uploads.append(values.tolist()))
    return runner


# Two tokens of text, an image of 2 x 3, and two more of text.
PLACES = np.array([[0, 1, 2, 2, 2, 2, 2, 2, 5, 6], [0, 1, 2, 2, 2, 3, 3, 3, 5, 6], [0, 1, 2, 3, 4, 2, 3, 4, 5, 6]])


def test_pieces_and_later_steps_go_on_where_the_prompt_stands(runner) -> None:
    assert runner.rope_places(3, 2) is None and runner.block_places(5, 4) is None
    runner.read_images(object(), PLACES)
    assert runner.rope_shift == -3
    np.testing.assert_array_equal(runner.rope_places(4, 3), PLACES[:, 4:7])
    np.testing.assert_array_equal(runner.rope_places(9, 3), np.tile([6, 7, 8], (3, 1)))
    np.testing.assert_array_equal(runner.rope_places(20, 1), np.full((3, 1), 17))
    # Blocks of four tokens: one that begins in the image has its place, later ones that of the text there.
    assert runner.uploads == [[0, 2, 5, 9, 13]]


def test_a_prompt_of_text_gets_the_plain_places_back(runner) -> None:
    runner.read_images(object(), PLACES)
    runner.read_images(None, None)
    assert runner.uploads[-1] == [0, 4, 8, 12, 16] and runner.prompt_images is None and runner.rope_shift == 0
    runner.read_images(None, None)
    assert len(runner.uploads) == 2


@pytest.mark.parametrize("images,places", [(None, PLACES), (object(), None), (object(), PLACES[:2]), (object(), PLACES - 1)])
def test_images_without_their_places_are_refused(runner, images, places) -> None:
    with pytest.raises(ValueError, match="places"):
        runner.read_images(images, places)
