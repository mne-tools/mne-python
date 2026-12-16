"""Run tests for writing."""

# Authors: The MNE-Python contributors.
# License: BSD-3-Clause
# Copyright the MNE-Python contributors.

import pytest

from mne._fiff.constants import FIFF
from mne._fiff.write import _get_split_size, start_file, write_int


def test_write_int(tmp_path):
    """Test that write_int raises an error on bad values."""
    with start_file(tmp_path / "temp.fif") as fid:
        write_int(fid, FIFF.FIFF_MNE_EVENT_LIST, [2147483647])  # 2 ** 31 - 1
        write_int(fid, FIFF.FIFF_MNE_EVENT_LIST, [])  # 2 ** 31 - 1
        with pytest.raises(TypeError, match=r".*exceeds max.*EVENT_LIST\)"):
            write_int(fid, FIFF.FIFF_MNE_EVENT_LIST, [2147483648])  # 2 ** 31
        with pytest.raises(TypeError, match="Cannot safely write"):
            write_int(fid, FIFF.FIFF_MNE_EVENT_LIST, [0.0])  # float


def test_get_split_size():
    """Test _get_split_size parsing and bounds."""
    assert _get_split_size("100MB") == _get_split_size("100MiB") == 100 * 2**20
    assert _get_split_size("1.5GB") == _get_split_size("1.5GiB") == int(1.5 * 2**30)
    assert _get_split_size("2GB") == _get_split_size("2GiB") == 2**31
    assert _get_split_size(int(2e9)) == int(2e9)
    with pytest.raises(ValueError, match="has to end with"):
        _get_split_size("100KB")
    with pytest.raises(ValueError, match="cannot be larger than"):
        _get_split_size("2.1GiB")
    with pytest.raises(ValueError, match="cannot be larger than"):
        _get_split_size(2**31 + 1)
