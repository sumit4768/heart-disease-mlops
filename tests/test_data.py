import numpy as np
import pandas as pd
import pytest

from heart import config
from heart.data import clean, load_raw, missing_report, split_xy


def test_raw_shape_and_columns(raw_df):
    assert raw_df.shape == (303, 14)
    assert list(raw_df.columns) == config.RAW_COLUMNS


def test_question_marks_become_nan(raw_df):
    # The Cleveland file has 4 missing 'ca' and 2 missing 'thal' values.
    assert raw_df["ca"].isna().sum() == 4
    assert raw_df["thal"].isna().sum() == 2


def test_target_is_binary(clean_df, raw_df):
    assert set(clean_df[config.TARGET].unique()) == {0, 1}
    assert "num" not in clean_df.columns
    # every num > 0 maps to 1
    assert clean_df[config.TARGET].sum() == (raw_df["num"] > 0).sum()


def test_clean_marks_impossible_values_missing():
    row = [63, 1, 1, 145, 233, 1, 2, 150, 0, 2.3, 3, 0, 6, 0]
    bad = row.copy()
    bad[3] = 999  # trestbps
    df = pd.DataFrame([row, bad], columns=config.RAW_COLUMNS)
    out = clean(df)
    assert np.isnan(out.loc[1, "trestbps"])
    assert out.loc[0, "trestbps"] == 145


def test_clean_drops_duplicates():
    row = [63, 1, 1, 145, 233, 1, 2, 150, 0, 2.3, 3, 0, 6, 1]
    df = pd.DataFrame([row, row], columns=config.RAW_COLUMNS)
    assert len(clean(df)) == 1


def test_clean_does_not_mutate_input(raw_df):
    before = raw_df.copy()
    clean(raw_df)
    pd.testing.assert_frame_equal(raw_df, before)


def test_missing_report(clean_df):
    rep = missing_report(clean_df)
    assert set(rep.index) == {"ca", "thal"}
    assert rep.loc["ca", "missing"] == 4


def test_split_xy(clean_df):
    X, y = split_xy(clean_df)
    assert list(X.columns) == config.INPUT_FEATURES
    assert len(X) == len(y)
    assert config.TARGET not in X.columns


def test_load_raw_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_raw(tmp_path / "nope.data")
