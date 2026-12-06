import os.path as op
import numpy as np
import pandas as pd
import ml_insights as mli

data_path = op.join(op.dirname(op.abspath(__file__)), 'data')


def test_get_range_dict():
    """
    This tests the get_range_dict function on a sample dataframe

    """
    df = pd.read_csv(op.join(data_path,'faux_data.csv'))
    rd = mli.get_range_dict(df, max_pts=172)
    assert (len(rd['int1']), len(rd['int2'])) == (100, 172)
    assert len(rd['float1']) == 172
    assert (len(rd['str1']), len(rd['str2'])) == (172, 50)
