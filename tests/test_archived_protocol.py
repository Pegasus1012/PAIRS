from pathlib import Path
import numpy as np
from pairs.evaluation import recount

ROOT=Path(__file__).resolve().parents[1]


def test_complete_archived_evaluations():
    result=recount(ROOT/'data/evaluation')
    assert result['pusht']['frozen']['episodes']==450
    assert result['pusht']['frozen']['successes']==107
    assert result['pusht']['paired']['successes']==243
    assert [result['controlled_predictor'][m]['successes'] for m in ['frozen','wm_factual','wm_paired','policy']]==[111,115,116,220]
    assert result['cjepa']['doppler']['episodes']==150
    assert result['cjepa']['doppler']['successes']==76


def test_matched_collection_groups():
    for repeat,expected in [(0,64),(1,62),(2,64)]:
        base=ROOT/'data/pusht'/f'repeat_{repeat}'/'collection'
        rows=[]
        for angle in [-45,-30,-15,0,15,30,45]:
            tag=f"comp_{'m' if angle<0 else 'p'}{abs(angle):02d}"
            with np.load(base/tag/'pusht'/f'{tag}.npz',allow_pickle=False) as z:
                rows.append({k:z[k] for k in ['selection_indices','episode_response_contexts','episode_response_context_ready','episode_hidden_rotation_degrees']})
        ref=rows[0]
        assert int(ref['episode_response_context_ready'].sum())==expected
        for row in rows[1:]:
            for key in ['selection_indices','episode_response_context_ready','episode_hidden_rotation_degrees']:
                np.testing.assert_array_equal(ref[key],row[key])
            np.testing.assert_allclose(ref['episode_response_contexts'],row['episode_response_contexts'],atol=1e-6,rtol=0)


def test_no_direction_in_tied_outcomes():
    import pytest
    pytest.importorskip('torch')
    from pairs.train_pusht import relative_bins,comparisons
    labels=relative_bins(np.ones((2,7),dtype=np.float32),3)
    assert np.unique(labels).size==1
    assert comparisons(labels,np.arange(2))['n_groups']==0


def test_safe_checkpoint_and_real_inputs():
    import pytest
    pytest.importorskip('torch')
    from pairs.inference import ResponseAdapter
    with np.load(ROOT/'data/pusht/repeat_0/collection/comp_p00/pusht/comp_p00.npz',allow_pickle=False) as z:
        context=z['episode_response_contexts']
    result=ResponseAdapter(ROOT/'examples/pusht_paired_seed0.pt').predict(context)
    assert result.shape==(64,)
    assert np.isfinite(result).all() and (abs(result)<=60).all()
