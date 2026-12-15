"""Native judge packaging and score aggregation with the recorded garden verdict."""
from coworld.evaluate import native_unrounded_score, score_workspace
from coworld.workspace import copy_source, describe, verified
from coworld.world.pipeline import settings


def test_local_judge_replay(tmp_path, garden, cfg):
    source = verified(garden[0], garden[1])
    workspace = tmp_path / 'work'
    copy_source(source, workspace)
    expected = describe(source)
    cfg = settings(cfg)
    result = score_workspace(cfg, workspace, tmp_path / 'rating', 0, garden[1], live=False)
    assert 0 <= native_unrounded_score(result) <= 1
    assert describe(workspace) == expected
    assert (workspace / 'judge/r00/local-evidence.json').is_file()
    assert not (workspace / '.git').exists()
    assert list((tmp_path / 'rating/packet').glob('img_*.png'))
