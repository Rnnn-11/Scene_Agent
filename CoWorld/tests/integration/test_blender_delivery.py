"""Exercise native Blender and the same local browser used for captures."""
import shutil
import pytest
from coworld.scene_adapter import BlenderSceneAdapter
from coworld.workspace import Failure, read, verified


@pytest.mark.skipif(not shutil.which('blender'), reason='requires Blender')
def test_editable_blend(garden, tmp_path, cfg):
    source=verified(garden[0],garden[1])
    backend=BlenderSceneAdapter()
    dest=tmp_path/'delivery'
    result=backend.export(source,dest,cfg)
    assert result['metrics']['meshes']>10 and result['metrics']['cameras']>=2
    assert read(dest/'create.json')==read(dest/'reopen.json')
    assert backend.export(source,dest,cfg)==result
    (dest/'preview.png').write_bytes(b'changed')
    with pytest.raises(Failure,match='preview.png'):
        backend.export(source,dest,cfg)
