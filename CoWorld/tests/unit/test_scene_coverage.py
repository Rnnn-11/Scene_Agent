
import pytest
from PIL import Image

from coworld.coverage_repair import Detail, Inspection, weakest
from coworld.region_generation import visual_inputs
from coworld.scene_coverage import inspection_views, measure, write_gallery
from coworld.scene_records import ScenePlan, artifact
from coworld.workspace import Failure, read, write


def layout():
    return ScenePlan(intent_sha256='fixture', regions=[
        dict(id=name, zone=name, center=[x, 0., 0.], extents=[10., 3., 46.],
             editable_paths=[f'src/{name}.js'], neighbors=[], shared_resources=[])
        for name, x in [('A', -6.), ('B', 6.)]], spatial_relations=[], capabilities=[],
        edit_granularity='building', assumptions=[],
        acceptance=[dict(id='test', text='layout', intent_ids=[], method='visual', hard=True)])


def fixture(tmp_path):
    folder = tmp_path / 'before'
    folder.mkdir()
    views = inspection_views(layout())
    frames = []
    for index, v in enumerate(views):
        image = f'{index}.png'
        Image.new('RGB', (32, 32), (1, 1, 0)).save(folder / image)
        frames.append(dict(camera=dict(camera_id=v['name']), passes=dict(rgb=image, instance=image)))
    rows = [dict(zone_id='A', object_id='a', instance_id=1),
            dict(zone_id='A', object_id='child', parent_id='a', instance_id=257),
            dict(zone_id='B', object_id='b', instance_id=2)]
    return measure(layout(), folder, views, dict(registry=rows, frames=frames))


def test_visibility_and_parent_aggregation(tmp_path):
    result = fixture(tmp_path)
    assert result['objects']['a']['views']['overhead'] == 1024
    assert result['objects']['b']['visibility'] == 'unverified'
    assert result['regions']['A']['visibility'] == 'observed'
    assert result['regions']['B']['visibility'] == 'unverified'
    assert len(result['frames']) == 9
    assert inspection_views(layout()) == inspection_views(layout())


def test_gallery_is_offline_and_checks_content(tmp_path):
    report = fixture(tmp_path)
    report['frames'][0]['target'] = '<script>'
    folder = tmp_path / 'before'
    page = write_gallery(folder, report).read_text()
    assert page.count('src="data:image/png;base64,') == len(report['frames'])
    assert '<script>' not in page and '&lt;script&gt;' in page
    assert '证据不足' in page
    (folder / '0.png').write_text('damaged')
    with pytest.raises(Failure):
        write_gallery(folder, report)


@pytest.mark.parametrize('bad', ['unknown_region', 'hidden', 'duplicate', 'changed_image', None])
def test_only_inspected_regions_can_trigger_repairs(tmp_path, monkeypatch, bad):
    result = fixture(tmp_path)
    item = Detail(region='A', quality=30, views=['region-0-outer-a','region-0-outer-b'],
                  defect='plain wall', action='add windows')
    if bad == 'unknown_region':
        item.region = 'B'
    if bad == 'hidden':
        item.views[0] = 'not-supplied'
    if bad == 'duplicate':
        item.views[0] = item.views[1]
    if bad == 'changed_image':
        (tmp_path / 'before/5.png').write_text('changed')
    monkeypatch.setattr('coworld.coverage_repair.review', lambda *args: Inspection(regions=[item]))
    if bad:
        with pytest.raises(Failure):
            weakest(tmp_path, result, layout(), {})
    else:
        assert weakest(tmp_path, result, layout(), {}) == item
        assert read(tmp_path / 'diagnosis.json')['unverified'] == ['B']


def test_input_roles_admission_and_hashes(tmp_path):
    def image(name):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name)
        return artifact(tmp_path, path).model_dump()

    original = image('capture/rgb-001.png')
    write(tmp_path / 'blockout-evidence.json', {'r': {'rgb': [original]}})
    accepted, rejected = [image(f'layout-proposals/video/{name}.png') for name in ('a', 'b')]
    admission = tmp_path / 'layout-proposals/admission.json'
    write(admission, dict(decisions=[dict(admit=True, cue='light', image=accepted),
                                    dict(admit=False, cue='bad geometry', image=rejected)]))
    write(tmp_path / 'checkpoints/prebuild-layout.json',
          [artifact(tmp_path, admission).model_dump(), accepted, rejected])
    inputs = visual_inputs(tmp_path, 'r')
    assert [ref['image'] for ref in inputs] == [original, accepted]
    assert inputs[1]['cue'] == 'light'
    (tmp_path / accepted['path']).write_text('tamper')
    with pytest.raises(Failure):
        visual_inputs(tmp_path, 'r')
