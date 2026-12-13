import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from coworld.capture import Capture, video_probe
from coworld.contracts import CameraSpec, CaptureManifest
from coworld.workspace import read, verified, write


def test_aligned_capture(tmp_path, garden, cfg):
    r, s, c = garden
    CaptureManifest.model_validate(read(c / "manifest.json"))
    assert (
        video_probe(c / "structure.mp4", cfg["solar_profile"])["nb_read_frames"]
        == "158"
    )
    frames = read(c / "frames.json")
    assert all(
        f["index"] == i and CameraSpec.model_validate(f["camera"]).t_sec == i / 24
        for i, f in enumerate(frames)
    )
    assert (c / "first.png").read_bytes() == (c / "rgb-000.png").read_bytes()
    p = {"frames": 3, "width": 320, "height": 192, "fps": 24}
    for n in ("a", "b"):
        Capture(cfg).export(verified(r, s), tmp_path / n, s["revision"], p, "bridge")
    a, b = tmp_path / "a", tmp_path / "b"
    assert (a / "instance-000.png").read_bytes() == (
        b / "instance-000.png"
    ).read_bytes()
    depths = np.asarray(Image.open(a / "depth-000.png"))
    assert depths.dtype == np.uint16
    reg = next(
        o for o in read(a / "registry.json")["registry"] if o["object_id"] == "bridge"
    )
    mask = np.asarray(Image.open(a / "instance-000.png"))[:, :, 0] == reg["instance_id"]
    assert mask.sum() > 100
    assert np.all(depths[mask] > 0)
    frame = read(a / "frames.json")[0]["camera"]
    proj = np.array(frame["projection_matrix"]).reshape(4, 4).T
    view = np.linalg.inv(np.array(frame["world_from_camera"]).reshape(4, 4).T)
    mn, mx = np.array(reg["world_aabb_m"])
    corners = np.array(
        [
            [x, y, z, 1]
            for x in [mn[0], mx[0]]
            for y in [mn[1], mx[1]]
            for z in [mn[2], mx[2]]
        ]
    )
    camera = (view @ corners.T).T
    clip = (proj @ camera.T).T
    uv = clip[:, :2] / clip[:, 3:4]
    x = (uv[:, 0] + 1) * 160
    y = (1 - uv[:, 1]) * 96
    ys, xs = np.where(mask)
    assert xs.min() >= x.min() - 1 and xs.max() <= x.max() + 1
    assert ys.min() >= y.min() - 1 and ys.max() <= y.max() + 1
    assert depths[mask].min() / 1000 >= (-camera[:, 2]).min() - 0.002


def test_fixed_depth_and_left_right(tmp_path, cfg):
    import shutil

    w = tmp_path / "projection"
    (w / "src").mkdir(parents=True)
    shutil.copyfile("tests/fixtures/media/projection.js", w / "src/scene.js")
    plan = {"width": 320, "height": 180, "fps": 24, "frames": 3}
    d = tmp_path / "projection-pass"
    Capture(cfg).export(w, d, "projection-fixture", plan, "left")
    im = np.asarray(Image.open(d / "instance-000.png"))
    depth = np.asarray(Image.open(d / "depth-000.png"))
    assert int(im[90, 129, 0]) == 1 and int(im[90, 191, 0]) == 2
    assert abs(int(depth[90, 129]) - 5000) <= 2
    assert int(depth[0, 0]) == 0


def test_survey_keeps_scene_identity_outside_zones(tmp_path, cfg, monkeypatch, capfd):
    workspace = tmp_path / "town"
    (workspace / "src").mkdir(parents=True)
    entry = workspace / "src/scene.js"
    fixture = Path("tests/fixtures/media/projection.js").read_text()
    source = fixture.replace("const zone=", """
      scene.userData.coworldId = 'last-light';
      scene.userData.editPaths = ['src/scene.js'];
      const zone=""").replace("mesh.name=id;", "mesh.name=id; mesh.userData.editPaths=['src/quay.js'];")
    entry.write_text(source)
    profile = dict(mode="survey", width=320, height=180, fps=24, frames=2)
    monkeypatch.setenv("C3D_RUNTIME_JS", str((Path(cfg["verse"]) / "harness/runtime_js").resolve()))
    capture = Capture({**cfg, "verse": str(tmp_path / "unused")})
    output = tmp_path / "survey"
    capture.export(workspace, output, "town", profile)
    data = read(output / "registry.json")
    assert data["environment"]["scene_id"] == "last-light"
    assert data["target"] == "left"
    assert [(row["object_id"], row["zone_id"], row["parent_id"]) for row in data["registry"]] == [
        ("left", "Calibration", None), ("right", "Calibration", None)
    ]
    assert entry.read_text() == source
    for label, broken, reason in [
        ("duplicate", source.replace("'last-light'", "'left'"), "duplicate object ID left"),
        ("orphan", source.replace("zone.add(mesh)", "scene.add(mesh)"), "missing zone left"),
    ]:
        entry.write_text(broken)
        with pytest.raises(subprocess.CalledProcessError):
            capture.export(workspace, tmp_path / label, label, profile)
        assert reason in capfd.readouterr().err


def test_survey_uses_authored_views_and_whole_scene_coverage(tmp_path, cfg):
    import shutil

    ws = tmp_path / "projection"
    (ws / "src").mkdir(parents=True)
    shutil.copyfile("tests/fixtures/media/projection.js", ws / "src/scene.js")
    profile = {"width": 320, "height": 180, "fps": 24, "frames": 3,
               "mode": "survey", "measure_mesh_shape": True}
    out = tmp_path / "survey"
    result = Capture(cfg).export(ws, out, "projection-fixture", profile, "left")
    manifest = CaptureManifest.model_validate(result)
    assert manifest.tool_versions["capture_mode"] == "authored_survey"
    assert {f["camera"]["camera_id"] for f in read(out / "frames.json")} == {"front"}
    ids = np.asarray(Image.open(out / "instance-000.png"))
    assert manifest.coverage[0]["pixels"] == int(
        np.any(ids[:, :, :3] != 0, axis=2).sum()
    )

    before = read(out / "registry.json")
    entry = ws / "src/scene.js"
    source = entry.read_text()
    entry.write_text(source.replace('color:0xffffff', 'color:0xff0000'))
    changed = tmp_path / "appearance"
    Capture(cfg).export(ws, changed, "appearance-fixture", profile, "left")
    after = read(changed / "registry.json")
    assert before["mesh_shape"] == after["mesh_shape"]
    assert before["registry"][0]["material_sha256"] != after["registry"][0]["material_sha256"]

    entry.write_text(source.replace('BoxGeometry(1,1,1)', 'BoxGeometry(1,2,1)'))
    reshaped = tmp_path / "geometry"
    Capture(cfg).export(ws, reshaped, "geometry-fixture", profile, "left")
    assert read(reshaped / "registry.json")["mesh_shape"]["left"] != before["mesh_shape"]["left"]


@pytest.mark.parametrize("discover", [False, True])
def test_trajectory_records_native_descriptor_and_object_motion(tmp_path, cfg, discover):
    workspace = tmp_path / 'workspace'
    (workspace / 'src').mkdir(parents=True)
    (workspace / 'src/scene.js').write_text('''
export function createScene({THREE}) {
  const scene = new THREE.Scene();
  const camera = {name: 'crane', position: [0, 2, 6], lookAt: [0, 0, 0], fov: 50};
  const boat = new THREE.Mesh(new THREE.BoxGeometry(1, 0.3, 0.5), new THREE.MeshBasicMaterial());
  boat.name = 'test_boat';
  scene.add(boat);
  if (__DISCOVER__) {
    const bridge = new THREE.Group();
    bridge.name = 'arched_bridge';
    bridge.position.y = -3;
    for (let i = 0; i < 26; i++) {
      const part = new THREE.Mesh(new THREE.BoxGeometry(1, 0.2, 0.2), new THREE.MeshBasicMaterial());
      part.name = 'a_bridge_stone_' + i;
      bridge.add(part);
    }
    scene.add(bridge);
    const moored = boat.clone();
    moored.position.set(0, 0, -2);
    scene.add(moored);
  }
  return {scene, cameras: [camera], update(t) {
    camera.position[1] = 2 + t;
    boat.position.x = -2 + 4*t;
  }};
}
'''.replace('__DISCOVER__', str(discover).lower()))
    probe = tmp_path / 'request.json'
    out = tmp_path / 'observations'
    request = {'camera_name': 'crane', 'duration_s': 1, 'fps': 4}
    request.update({'discover_canal': True} if discover else {'track_names': ['test_boat', 'missing']})
    write(probe, request)
    subprocess.run(['node', 'runtime/capture/trajectory.mjs', workspace,
        (Path(cfg['verse']) / 'harness/runtime_js').resolve(), out, probe], check=True, timeout=60)
    result = read(out / 'trajectory.json')
    assert result['samples'] == 5 and result['net_elevation_gain_m'] == 1
    expected_names = ['test_boat [1]', 'test_boat [2]', 'arched_bridge'] if discover else ['test_boat', 'missing']
    assert result['tracked_objects'] == [
        {'name': name, 'matched_nodes': int(name != 'missing')} for name in expected_names
    ]
    assert [result['object_tracks'][i]['subjects'][expected_names[0]]['position_m'][0] for i in (0, 4)] == [-2, 2]
