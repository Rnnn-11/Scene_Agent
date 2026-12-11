"""Start the bundled Blender MCP addon in a live Blender 4.5 LTS session (macOS & Linux)."""
import importlib.util
import os
import sys

import bpy

if bpy.app.version[:2] < (4, 5):
    raise RuntimeError(f"XM-World clay-blender-mcp requires Blender 4.5+, got {bpy.app.version}")

os.environ["BLENDERMCP_NO_UPDATE_CHECK"] = "1"
os.environ["BLENDER_MCP_DISABLE_TELEMETRY"] = "1"

addon_path = os.environ.get("BLENDER_MCP_ADDON_PATH", "")
if not addon_path or not os.path.isfile(addon_path):
    raise RuntimeError(f"BLENDER_MCP_ADDON_PATH not found: {addon_path!r}")

spec = importlib.util.spec_from_file_location("blendermcp", addon_path)
addon = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = addon
spec.loader.exec_module(addon)
addon.register()

scene = bpy.context.scene
scene.blendermcp_port = int(os.environ["BLENDER_PORT"])
if hasattr(scene, "blendermcp_auto_start_server"):
    scene.blendermcp_auto_start_server = True
if hasattr(scene, "blendermcp_use_polyhaven"):
    scene.blendermcp_use_polyhaven = False
if hasattr(scene, "blendermcp_use_sketchfab"):
    scene.blendermcp_use_sketchfab = False
if hasattr(scene, "blendermcp_use_hyper3d"):
    scene.blendermcp_use_hyper3d = False
if hasattr(scene, "blendermcp_use_hunyuan3d"):
    scene.blendermcp_use_hunyuan3d = False


def _ensure_server_started():
    try:
        if not getattr(bpy.context.scene, "blendermcp_server_running", False):
            bpy.ops.blendermcp.start_server()
            print(f"XM-World clay-blender-mcp server started on port {os.environ['BLENDER_PORT']}", flush=True)
    except Exception as exc:
        print(f"XM-World clay-blender-mcp auto-start note: {exc}", flush=True)
    return None


bpy.app.timers.register(_ensure_server_started, first_interval=0.2)
print("XM-World clay-blender-mcp addon registered", flush=True)
