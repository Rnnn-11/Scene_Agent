from assets.parametric_kit import build_parametric


def build(instance_spec, collection, root_origin):
    proto = {'parametric': {'archetype': 'hip_building', 'primary_color': '#923924'}}
    return build_parametric(instance_spec, proto, collection, root_origin)
