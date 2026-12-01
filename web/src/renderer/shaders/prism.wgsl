struct CameraUniform {
    view_proj: mat4x4<f32>,
};

@group(0) @binding(0) var<uniform> camera: CameraUniform;

struct VertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) color: vec4<f32>,
};

fn torso_color(style: f32) -> vec4<f32> {
    if (style >= 5.0) {
        return vec4<f32>(0.96, 0.58, 0.44, 1.0); // P2 warm coral
    }
    return vec4<f32>(0.52, 0.84, 0.98, 1.0); // P1 cool ice-cyan
}

@vertex
fn vs_depth(@location(0) pos: vec3<f32>) -> @builtin(position) vec4<f32> {
    return camera.view_proj * vec4<f32>(pos, 1.0);
}

@fragment
fn fs_depth() -> @location(0) vec4<f32> {
    return vec4<f32>(0.055, 0.075, 0.11, 1.0);
}

@vertex
fn vs_wire(
    @location(0) pos: vec3<f32>,
    @location(1) style: f32,
) -> VertexOut {
    var out: VertexOut;
    out.clip_pos = camera.view_proj * vec4<f32>(pos, 1.0);
    out.color = torso_color(style);
    return out;
}

@fragment
fn fs_wire(in: VertexOut) -> @location(0) vec4<f32> {
    return in.color;
}
