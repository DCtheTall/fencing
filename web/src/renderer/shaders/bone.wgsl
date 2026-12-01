struct CameraUniform {
    view_proj: mat4x4<f32>,
};

struct BoneInstance {
    start: vec3<f32>,
    radius: f32,
    end: vec3<f32>,
    style: f32,
};

@group(0) @binding(0) var<uniform> camera: CameraUniform;
@group(0) @binding(1) var<storage, read> bones: array<BoneInstance>;

struct VertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) color: vec4<f32>,
};

fn bone_world_pos(local_pos: vec3<f32>, bone: BoneInstance, radius_scale: f32) -> vec3<f32> {
    let axis = bone.end - bone.start;
    let len = max(length(axis), 1e-5);
    let up = axis / len;
    let ref_vec = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(up.y) > 0.92);
    let right = normalize(cross(up, ref_vec));
    let forward = cross(right, up);
    let r = bone.radius * radius_scale;
    return bone.start
        + right * (local_pos.x * r)
        + forward * (local_pos.z * r)
        + up * (local_pos.y * len);
}

fn style_color(style: f32) -> vec4<f32> {
    let is_p2 = style >= 5.0;
    let part = select(style, style - 10.0, is_p2);

    if (!is_p2) {
        // Player 1: cool ice/cyan palette
        if (part < 0.5) {
            return vec4<f32>(0.52, 0.84, 0.98, 1.0); // body
        } else if (part < 1.5) {
            return vec4<f32>(0.18, 0.98, 0.86, 1.0); // sword arm
        } else if (part < 2.5) {
            return vec4<f32>(0.98, 0.98, 0.88, 1.0); // blade & bell guard
        } else {
            return vec4<f32>(0.98, 0.82, 0.25, 1.0); // CoM plumb line
        }
    } else {
        // Player 2: warm coral/amber palette
        if (part < 0.5) {
            return vec4<f32>(0.96, 0.58, 0.44, 1.0); // body
        } else if (part < 1.5) {
            return vec4<f32>(1.0, 0.78, 0.26, 1.0); // sword arm
        } else if (part < 2.5) {
            return vec4<f32>(1.0, 0.95, 0.82, 1.0); // blade & bell guard
        } else {
            return vec4<f32>(0.98, 0.82, 0.25, 1.0); // CoM plumb line
        }
    }
}

@vertex
fn vs_depth(
    @location(0) local_pos: vec3<f32>,
    @builtin(instance_index) inst: u32,
) -> @builtin(position) vec4<f32> {
    let bone = bones[inst];
    let world = bone_world_pos(local_pos, bone, 0.92);
    return camera.view_proj * vec4<f32>(world, 1.0);
}

@fragment
fn fs_depth() -> @location(0) vec4<f32> {
    return vec4<f32>(0.055, 0.075, 0.11, 1.0);
}

@vertex
fn vs_wire(
    @location(0) local_pos: vec3<f32>,
    @builtin(instance_index) inst: u32,
) -> VertexOut {
    let bone = bones[inst];
    let world = bone_world_pos(local_pos, bone, 1.0);
    var out: VertexOut;
    out.clip_pos = camera.view_proj * vec4<f32>(world, 1.0);
    out.color = style_color(bone.style);
    return out;
}

@fragment
fn fs_wire(in: VertexOut) -> @location(0) vec4<f32> {
    return in.color;
}
