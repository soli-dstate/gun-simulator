"""The GLSL programs of the 3D views. Lengths are millimetres throughout."""

MAX_SMOKE = 4
MAX_FIELD = 2
BORE_POINTS = 24  # temperatures along the gas column (fluid.BORE_GAS_POINTS)
MAX_SHOCK = 4     # projectiles whose Mach cones are drawn
LUT = 1024        # samples of the grid's mm -> cell maps

MESH_VS = """#version 330
layout(location = 0) in vec3 a_position;
layout(location = 1) in vec3 a_normal;
layout(location = 2) in mat4 a_model;
uniform mat4 u_viewProj;
out vec3 v_world;
out vec3 v_normal;
void main() {
  vec4 world = a_model * vec4(a_position, 1.0);
  v_world = world.xyz;
  v_normal = mat3(a_model) * a_normal;  // models are rigid (no scaling)
  gl_Position = u_viewProj * world;
}
"""

MESH_FS = """#version 330
in vec3 v_world;
in vec3 v_normal;
uniform vec3 u_eye;
uniform vec3 u_color;      // linear base colour
uniform float u_metallic;
uniform float u_roughness;
uniform vec4 u_clipPlane;  // discard where dot(xyz, p) + w > 0; all zero disables it
uniform vec3 u_sectionColor;
uniform vec3 u_pointPos;   // point light (muzzle flash): radiance u_pointColor, halved at u_pointRange
uniform vec3 u_pointColor;
uniform float u_pointRange;
uniform vec3 u_emissive;   // light the surface gives off itself (a tracer's flame), linear
out vec4 outColor;

const float PI = 3.14159265;

// Soft studio lighting: dark floor, bright overhead and a horizontal light strip,
// which gives metals something to reflect.
vec3 environment(vec3 d, float blur) {
  float y = d.y;
  vec3 col = mix(vec3(0.05, 0.05, 0.06), vec3(0.55, 0.58, 0.64), smoothstep(-0.3, 0.8, y));
  float sharp = mix(14.0, 2.5, blur);
  col += vec3(1.6) * exp(-sharp * abs(y - 0.35)) * mix(1.0, 0.45, blur);
  col += vec3(0.9, 0.85, 0.8) * pow(max(dot(d, normalize(vec3(-0.5, 0.6, 0.6))), 0.0), mix(60.0, 4.0, blur));
  return col;
}

float distributionGGX(float NdH, float a) {
  float a2 = a * a;
  float d = NdH * NdH * (a2 - 1.0) + 1.0;
  return a2 / (PI * d * d);
}

float geometrySmith(float NdV, float NdL, float rough) {
  float k = (rough + 1.0) * (rough + 1.0) / 8.0;
  return NdV / (NdV * (1.0 - k) + k) * NdL / (NdL * (1.0 - k) + k);
}

void main() {
  if (dot(u_clipPlane.xyz, v_world) + u_clipPlane.w > 0.0) discard;

  if (!gl_FrontFacing) {
    // Inside of a solid seen through the cut: flat section colour.
    outColor = vec4(pow(u_sectionColor, vec3(1.0 / 2.2)), 1.0);
    return;
  }

  vec3 N = normalize(v_normal);
  vec3 V = normalize(u_eye - v_world);
  float NdV = max(dot(N, V), 1e-4);
  vec3 F0 = mix(vec3(0.04), u_color, u_metallic);
  vec3 diffuse = u_color * (1.0 - u_metallic);
  float a = u_roughness * u_roughness;

  vec3 color = vec3(0.0);
  vec3 lightDirs[2] = vec3[2](normalize(vec3(0.4, 0.8, 0.6)), normalize(vec3(-0.7, 0.3, -0.5)));
  vec3 lightCols[2] = vec3[2](vec3(2.6, 2.5, 2.4), vec3(0.7, 0.75, 0.9));
  for (int i = 0; i < 2; i++) {
    vec3 L = lightDirs[i];
    float NdL = max(dot(N, L), 0.0);
    if (NdL <= 0.0) continue;
    vec3 H = normalize(L + V);
    float NdH = max(dot(N, H), 0.0);
    vec3 F = F0 + (1.0 - F0) * pow(1.0 - max(dot(V, H), 0.0), 5.0);
    vec3 spec = distributionGGX(NdH, a) * geometrySmith(NdV, NdL, u_roughness) * F / (4.0 * NdV * NdL + 1e-4);
    color += ((1.0 - F) * diffuse / PI + spec) * lightCols[i] * NdL;
  }
  if (u_pointRange > 0.0) {
    vec3 toLight = u_pointPos - v_world;
    float dist = length(toLight);
    vec3 L = toLight / dist;
    float NdL = max(dot(N, L), 0.0);
    if (NdL > 0.0) {
      vec3 H = normalize(L + V);
      float NdH = max(dot(N, H), 0.0);
      vec3 F = F0 + (1.0 - F0) * pow(1.0 - max(dot(V, H), 0.0), 5.0);
      vec3 spec = distributionGGX(NdH, a) * geometrySmith(NdV, NdL, u_roughness) * F / (4.0 * NdV * NdL + 1e-4);
      float atten = 1.0 / (1.0 + dist * dist / (u_pointRange * u_pointRange));
      color += ((1.0 - F) * diffuse / PI + spec) * u_pointColor * atten * NdL;
    }
  }

  // Image-based part from the procedural environment.
  vec3 Fr = F0 + (max(vec3(1.0 - u_roughness), F0) - F0) * pow(1.0 - NdV, 5.0);
  color += diffuse * environment(N, 1.0) * 0.6;
  color += Fr * environment(reflect(-V, N), u_roughness);
  color += u_emissive;

  color = color * (2.51 * color + 0.03) / (color * (2.43 * color + 0.59) + 0.14);  // ACES fit
  outColor = vec4(pow(clamp(color, 0.0, 1.0), vec3(1.0 / 2.2)), 1.0);
}
"""

# The same light on a surface with pictures: its colour, its roughness (green) and metal (blue), and its relief.
TEXTURED_VS = """#version 330
in vec3 a_position;
in vec3 a_normal;
in vec2 a_uv;
in vec4 a_tangent;
in mat4 a_model;
uniform mat4 u_viewProj;
out vec3 v_world;
out vec3 v_normal;
out vec2 v_uv;
out vec4 v_tangent;
void main() {
  vec4 world = a_model * vec4(a_position, 1.0);
  v_world = world.xyz;
  v_normal = mat3(a_model) * a_normal;
  v_tangent = vec4(mat3(a_model) * a_tangent.xyz, a_tangent.w);
  v_uv = a_uv;
  gl_Position = u_viewProj * world;
}
"""


def _textured(source: str) -> str:
    """MESH_FS, its colour and surface from textures."""
    def swap(old: str, new: str) -> None:
        nonlocal source
        if source.count(old) != 1:
            raise AssertionError(f"MESH_FS has changed: {old!r}")
        source = source.replace(old, new)

    for name in ("color", "metallic", "roughness"):
        source = source.replace(f"u_{name}", f"s_{name}")
    swap("uniform vec3 s_color;", "uniform vec3 u_color;")
    swap("uniform float s_metallic;", "uniform float u_metallic;")
    swap("uniform float s_roughness;", """uniform float u_roughness;
in vec2 v_uv;
in vec4 v_tangent;
uniform sampler2D u_colorMap;
uniform sampler2D u_surfaceMap;
uniform sampler2D u_normalMap;
uniform bool u_cutout;""")
    # A game model's surfaces aren't always closed, so a back face is only a cut one while there's a cut.
    swap("  if (!gl_FrontFacing) {", """  vec4 texel = texture(u_colorMap, v_uv);
  if (u_cutout && texel.a < 0.4) discard;
  vec3 s_color = u_color * pow(texel.rgb, vec3(2.2));
  vec3 surface = texture(u_surfaceMap, v_uv).rgb;
  float s_roughness = clamp(u_roughness * surface.g, 0.06, 1.0);
  float s_metallic = clamp(u_metallic * surface.b, 0.0, 1.0);

  if (!gl_FrontFacing && !u_cutout && u_clipPlane != vec4(0.0)) {""")
    swap("  vec3 N = normalize(v_normal);", """  vec3 N = normalize(v_normal);
  if (!gl_FrontFacing) N = -N;
  if (dot(v_tangent.xyz, v_tangent.xyz) > 0.0) {
    vec3 T = normalize(v_tangent.xyz - N * dot(N, v_tangent.xyz));
    vec3 relief = texture(u_normalMap, v_uv).xyz * 2.0 - 1.0;
    N = normalize(T * relief.x + cross(N, T) * v_tangent.w * relief.y + N * relief.z);
  }""")
    return source


TEXTURED_FS = _textured(MESH_FS)

BACKGROUND_VS = """#version 330
const vec2 P[3] = vec2[3](vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
out vec2 v_uv;
void main() {
  v_uv = P[gl_VertexID] * 0.5 + 0.5;
  gl_Position = vec4(P[gl_VertexID], 0.0, 1.0);
}
"""

BACKGROUND_FS = """#version 330
in vec2 v_uv;
out vec4 outColor;
void main() {
  vec3 lo = vec3(0.035, 0.037, 0.043), hi = vec3(0.16, 0.17, 0.19);
  float g = smoothstep(0.0, 1.0, v_uv.y);
  vec2 d = v_uv - vec2(0.5, 0.55);
  float glow = exp(-6.0 * dot(d, d));
  vec3 c = mix(lo, hi, g * 0.7 + glow * 0.4);
  // A little dither against banding.
  c += (fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453) - 0.5) / 255.0;
  outColor = vec4(c, 1.0);
}
"""

VOLUME_VS = """#version 330
const vec2 P[3] = vec2[3](vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
void main() { gl_Position = vec4(P[gl_VertexID], 0.0, 1.0); }
"""

VOLUME_FS = """#version 330
#define MAX_SMOKE 4
#define MAX_FIELD 2
#define BORE_POINTS 24
#define MAX_SHOCK 4
#define LUT 1024
// Brightness of glowing gas per mm of path and kg/m^3 of propellant gas at 2500 K; smoke's
// extinction per mm and kg/m^3 (some tenths of a percent of the gas is particles and condensate,
// at a few m^2 per gram); glow of the gas in the bore per mm at 2500 K.
const float GLOW = 0.1, SMOKE = 0.012, BORE_GLOW = 0.04;
const float WIEN = 23980.0, T_REF = 2500.0, T_AIR = 288.0;

uniform mat4 u_invViewProj;
uniform vec3 u_eye;
uniform vec2 u_resolution;
uniform sampler2D u_depth;
uniform vec4 u_bound[2];                 // per group: bounding sphere (xyz centre, w radius; 0 = empty)
uniform vec4 u_clipPlane;                // the section cut (applied to the bore gas only)
uniform float u_time;                    // s since the latest exit, animates the turbulence

uniform sampler3D u_field;               // RG: temperature, log density of propellant gas; z = frame
uniform sampler2D u_lut;                 // row 0: x (mm) -> cell, row 1: r (mm) -> cell
uniform vec4 u_fieldGrid;                // x from, x to, r to (mm, from the muzzle face), unused
uniform vec2 u_fieldCells;               // nx, nr
uniform int u_fieldCount;
uniform mat4 u_fieldInv[MAX_FIELD];      // world -> the field's frame (mm, x along the bore from the muzzle face)
uniform vec4 u_fieldA[MAX_FIELD];        // frame (texture z), scale, density factor, temperature factor
uniform vec4 u_fieldB[MAX_FIELD];        // x the field scales about, noise seed, smoke factor, -

uniform int u_smokeCount;
uniform vec3 u_smokeOrigin[MAX_SMOKE];
uniform vec3 u_smokeDir[MAX_SMOKE];
uniform vec4 u_smokeShape[MAX_SMOKE];    // reach along dir, radius, extinction (1/mm), rise (mm)
uniform vec4 u_smokeMisc[MAX_SMOKE];     // age (s), group, seed, trail strength

uniform vec4 u_gas;                      // start x, end x, on (0/1), bore radius
uniform vec2 u_gasCase;                  // case cavity radius, x where the case necks down
uniform float u_boreT[BORE_POINTS];      // K, evenly along the gas column from start to end
uniform mat4 u_gunInv;                   // world -> the rifle's frame (it recoils and pitches); the bore gas lives there

uniform int u_shockCount;                // Mach cones, flying along +x
uniform vec4 u_shockA[MAX_SHOCK];        // nose tip (xyz, world mm), tan of the Mach angle
uniform vec4 u_shockB[MAX_SHOCK];        // projectile length, calibre, length of the cone drawn, strength

uniform vec3 u_lightPos;                 // the flash's light, which lights the smoke
uniform vec3 u_lightColor;
uniform float u_lightRange;
out vec4 outColor;

float hash(vec3 p) {
  p = fract(p * 0.3183099 + 0.1);
  p *= 17.0;
  return fract(p.x * p.y * p.z * (p.x + p.y + p.z));
}

float noise(vec3 x) {
  vec3 i = floor(x), f = fract(x);
  f = f * f * (3.0 - 2.0 * f);
  return mix(mix(mix(hash(i), hash(i + vec3(1, 0, 0)), f.x),
                 mix(hash(i + vec3(0, 1, 0)), hash(i + vec3(1, 1, 0)), f.x), f.y),
             mix(mix(hash(i + vec3(0, 0, 1)), hash(i + vec3(1, 0, 1)), f.x),
                 mix(hash(i + vec3(0, 1, 1)), hash(i + vec3(1, 1, 1)), f.x), f.y), f.z);
}

const mat3 ROT = mat3(0.00, 0.80, 0.60, -0.80, 0.36, -0.48, -0.60, -0.48, 0.64);
float fbm(vec3 p) {
  float v = 0.0, a = 0.5;
  for (int i = 0; i < 4; i++) { v += a * noise(p); p = ROT * p * 2.03; a *= 0.5; }
  return v / 0.9375;
}

// Glow of hot gas relative to gas at T_REF (Wien's law in orange light), and its colour.
float wien(float T) { return exp(-WIEN * (1.0 / max(T, 300.0) - 1.0 / T_REF)); }
vec3 blackbody(float T) {
  vec3 c = mix(vec3(1.0, 0.1, 0.0), vec3(1.0, 0.42, 0.1), smoothstep(900.0, 1600.0, T));
  return mix(c, vec3(1.0, 0.72, 0.45), smoothstep(1600.0, 2900.0, T));
}

// ---- smoke puffs ----
float smokeShape(int i, vec3 p, out vec3 q) {
  vec4 s = u_smokeShape[i];
  q = p - u_smokeOrigin[i];
  q.y -= s.w;
  vec3 d = u_smokeDir[i];
  float along = dot(q, d);
  float rr2 = max(dot(q, q) - along * along, 0.0);
  float c = s.x, R = s.y;
  float ball = exp(-((along - c) * (along - c) + rr2) / (R * R));
  float k = clamp(along / max(c, 1e-3), 0.0, 1.0);
  float tr = R * mix(0.3, 0.8, k);
  float trail = u_smokeMisc[i].w * exp(-rr2 / (tr * tr)) * step(0.0, along) * step(along, c);
  return max(ball, trail);
}

float smokeDensity(int i, vec3 p, bool detail) {
  vec3 q;
  float shape = smokeShape(i, p, q);
  if (shape < 0.03) return 0.0;
  vec4 s = u_smokeShape[i], m = u_smokeMisc[i];
  if (!detail) return shape * s.z;
  // The detail is fixed to the puff's body, which stays put while its source moves.
  float n = fbm((q - u_smokeDir[i] * s.x) / (s.y * 0.42) + vec3(m.z, m.z * 1.7, m.z * 0.3) + vec3(0.0, -m.x * 0.5, m.x * 0.2));
  return clamp(shape * 1.5 - 0.5 + (n - 0.5) * 1.3, 0.0, 1.0) * s.z;
}

// ---- the plume field ----
// Fractional cell coordinate of v (mm) along one axis of the stretched grid.
float cellAt(int row, float v, float lo, float hi) {
  float f = clamp((v - lo) / (hi - lo), 0.0, 1.0) * float(LUT - 1);
  int i = int(f);
  float a = texelFetch(u_lut, ivec2(i, row), 0).r, b = texelFetch(u_lut, ivec2(min(i + 1, LUT - 1), row), 0).r;
  return mix(a, b, f - float(i));
}

// Propellant gas density (kg/m^3) and temperature (K) of field i at world point p.
vec2 fieldAt(int i, vec3 p) {
  vec3 q = (u_fieldInv[i] * vec4(p, 1.0)).xyz;
  vec4 A = u_fieldA[i];
  float o = u_fieldB[i].x;
  float x = o + (q.x - o) / A.y, r = length(q.yz) / A.y;
  if (x <= u_fieldGrid.x || x >= u_fieldGrid.y || r >= u_fieldGrid.z) return vec2(0.0, T_AIR);
  vec2 uv = vec2(cellAt(0, x, u_fieldGrid.x, u_fieldGrid.y), cellAt(1, r, 0.0, u_fieldGrid.z)) / u_fieldCells;
  vec2 c = texture(u_field, vec3(uv, A.x)).rg;
  float rho = c.g > 0.002 ? pow(10.0, 7.0 * c.g - 5.0) * A.z : 0.0;
  return vec2(rho, T_AIR + (250.0 + 3000.0 * c.r - T_AIR) * A.w);
}

// Smoke extinction (1/mm) and glow of the plume at p.
void plumeAt(vec3 p, out float sigma, out vec3 emit, out float shadow) {
  sigma = 0.0; emit = vec3(0.0); shadow = 0.0;
  for (int i = 0; i < MAX_FIELD; i++) {
    if (i >= u_fieldCount) break;
    vec2 f = fieldAt(i, p);
    if (f.x <= 0.0) continue;
    float scale = u_fieldA[i].y;
    // Turbulence the 2D solution can't hold: breaks up the axisymmetry.
    float n = fbm(p / (14.0 * scale) + vec3(u_fieldB[i].y, -u_time * 3.0 / scale, u_time * 1.5 / scale));
    float k = 0.25 + 1.5 * n;
    // Hot gas is clear and bright; the smoke shows as it cools. Water and the products condense
    // only once the gas has mixed with air, so the dense, fresh gas of the jet carries little yet.
    // A flash suppressant's salt adds particles (u_fieldB.z).
    float smoke = SMOKE * u_fieldB[i].z;
    sigma += smoke * f.x / (1.0 + f.x / 0.15) * k * mix(0.15, 1.0, smoothstep(1400.0, 600.0, f.y));
    emit += GLOW * f.x * wien(f.y) * k * blackbody(f.y);
    // Self-shadowing: the smoke above this point, towards the sky.
    vec2 above = fieldAt(i, p + vec3(0.0, 25.0 * scale, 0.0));
    shadow += smoke * above.x * 50.0 * scale;
  }
}

// ---- hot gas in the bore ----
// The part of the ray inside the cylinder r < R about the x axis with xa < x < xb,
// before tMax and behind the section cut: (t in, t out), equal if it misses.
vec4 gClip;                               // the section plane in the rifle's frame

vec2 chord(vec3 ro, vec3 rd, float R, float xa, float xb, float tMax) {
  if (xb <= xa) return vec2(0.0);
  float t0 = 0.0, t1 = tMax;
  float a = dot(rd.yz, rd.yz), b = dot(ro.yz, rd.yz), c = dot(ro.yz, ro.yz) - R * R;
  if (a < 1e-8) {
    if (c > 0.0) return vec2(0.0);
  } else {
    float disc = b * b - a * c;
    if (disc <= 0.0) return vec2(0.0);
    float sq = sqrt(disc);
    t0 = max(t0, (-b - sq) / a);
    t1 = min(t1, (-b + sq) / a);
  }
  if (abs(rd.x) < 1e-8) {
    if (ro.x < xa || ro.x > xb) return vec2(0.0);
  } else {
    float ta = (xa - ro.x) / rd.x, tb = (xb - ro.x) / rd.x;
    t0 = max(t0, min(ta, tb));
    t1 = min(t1, max(ta, tb));
  }
  float nd = dot(gClip.xyz, rd);
  if (abs(nd) > 1e-8) {
    float tc = -(dot(gClip.xyz, ro) + gClip.w) / nd;
    if (nd > 0.0) t1 = min(t1, tc); else t0 = max(t0, tc);
  }
  return t1 > t0 ? vec2(t0, t1) : vec2(0.0);
}

float boreTemperature(float x) {
  float f = clamp((x - u_gas.x) / max(u_gas.y - u_gas.x, 1e-3), 0.0, 1.0) * float(BORE_POINTS) - 0.5;
  int i = clamp(int(floor(f)), 0, BORE_POINTS - 1), j = min(i + 1, BORE_POINTS - 1);
  return mix(u_boreT[i], u_boreT[j], clamp(f - float(i), 0.0, 1.0));
}

// Glow along the ray's chord c through the gas.
vec3 boreChord(vec3 ro, vec3 rd, vec2 c) {
  if (c.y <= c.x) return vec3(0.0);
  vec3 sum = vec3(0.0);
  const int N = 6;
  for (int k = 0; k < N; k++) {
    vec3 pm = ro + rd * mix(c.x, c.y, (float(k) + 0.5) / float(N));
    float T = boreTemperature(pm.x);
    float n = noise(vec3(pm.x * 0.12 - u_time * 6.0, pm.y * 0.3, pm.z * 0.3));
    sum += blackbody(T) * wien(T) * (0.65 + 0.7 * n);
  }
  return sum * BORE_GLOW * (c.y - c.x) / float(N);
}

vec3 gasGlow(vec3 roW, vec3 rdW, float tScene) {
  if (u_gas.z <= 0.0) return vec3(0.0);
  // Rigid transform, so distances along the ray are the same in both frames.
  mat3 Ri = mat3(u_gunInv);
  vec3 ro = Ri * roW + u_gunInv[3].xyz, rd = Ri * rdW;
  vec3 cn = Ri * u_clipPlane.xyz;
  gClip = vec4(cn, u_clipPlane.w - dot(cn, u_gunInv[3].xyz));
  float neck = clamp(u_gasCase.y, u_gas.x, u_gas.y);
  return boreChord(ro, rd, chord(ro, rd, u_gasCase.x, u_gas.x, neck, tScene))
       + boreChord(ro, rd, chord(ro, rd, u_gas.w, neck, u_gas.y, tScene));
}

// ---- Mach cones ----
// How much of a conical shock sheet the ray crosses before tScene: the cone has its apex at apex
// and opens back along -x with tan k, out to len behind the apex. Each crossing counts the more
// the more nearly edge on it is (the ray runs further through the sheet), and less the further
// behind the projectile it is (a shock weakens as r^-3/4 as it spreads).
float shockSheet(vec3 ro, vec3 rd, vec3 apex, float k, float len, float cal, float tScene) {
  vec3 q = ro - apex;
  float k2 = k * k;
  float a = dot(rd.yz, rd.yz) - k2 * rd.x * rd.x;
  float b = dot(q.yz, rd.yz) - k2 * q.x * rd.x;
  float c = dot(q.yz, q.yz) - k2 * q.x * q.x;
  float disc = b * b - a * c;
  if (disc <= 0.0 || abs(a) < 1e-9) return 0.0;
  float sq = sqrt(disc), sum = 0.0;
  for (int s = 0; s < 2; s++) {
    float t = (-b + (s == 0 ? -sq : sq)) / a;
    if (t <= 0.0 || t >= tScene) continue;
    vec3 p = q + rd * t;
    float along = -p.x;
    if (along <= 0.0 || along >= len) continue;
    vec3 n = normalize(vec3(-k2 * p.x, p.y, p.z));
    float edge = 1.0 / max(abs(dot(n, rd)), 0.06);
    sum += edge * pow(1.0 + along / cal, -0.75) * (1.0 - smoothstep(0.5 * len, len, along));
  }
  return sum;
}

// The cones' pale lines (premultiplied colour, alpha).
vec4 shocks(vec3 ro, vec3 rd, float tScene) {
  float sum = 0.0;
  for (int i = 0; i < MAX_SHOCK; i++) {
    if (i >= u_shockCount) break;
    vec4 A = u_shockA[i], B = u_shockB[i];
    // The bow shock stands a little off the nose; the tail shock comes off the base, weaker.
    sum += B.w * shockSheet(ro, rd, A.xyz + vec3(0.1 * B.y, 0.0, 0.0), A.w, B.z, B.y, tScene);
    sum += 0.55 * B.w * shockSheet(ro, rd, A.xyz - vec3(B.x, 0.0, 0.0), A.w, max(B.z - B.x, 0.0), B.y, tScene);
  }
  float alpha = 1.0 - exp(-0.035 * sum);
  return vec4(vec3(0.72, 0.78, 0.86) * alpha, alpha);
}

// Density, emission and lit colour of one sample.
void sampleAt(int group, vec3 p, out float sigma, out vec3 emit, out vec3 lit) {
  sigma = 0.0;
  emit = vec3(0.0);
  float shade = 0.0;
  if (group == 0) {
    float above;
    plumeAt(p, sigma, emit, above);
    shade = sigma * exp(-above);
  }
  for (int i = 0; i < MAX_SMOKE; i++) {
    if (i >= u_smokeCount || int(u_smokeMisc[i].y) != group) continue;
    float s = smokeDensity(i, p, true);
    if (s <= 0.0) continue;
    // Self-shadowing: optical depth towards an overhead light, from the smooth shape.
    float above = smokeDensity(i, p + vec3(0.0, u_smokeShape[i].y * 0.6, 0.0), false);
    shade += s * exp(-above * u_smokeShape[i].y * 0.9);
    sigma += s;
  }
  vec3 ambient = vec3(0.13, 0.135, 0.15), sun = vec3(0.55, 0.54, 0.52);
  float lightness = sigma > 0.0 ? shade / sigma : 0.0;
  float dl = length(p - u_lightPos) / max(u_lightRange, 1.0);
  lit = ambient + sun * lightness + u_lightColor / (1.0 + dl * dl);
}

vec4 march(int group, vec3 ro, vec3 rd, float tScene, float jitter) {
  vec4 b = u_bound[group];
  if (b.w <= 0.0) return vec4(0.0);
  vec3 oc = ro - b.xyz;
  float hb = dot(oc, rd), cc = dot(oc, oc) - b.w * b.w, disc = hb * hb - cc;
  if (disc <= 0.0) return vec4(0.0);
  float sq = sqrt(disc);
  float t0 = max(-hb - sq, 0.0), t1 = min(-hb + sq, tScene);
  if (t1 <= t0) return vec4(0.0);
  const int STEPS = 80;
  float dt = (t1 - t0) / float(STEPS);
  float T = 1.0;
  vec3 col = vec3(0.0);
  for (int k = 0; k < STEPS; k++) {
    vec3 p = ro + rd * (t0 + (float(k) + jitter) * dt);
    float sigma; vec3 emit, lit;
    sampleAt(group, p, sigma, emit, lit);
    float a = 1.0 - exp(-sigma * dt);
    col += T * (emit * dt + lit * a);
    T *= 1.0 - a;
    if (T < 0.01) break;
  }
  return vec4(col, 1.0 - T);
}

void main() {
  vec2 uv = gl_FragCoord.xy / u_resolution;
  vec2 ndc = uv * 2.0 - 1.0;
  vec4 far = u_invViewProj * vec4(ndc, 1.0, 1.0);
  vec3 rd = normalize(far.xyz / far.w - u_eye);
  float depth = texture(u_depth, uv).r;
  float tScene = 1e9;
  if (depth < 1.0) {
    vec4 w = u_invViewProj * vec4(ndc, depth * 2.0 - 1.0, 1.0);
    tScene = length(w.xyz / w.w - u_eye);
  }
  float jitter = hash(vec3(gl_FragCoord.xy, 0.0));
  vec4 a = march(0, u_eye, rd, tScene, jitter);
  vec4 b = march(1, u_eye, rd, tScene, jitter);
  b.rgb += gasGlow(u_eye, rd, tScene) * (1.0 - b.a);
  // Composite the nearer group over the farther one.
  float da = dot(u_bound[0].xyz - u_eye, rd), db = dot(u_bound[1].xyz - u_eye, rd);
  vec4 front = da < db ? a : b, back = da < db ? b : a;
  vec3 col = front.rgb + (1.0 - front.a) * back.rgb;
  float alpha = 1.0 - (1.0 - front.a) * (1.0 - back.a);
  // The Mach cones, in front of the plume and smoke or behind them as the projectile is.
  if (u_shockCount > 0) {
    vec4 sh = shocks(u_eye, rd, tScene);
    float nearest = min(u_bound[0].w > 0.0 ? da : 1e9, u_bound[1].w > 0.0 ? db : 1e9);
    if (dot(u_shockA[0].xyz - u_eye, rd) < nearest) {
      col = sh.rgb + (1.0 - sh.a) * col;
    } else {
      col += (1.0 - alpha) * sh.rgb;
    }
    alpha = 1.0 - (1.0 - alpha) * (1.0 - sh.a);
  }
  if (alpha <= 0.0 && dot(col, col) <= 0.0) discard;
  // Same tone curve as the meshes, then gamma. Colour stays premultiplied by alpha.
  col = col * (2.51 * col + 0.03) / (col * (2.43 * col + 0.59) + 0.14);
  outColor = vec4(pow(clamp(col, 0.0, 1.0), vec3(1.0 / 2.2)), alpha);
}
"""
