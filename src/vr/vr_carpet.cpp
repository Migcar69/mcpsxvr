// The magic carpet under the player's feet (not in the original game): a Persian rug drawn on the real floor of the
// play space, lined up with the carpet's heading. Its pattern is generated here (borders, a central medallion,
// corner pieces, scattered motifs, the weave), the cloth ripples (more when flying fast), the fringes sway and it
// banks a little in turns (the world itself never rolls).
#include <cstdio>
#include "vr_carpet.h"

#include <d3dcompiler.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "../core/psx.h"

namespace vrcarpet {

namespace {

struct V {
    float p[3], n[3], uv[2];
    float kind;  // 0 rug, 1 fringe
};

struct CB {
    Mat4 vp;
    uint32_t srgb, pad[3];
};

ID3D11Device *dev;
ID3D11DeviceContext *ctx;
ID3D11VertexShader *vs;
ID3D11PixelShader *ps;
ID3D11InputLayout *layout;
ID3D11Buffer *cbuf, *vbuf, *ibuf;
ID3D11ShaderResourceView *tex;
ID3D11SamplerState *sampler;
ID3D11RasterizerState *raster;
ID3D11DepthStencilState *ds;
ID3D11BlendState *bs;
bool ok = false;

constexpr float W = 1.4f, L = 2.1f;   // metres: across, along the heading
constexpr int NX = 22, NZ = 34;       // cloth grid
constexpr int FRINGES = 36;           // per end
constexpr float FRINGE_L = 0.09f;
std::vector<V> verts;
std::vector<uint32_t> idx;

const char *src = R"(
cbuffer C : register(b0) { row_major float4x4 vp; uint srgb; uint3 pad; };
Texture2D rug : register(t0);
SamplerState smp : register(s0);
struct VI { float3 p : POSITION; float3 n : NORMAL; float2 uv : TEXCOORD0; float kind : TEXCOORD1; };
struct VO { float4 p : SV_Position; float3 n : NORMAL; float2 uv : TEXCOORD0; float kind : TEXCOORD1; };
VO vs_main(VI i) { VO o; o.p = mul(vp, float4(i.p, 1)); o.n = i.n; o.uv = i.uv; o.kind = i.kind; return o; }
float4 ps_main(VO i, bool front : SV_IsFrontFace) : SV_Target {
    float3 c = i.kind > 0.5 ? float3(0.95, 0.8, 0.3) * (0.8 + 0.2 * frac(i.uv.x * 7.31)) : rug.Sample(smp, i.uv).rgb;
    bool top = front || i.kind > 0.5;  // fringes: lit the same from both sides
    float3 n = normalize(top ? i.n : -i.n);
    if (!top) c *= float3(0.55, 0.45, 0.4);  // the back of the weave
    float3 sun = normalize(float3(0.35, 0.85, 0.4));
    float d = dot(n, sun);
    float wrap = saturate((d + 0.35) / 1.35);
    float sky = 0.5 + 0.5 * n.y;
    float3 light = float3(1.0, 0.95, 0.86) * wrap * 0.8 + lerp(float3(0.2, 0.18, 0.17), float3(0.33, 0.36, 0.45), sky);
    c *= light;
    if (srgb) c = pow(saturate(c), 2.2);
    return float4(c, 1);
}
)";

// ---------------------------------------------------------------- the pattern
struct Rgb {
    float r, g, b;
};
Rgb mix(Rgb a, Rgb b, float t) { return {a.r + (b.r - a.r) * t, a.g + (b.g - a.g) * t, a.b + (b.b - a.b) * t}; }

// The rug of the Magic Carpet box art: a cream border strewn with small red flowers between yellow lines, a rust
// red field speckled with cream, lime green arabesques at the ends and sides, and in the middle a yellow-rimmed oval
// "world": green land with purple seas.
const Rgb EDGE = {0.36f, 0.1f, 0.07f}, YELLOW = {0.92f, 0.8f, 0.25f}, CREAM = {0.9f, 0.84f, 0.7f},
          FLOWER = {0.66f, 0.16f, 0.1f}, RUST = {0.6f, 0.2f, 0.12f}, RUST_D = {0.45f, 0.13f, 0.08f},
          LIME = {0.62f, 0.8f, 0.16f}, LIME_D = {0.42f, 0.6f, 0.1f}, GREEN = {0.25f, 0.52f, 0.14f},
          GREEN_L = {0.45f, 0.7f, 0.2f}, PURPLE = {0.46f, 0.12f, 0.5f}, PURPLE_D = {0.32f, 0.07f, 0.38f};

float hash(int x, int y) {
    uint32_t h = (uint32_t)x * 374761393u + (uint32_t)y * 668265263u;
    h = (h ^ (h >> 13)) * 1274126177u;
    return (h ^ (h >> 16)) / 4294967295.0f;
}
// smooth value noise and a few octaves of it
float vnoise(float x, float y) {
    int ix = (int)floorf(x), iy = (int)floorf(y);
    float fx = x - ix, fy = y - iy;
    fx = fx * fx * (3 - 2 * fx), fy = fy * fy * (3 - 2 * fy);
    float a = hash(ix, iy), b = hash(ix + 1, iy), c = hash(ix, iy + 1), d = hash(ix + 1, iy + 1);
    return a + (b - a) * fx + (c - a) * fy + (a - b - c + d) * fx * fy;
}
float fbm(float x, float y) { return 0.5f * vnoise(x, y) + 0.3f * vnoise(x * 2.1f + 7, y * 2.1f + 3) + 0.2f * vnoise(x * 4.3f + 1, y * 4.3f + 9); }

// lime arabesque: a leaf-shaped palmette with two curling stems, centred at (cx, cz), facing +z (flip < 0: -z)
bool arabesque(float x, float z, float cx, float cz, float flip, float scale) {
    float lx = (x - cx) / scale, lz = (z - cz) / scale * flip;
    // the leaf: a pointed ellipse
    float leaf = (lx * lx) / (0.07f * 0.07f) + (lz - 0.02f) * (lz - 0.02f) / (0.16f * 0.16f);
    if (leaf < 1 && lz > -0.12f) return true;
    // two curling stems out to the sides: arcs of rings
    for (int sgn = -1; sgn <= 1; sgn += 2) {
        float ax = lx - sgn * 0.17f, az = lz + 0.06f;
        float r = sqrtf(ax * ax + az * az);
        float ang = atan2f(az, ax * sgn);
        if (fabsf(r - 0.1f) < 0.022f && ang > -1.2f && ang < 2.6f) return true;
        // a small leaf at the curl's end
        float ex = ax - sgn * 0.06f, ez = az + 0.09f;
        if (ex * ex / (0.035f * 0.035f) + ez * ez / (0.06f * 0.06f) < 1) return true;
    }
    return false;
}

// colour of the rug at (u, v): u across 0..1, v along 0..1
Rgb pattern(float u, float v) {
    float x = (u - 0.5f) * W, z = (v - 0.5f) * L;
    float ex = W / 2 - fabsf(x), ez = L / 2 - fabsf(z), e = std::min(ex, ez);
    float along = ex < ez ? z : x;
    if (e < 0.012f) return EDGE;
    if (e < 0.02f) return YELLOW;
    if (e < 0.125f) {  // border: small red flowers on cream, with a scatter of red specks
        float across = (e - 0.02f) / 0.105f - 0.5f;
        float t = fmodf(along + 20.0f, 0.07f) / 0.07f - 0.5f;
        float r = sqrtf(t * t + across * across * 0.6f);
        float ang = atan2f(across, t);
        if (r < 0.32f + 0.08f * cosf(ang * 5)) return r < 0.1f ? YELLOW : FLOWER;
        float sp = hash((int)(along * 300 + 9999), (int)(e * 300));
        if (sp > 0.8f) return mix(FLOWER, EDGE, 0.3f);
        return CREAM;
    }
    if (e < 0.133f) return YELLOW;
    // the field
    float fx = x / (W / 2 - 0.135f), fz = z / (L / 2 - 0.135f);  // -1..1 inside the border
    // the central oval "world"
    float ov = sqrtf(fx * fx / (0.62f * 0.62f) + fz * fz / (0.48f * 0.48f));
    if (ov < 1.0f) {
        if (ov > 0.93f) return YELLOW;
        float n = fbm(fx * 6 + 3, fz * 7 + 1);
        float speck = vnoise(fx * 40, fz * 50);
        if (n > 0.5f) return mix(PURPLE, PURPLE_D, speck * 0.6f);
        return mix(GREEN, GREEN_L, speck);
    }
    // lime arabesques: big ones at the two ends, smaller ones on the long sides
    if (arabesque(x, z, 0, -0.64f, 1, 1.25f) || arabesque(x, z, 0, 0.64f, -1, 1.25f) ||
        arabesque(z, x, 0, -0.43f, 1, 0.75f) || arabesque(z, x, 0, 0.43f, -1, 0.75f)) {
        return mix(LIME, LIME_D, vnoise(x * 60, z * 60) * 0.7f);
    }
    // rust red speckled with cream, like the box art's weave
    float sp = vnoise(x * 70, z * 70), sp2 = hash((int)(x * 260 + 999), (int)(z * 260 + 999));
    if (sp2 > 0.82f) return mix(CREAM, RUST, 0.25f);
    return mix(RUST, RUST_D, sp * 0.8f);
}

ID3D11ShaderResourceView *make_texture() {
    const int TW = 512, TH = 768;
    std::vector<uint8_t> px((size_t)TW * TH * 4);
    for (int y = 0; y < TH; y++)
        for (int x = 0; x < TW; x++) {
            // 2x2 supersampling for clean edges
            Rgb c = {0, 0, 0};
            for (int s = 0; s < 4; s++) {
                Rgb p = pattern((x + 0.25f + 0.5f * (s & 1)) / TW, (y + 0.25f + 0.5f * (s >> 1)) / TH);
                c.r += p.r / 4; c.g += p.g / 4; c.b += p.b / 4;
            }
            // the weave: knots in rows, a little irregular
            float knot = 0.88f + 0.12f * (((x / 2 + y / 2) & 1) ? 1.0f : 0.6f) + (hash(x, y) - 0.5f) * 0.08f;
            float wear = 0.95f + 0.05f * sinf(x * 0.05f) * sinf(y * 0.031f);
            uint8_t *o = &px[((size_t)y * TW + x) * 4];
            o[0] = (uint8_t)std::min(255.0f, c.r * knot * wear * 255);
            o[1] = (uint8_t)std::min(255.0f, c.g * knot * wear * 255);
            o[2] = (uint8_t)std::min(255.0f, c.b * knot * wear * 255);
            o[3] = 255;
        }
    if (const char *dump = getenv("CARPET_DUMP")) {  // development: the texture as a raw RGBA file (512 x 768)
        if (FILE *f = fopen(dump, "wb")) { fwrite(px.data(), 1, px.size(), f); fclose(f); }
    }
    D3D11_TEXTURE2D_DESC td = {};
    td.Width = TW;
    td.Height = TH;
    td.MipLevels = 0;
    td.ArraySize = 1;
    td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    td.SampleDesc.Count = 1;
    td.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET;
    td.MiscFlags = D3D11_RESOURCE_MISC_GENERATE_MIPS;
    ID3D11Texture2D *t = nullptr;
    ID3D11ShaderResourceView *srv = nullptr;
    if (FAILED(dev->CreateTexture2D(&td, nullptr, &t))) return nullptr;
    ctx->UpdateSubresource(t, 0, nullptr, px.data(), TW * 4, 0);
    dev->CreateShaderResourceView(t, nullptr, &srv);
    if (srv) ctx->GenerateMips(srv);
    t->Release();
    return srv;
}

// ---------------------------------------------------------------- the cloth
// height of the cloth at (x across, z along; metres from the centre) at wave time t (the caller sets its pace: the
// user's speed from the tuning session). The waves are the same at rest and in flight; 'wind' is no longer used here.
float g_wave_amp = 0.0614f;  // metres at the edges (tuning session)
float ripple(float x, float z, float t, float wind) {
    (void)wind;
    float edge = std::max(fabsf(x) / (W / 2), fabsf(z) / (L / 2));  // 0 middle .. 1 edge
    float amp = g_wave_amp * (0.3f + 0.7f * edge * edge);
    return amp * (sinf(z * 4.5f - t * 0.433f) * 0.7f + sinf(x * 6.0f + t * 0.333f) * 0.3f);
}

// The fringes' swing, in the rug's own frame (x across to the right, z along, +z = back), metres at the tip: a damped
// spring pulled by the air (against the rug's motion) and the turns (outwards), so they lag and overshoot like strands.
float fr_off[2] = {0, 0}, fr_vel[2] = {0, 0};

void build(float t, float wind) {
    verts.clear();
    idx.clear();
    // rug top surface (both faces are drawn: the shader darkens the back)
    for (int j = 0; j <= NZ; j++)
        for (int i = 0; i <= NX; i++) {
            float u = (float)i / NX, v = (float)j / NZ, x = (u - 0.5f) * W, z = (v - 0.5f) * L;
            float y = ripple(x, z, t, wind), e = 0.01f;
            float dx = (ripple(x + e, z, t, wind) - ripple(x - e, z, t, wind)) / (2 * e);
            float dz = (ripple(x, z + e, t, wind) - ripple(x, z - e, t, wind)) / (2 * e);
            float n[3] = {-dx, 1, -dz}, l = sqrtf(n[0] * n[0] + 1 + n[2] * n[2]);
            verts.push_back({{x, y, z}, {n[0] / l, n[1] / l, n[2] / l}, {u, v}, 0});
        }
    for (int j = 0; j < NZ; j++)
        for (int i = 0; i < NX; i++) {
            uint32_t a = j * (NX + 1) + i, b = a + 1, c = a + NX + 1, d = c + 1;
            idx.insert(idx.end(), {a, b, c, b, d, c});  // clockwise seen from above (the top face)
        }
    // fringes: thin strands off both short ends, swinging a little
    for (int end = 0; end < 2; end++) {
        float z0 = end ? L / 2 : -L / 2, dir = end ? 1.0f : -1.0f;
        for (int k = 0; k < FRINGES; k++) {
            float x = ((k + 0.5f) / FRINGES - 0.5f) * (W - 0.04f);
            float y0 = ripple(x, z0, t, wind);
            float sway = sinf(t * (2.5f + 3 * wind) + k * 0.9f + end * 2) * (0.15f + 0.4f * wind);
            // each strand a little different (length, how much the air moves it)
            float var = 0.8f + 0.4f * sinf(k * 12.9898f + end * 78.233f) * 0.5f + 0.2f;
            float len = FRINGE_L * (0.9f + 0.2f * sinf(k * 4.1f + end));
            // direction: outwards, swung by the air / inertia, a little droop; then the strand keeps its length
            float ox = sinf(sway) * 0.2f + fr_off[0] / len * var, oz = dir + fr_off[1] / len * var;
            float oy = -0.15f;
            float ol = sqrtf(ox * ox + oz * oz + oy * oy);
            ox /= ol, oz /= ol, oy /= ol;
            float tipx = x + ox * len, tipz = z0 + oz * len, tipy = y0 + oy * len + (0.02f * wind) * sinf(t * 4 + k);
            if (oz * dir < 0) tipy = std::max(tipy, ripple(tipx, tipz, t, wind) + 0.004f);  // folded back over the rug
            uint32_t base = (uint32_t)verts.size();
            const float hw = 0.006f;
            float uu = (float)k / FRINGES;
            verts.push_back({{x - hw, y0, z0}, {0, 1, 0}, {uu, 0}, 1});
            verts.push_back({{x + hw, y0, z0}, {0, 1, 0}, {uu + 0.1f, 0}, 1});
            verts.push_back({{tipx - hw * 0.6f, tipy, tipz}, {0, 1, 0}, {uu, 1}, 1});
            verts.push_back({{tipx + hw * 0.6f, tipy, tipz}, {0, 1, 0}, {uu + 0.1f, 1}, 1});
            idx.insert(idx.end(), {base, base + 2, base + 1, base + 1, base + 2, base + 3});
        }
    }
}

}  // namespace

void set_wave_amp(float metres) { g_wave_amp = metres; }

bool init(ID3D11Device *d, ID3D11DeviceContext *c) {
    dev = d;
    ctx = c;
    ID3DBlob *vsb = nullptr, *psb = nullptr, *err = nullptr;
    if (FAILED(D3DCompile(src, strlen(src), "carpet", nullptr, nullptr, "vs_main", "vs_5_0", 0, 0, &vsb, &err)) ||
        FAILED(D3DCompile(src, strlen(src), "carpet", nullptr, nullptr, "ps_main", "ps_5_0", 0, 0, &psb, &err))) {
        if (err) psx::logf("carpet shader: %s", (const char *)err->GetBufferPointer());
        return false;
    }
    dev->CreateVertexShader(vsb->GetBufferPointer(), vsb->GetBufferSize(), nullptr, &vs);
    dev->CreatePixelShader(psb->GetBufferPointer(), psb->GetBufferSize(), nullptr, &ps);
    D3D11_INPUT_ELEMENT_DESC el[] = {
        {"POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT, 0, 0, D3D11_INPUT_PER_VERTEX_DATA, 0},
        {"NORMAL", 0, DXGI_FORMAT_R32G32B32_FLOAT, 0, 12, D3D11_INPUT_PER_VERTEX_DATA, 0},
        {"TEXCOORD", 0, DXGI_FORMAT_R32G32_FLOAT, 0, 24, D3D11_INPUT_PER_VERTEX_DATA, 0},
        {"TEXCOORD", 1, DXGI_FORMAT_R32_FLOAT, 0, 32, D3D11_INPUT_PER_VERTEX_DATA, 0},
    };
    dev->CreateInputLayout(el, 4, vsb->GetBufferPointer(), vsb->GetBufferSize(), &layout);
    D3D11_BUFFER_DESC bd = {};
    bd.ByteWidth = sizeof(CB);
    bd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    dev->CreateBuffer(&bd, nullptr, &cbuf);
    build(0, 0);
    D3D11_BUFFER_DESC vb = {};
    vb.ByteWidth = (UINT)(verts.size() * sizeof(V));
    vb.Usage = D3D11_USAGE_DYNAMIC;
    vb.BindFlags = D3D11_BIND_VERTEX_BUFFER;
    vb.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    dev->CreateBuffer(&vb, nullptr, &vbuf);
    D3D11_BUFFER_DESC ib = {};
    ib.ByteWidth = (UINT)(idx.size() * 4);
    ib.Usage = D3D11_USAGE_IMMUTABLE;
    ib.BindFlags = D3D11_BIND_INDEX_BUFFER;
    D3D11_SUBRESOURCE_DATA sd = {idx.data()};
    dev->CreateBuffer(&ib, &sd, &ibuf);
    tex = make_texture();
    D3D11_SAMPLER_DESC smd = {};
    smd.Filter = D3D11_FILTER_ANISOTROPIC;
    smd.MaxAnisotropy = 8;
    smd.AddressU = smd.AddressV = smd.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
    smd.MaxLOD = D3D11_FLOAT32_MAX;
    dev->CreateSamplerState(&smd, &sampler);
    D3D11_RASTERIZER_DESC rd = {};
    rd.FillMode = D3D11_FILL_SOLID;
    rd.CullMode = D3D11_CULL_NONE;  // both faces: the rug's back shows when it lifts
    rd.DepthClipEnable = TRUE;
    dev->CreateRasterizerState(&rd, &raster);
    D3D11_DEPTH_STENCIL_DESC dd = {};
    dd.DepthEnable = TRUE;
    dd.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ALL;
    dd.DepthFunc = D3D11_COMPARISON_LESS_EQUAL;
    dev->CreateDepthStencilState(&dd, &ds);
    D3D11_BLEND_DESC bld = {};
    bld.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL;
    dev->CreateBlendState(&bld, &bs);
    ok = vbuf && ibuf && tex;
    return ok;
}

void update(float time_s, float wind, float vel_x, float vel_z, float turn_out, float dt) {
    if (!ok) return;
    // the strands' target: blown against the motion (m/s -> m at the tip), outwards in turns; spring + damping
    if (dt > 0) {
        float tx = -vel_x * 0.012f + turn_out * 0.01f, tz = -vel_z * 0.008f;
        float m = sqrtf(tx * tx + tz * tz), lim = FRINGE_L * 1.3f;
        if (m > lim) tx *= lim / m, tz *= lim / m;
        const float kp = 55.0f, kd = 7.0f;
        float steps = std::min(8.0f, ceilf(dt / 0.004f));
        float h = dt / steps;
        for (int s = 0; s < (int)steps; s++) {
            float t2[2] = {tx, tz};
            for (int i = 0; i < 2; i++) {
                fr_vel[i] += (-(fr_off[i] - t2[i]) * kp - fr_vel[i] * kd) * h;
                fr_off[i] += fr_vel[i] * h;
            }
        }
    }
    build(time_s, std::min(1.0f, std::max(0.0f, wind)));
    D3D11_MAPPED_SUBRESOURCE ms;
    if (FAILED(ctx->Map(vbuf, 0, D3D11_MAP_WRITE_DISCARD, 0, &ms))) return;
    memcpy(ms.pData, verts.data(), verts.size() * sizeof(V));
    ctx->Unmap(vbuf, 0);
}

void draw(const Mat4 &view_proj, const Mat4 &pose, bool srgb) {
    if (!ok) return;
    CB cb = {mat_mul(view_proj, pose), srgb ? 1u : 0u, {0, 0, 0}};
    ctx->UpdateSubresource(cbuf, 0, nullptr, &cb, 0, 0);
    UINT stride = sizeof(V), off = 0;
    ctx->IASetVertexBuffers(0, 1, &vbuf, &stride, &off);
    ctx->IASetIndexBuffer(ibuf, DXGI_FORMAT_R32_UINT, 0);
    ctx->IASetInputLayout(layout);
    ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    ctx->VSSetShader(vs, nullptr, 0);
    ctx->VSSetConstantBuffers(0, 1, &cbuf);
    ctx->PSSetShader(ps, nullptr, 0);
    ctx->PSSetConstantBuffers(0, 1, &cbuf);
    ctx->PSSetShaderResources(0, 1, &tex);
    ctx->PSSetSamplers(0, 1, &sampler);
    ctx->RSSetState(raster);
    ctx->OMSetBlendState(bs, nullptr, 0xffffffff);
    ctx->OMSetDepthStencilState(ds, 0);
    ctx->DrawIndexed((UINT)idx.size(), 0, 0);
}

}  // namespace vrcarpet
