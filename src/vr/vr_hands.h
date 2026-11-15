// VR hands for Magic Carpet: the wizard's hands follow the controllers (fingers close with grip and trigger), and a
// faint ray from the aiming hand shows where the next spell goes.
#pragma once
#include <d3d11.h>

#include "xmath.h"

namespace vrhands {

struct HandState {
    bool valid = false;
    Mat4 grip;            // controller grip pose (LOCAL)
    Mat4 aim;             // controller aim pose (LOCAL): the spell ray runs along its -Z
    float trigger = 0;    // 0..1 index finger
    float squeeze = 0;    // 0..1 other fingers
    float open = 0;       // 0..1 hand flung open (a spell just left it)
    bool point = false;   // index straight out (touching the spell panel)
    bool pistol = false;  // (the shared hand model can close round a held weapon: never in Magic Carpet)
};
// (Used by the shared hand model for a held weapon; Magic Carpet holds none.)
struct PistolModel {
    int tw, th;
    const unsigned char *rgba;
    int nverts;
    const float *mesh;
    float muzzle_y = 0.066f, muzzle_z = -0.152f;
    int tex_rev = 0;
};
const PistolModel *held_model();      // always nullptr here
Mat4 gun_frame(const HandState &h);   // the hand's grip

bool init(ID3D11Device *dev, ID3D11DeviceContext *ctx);
// Draw both hands into the bound target (depth tested); ray_hand = hand showing the aim ray (-1 none, 2 both).
void draw(const Mat4 &view_proj, const HandState hands[2], int ray_hand, bool srgb);

}  // namespace vrhands
