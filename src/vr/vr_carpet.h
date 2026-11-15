// The magic carpet under the player's feet (see vr_carpet.cpp).
#pragma once
#include <d3d11.h>

#include "xmath.h"

namespace vrcarpet {

bool init(ID3D11Device *dev, ID3D11DeviceContext *ctx);
// Animate the cloth: time in seconds, wind 0..1 (flight speed); the rug's velocity in its own frame (m/s, x right,
// z back: forward flight is negative z) and the turn's outward pull (m/s^2 / 10-ish, positive = to the right) for the
// fringes; dt = seconds since the last call. Once per displayed frame, before draw.
void update(float time_s, float wind, float vel_x, float vel_z, float turn_out, float dt);
// Draw with 'pose' placing the rug (LOCAL): centre on the floor, -Z = the carpet's forward.
void draw(const Mat4 &view_proj, const Mat4 &pose, bool srgb);
// Height of the waves at the rug's edges, metres (a third of it in the middle).
void set_wave_amp(float metres);

}  // namespace vrcarpet
