// Magic Carpet (PAL, SLES-00211): game-specific hooks for the 3D capture / VR layer.
#pragma once

namespace mc {

// Re-attach recovered 3D positions where the game rewrites projected coordinates with plain arithmetic.
void install_capture_hooks();
extern bool g_view_log;  // log the renderer's camera arguments

// Drawn view: yaw added to the carpet's heading (radians, positive = right), absolute pitch (radians, positive =
// up, clamped to the game's range), roll levelled. Frames built from now on are stamped with it (cam_yaw/pitch).
void set_view(float yaw_right, float pitch_up, bool level_roll = true);
void clear_view();
// Number of 3D frames the game has drawn (advances only while the 3D view is running).
unsigned long long render_count();
// The view the game itself chose for the last drawn frame (before VR replaced it): pitch in radians, positive =
// up (the game aims spells and climbs with it), heading in radians (0..2pi, growing to the right).
float game_pitch_up();
// Spells cast from now on fly towards this direction: yaw relative to the carpet's drawn heading (radians,
// positive = right) and absolute pitch (radians, positive = up). off = the game's own aim (straight ahead).
void set_spell_aim(bool on, float yaw_right = 0, float pitch_up = 0);
// Spell bar (L1 held): 24 cells, 12 per row, 24 x 16 pixels each from screen (16, 208). Whether a cell's spell is
// owned, give it to a hand (0 = left / square, 1 = right / circle), move the bar's cursor onto a cell.
bool spell_cell_owned(int cell);
bool spell_assign(int cell, int hand);
void spell_hover(int cell);
bool spell_bar_open();  // the game shows its spell bar (L1 opens / closes it)
constexpr int SPELL_BAR_X = 16, SPELL_BAR_Y = 208, SPELL_CELL_W = 24, SPELL_CELL_H = 16;
// The player's projectiles start from this point: metres from the game camera along the world's x and z axes
// (the game's heading 0 looks towards -z, heading grows to the right) and up. off = the game's own spot.
void set_spell_origin(bool on, float dx_m = 0, float dz_m = 0, float up_m = 0);
// Number of the player's projectiles placed so far (a spell has just left the hand when it grows).
unsigned long long hand_launches();
// The player's thing (0 = none).
unsigned int player_addr();
// Move the carpet straight up (units > 0) or down by that many world units (call once per emulated frame).
void climb(float units);
// Split the carpet's flight between forward and straight up / down: up = sin(left hand tilt), push = stick forward
// 0..1 (or back, -1..0: the exact reverse). Returns whether the pushed direction's button may be held. Call once per emulated frame (0, 0 when not in use: it eases the climb out).
bool fly_split(float up, float push);
// The carpet's speed (-max..max, steps of max / 5) and its maximum.
int player_speed();
int player_max_speed();
// Forward / back to press (once per emulated frame) so the carpet reaches the speed the stick's tilt picks
// ('along' -1..1, forward positive): 5 steps each way, centred = stop.
unsigned short speed_keys(float along);
// Straight up / down (-1..1 of ~10 m/s) added by fly_split (the right stick); set before calling it.
void set_lift(float v);
// Height / ground / ceiling / speed / climb rate as last seen (for the log).
const char *fly_state();
// The game's own sound voice table: clock, voices it thinks busy, looping ones (for the log).
const char *sound_state();
// Enemy activation radius: the game's 24 cells (false) or the VR far view (true).
void set_wide_activation(bool on);
// Flight ceiling over the ground in world units (1024 = the game's own ~7 m; 3072 default ~21 m). Flying enemies
// are raised by as much.
void set_ceiling(int units);
int ceiling();
// View distance 0 (the game's own, with its fog) .. 1 (the VR far terrain and objects).
void set_view_distance(float t);
bool wide_activation();
// Once per emulated frame: logs a voice table entry the game could not have written, with the last writers.
void sound_check();
// Where the game's camera was when it last drew (world units: x, z wrap at 65536; height).
void camera_world(float &x, float &z, float &h);
float game_heading();
// Turn bits that steer the carpet towards a heading err radians to its right (once per emulated frame; damped).
unsigned short steer_toward(float err);
// Look up / down bits that bring the carpet's pitch to 'target' radians (positive = nose up; once per frame).
unsigned short pitch_toward(float target);

// Pad layout (PsyQ PadRead bits) and the game's controls (found by trying each button in flight)
enum : unsigned short {
    PAD_L2 = 1 << 0, PAD_R2 = 1 << 1, PAD_L1 = 1 << 2, PAD_R1 = 1 << 3,
    PAD_TRI = 1 << 4, PAD_CIR = 1 << 5, PAD_X = 1 << 6, PAD_SQR = 1 << 7,
    PAD_SEL = 1 << 8, PAD_START = 1 << 11, PAD_UP = 1 << 12, PAD_RIGHT = 1 << 13, PAD_DOWN = 1 << 14,
    PAD_LEFT = 1 << 15,
};
constexpr unsigned short PAD_FORWARD = PAD_TRI;     // fly forward
constexpr unsigned short PAD_BACK = PAD_X;          // fly backwards
constexpr unsigned short PAD_STRAFE_L = PAD_L2;     // sidestep
constexpr unsigned short PAD_STRAFE_R = PAD_R2;
constexpr unsigned short PAD_TURN_L = PAD_LEFT;     // turn (the carpet banks)
constexpr unsigned short PAD_TURN_R = PAD_RIGHT;
constexpr unsigned short PAD_LOOK_DOWN = PAD_UP;    // flight-stick style: up = nose down
constexpr unsigned short PAD_LOOK_UP = PAD_DOWN;
constexpr unsigned short PAD_SPELL_MENU = PAD_L1;   // spell selection bar

}  // namespace mc
