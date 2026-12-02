# Magic Carpet (PS1) VR

An unofficial mod that lets you play **Magic Carpet for the PlayStation** in virtual reality on PC. The program runs
the original game code and redraws the world in true stereoscopic 3D: sit on your flying carpet, look wherever you
like, and cast spells from your hands where they point. Levels, creatures, spells and rules are the original game's.

> A fan project, not affiliated with or endorsed by Electronic Arts or Bullfrog Productions. "Magic Carpet" is a
> trademark of its respective owners. This repository does **not** contain the game or any part of it.

☕ **Enjoying this mod?** If you'd like to say thanks, you can buy me a coffee on [Ko-fi](https://ko-fi.com/migcar69). Every coffee keeps the next PS1 game coming to VR. Thank you!

## Requirements

- **Your own copy of the game**: Magic Carpet, **European PAL release (SLES-00211)**, as a `.cue` + `.bin` disc image
  made from your CD (one `.bin` per track or a single one; full 2352-byte sector copies). Other releases do not work:
  the program tells you at startup. `.iso`, `.chd` and `.pbp` are not supported (convert them to `.bin`/`.cue`).
- Windows 10/11 64-bit, a DirectX 11 graphics card.
- A PC VR headset with two motion controllers and an **OpenXR runtime** (SteamVR, or the Meta / Oculus PC app for
  Meta headsets). Tested with **PS VR2** (Sense controllers, through SteamVR).

No PlayStation BIOS is needed.

## Installation

1. Download the zip from the [Releases](../../releases) page and extract it to a folder.
2. Copy your disc image (`.cue` and `.bin` files) into the same folder. The file name does not matter: the program
   takes any `.cue` it finds there (or start it with `--cue path\to\disc.cue`).
3. Start your VR runtime, turn on the headset and controllers, then run **`Play in VR.bat`**.

## Controls

| Controller | Action |
|---|---|
| Head | look anywhere; the carpet keeps its course |
| Left stick | fly forward / back and sideways, relative to where you look. Flying forward, the carpet turns by itself towards where you look; when standing still it turns too once you look more than ~25° away |
| Right stick left / right | turn the carpet |
| Right stick up / down | climb / descend straight (the more you push, the faster) |
| Right trigger | cast the right hand's spell (Circle), from your hand, where it points |
| Left trigger | cast the left hand's spell (Square), from your hand, where it points |
| Right grip | R1 |
| X (left) / A (right) | open the spell panel in front of that hand's index finger; touch a spell with the left or right index finger to give it to that hand. Press again to close |
| B | **lower castle** (the game's L1 + R1) |
| Y | Select (map) |
| Left stick click | Start (pause) |
| Left stick click, held (0.6 s) | **VR options** |
| Right stick click, held (0.6 s) | recentre the view |

Menus, the map and cutscenes appear on a virtual screen in front of you: the sticks move the selection, A confirms,
B goes back.

**Hands:** if your SteamVR installation has its hand models, those are used; otherwise (no SteamVR, other runtimes)
the program draws its own hands with the wizard's blue and gold sleeve. `PSXVR_OWN_HANDS=1` always uses the program's
own hands. The fingers follow grip and trigger, and the hand flings open when a spell is cast.

## VR options

Open them at any time by holding the left stick click; the game pauses while they are open. Stick up / down chooses,
left / right adjusts, A changes, B closes. They are saved in `vr_options.ini`.

| Option | Choices |
|---|---|
| Carpet under your feet | off / on: a Persian carpet on your real floor that ripples in the wind, banks in turns and has fringes that follow your motion |
| Aim laser | off / on: a faint ray from each hand shows where spells go |
| View distance | original (with the game's fog) / 25% / 50% / 75% / maximum (≈ 100 m). Enemy armies wake up within the same distance |
| Maximum height | 7 m (original) / 10 / 14 / 17 / 21 m. Flying creatures and rival wizards can climb as high as you |
| Cheat Mode | off / on: the game's own cheat. **Level Number** (level select) appears in the game's Options; in the pause menu, B (Triangle) = all spells, left trigger (Square) = full mana, right trigger (Circle) = level complete |

While you play, a window on the desktop shows a view from your head (handy for recording videos); closing it closes the
game (`MCVR_NO_WINDOW=1` to not open it).

## Building from source

You need Visual Studio 2022 (C++) and CMake 3.20 or later:

```
cmake -S . -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release
```

The program is `build/Release/mcvr.exe` (`Play in VR.bat` finds it). `tools/make_release.ps1 -Version x.y` builds it and
packs the release zip in `dist/`.

## How it works

- `src/core` – a PlayStation core written for this project (MIPS CPU, GTE, GPU, SPU, CD-ROM, MDEC, high-level BIOS),
  PAL 50 Hz timing. Every point the GTE projects is tagged with its 3D position, which is followed through registers
  and memory up to the GPU packets, so the frame can be redrawn in stereo from the real geometry.
- `src/vr/mc_game.cpp` – knowledge of Magic Carpet: sky, terrain and object drawing; the far landscape (the game draws
  only ~35 m around you, the VR view draws the rest of the 256×256 map from the game's own data, up to ≈ 112 m); far
  objects; enemy activation tied to the view distance; spells aimed and launched from your hand; the raised height
  limit (for you, flying creatures and rival wizards); the cheat flag; head yaw / pitch added to the game's renderer.
- `src/vr/scene.cpp` – Direct3D 11 redraw of the captured scene; `src/vr/vr_main.cpp` – OpenXR front end, controls and
  VR options; `vr_glove.cpp` – hands; `vr_carpet.cpp` – the carpet under your feet.
- `tools/` – Python helpers used for the analysis (`dis.py` MIPS disassembler, `callers.py`, `extract_iso.py`, ...).

## License

The code of this project is released under the [MIT license](LICENSE). The OpenXR loader (`openxr_loader.dll`) is by
the Khronos Group, Apache 2.0 license (`third_party/openxr/share/doc/openxr/LICENSE`). The game belongs to its owners:
do not share disc images.
