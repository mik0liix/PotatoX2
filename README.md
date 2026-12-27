# PotatoX2 🥔

A PlayStation 2 emulator for weak Android devices, built on [ARMSX2](https://github.com/ARMSX2/ARMSX2) and [PCSX2](https://pcsx2.net). Most of the code is theirs, and none of this would exist without them. Thank you!

**We do not promise 60. We make the old slipper cope.**

## What is different from ARMSX2

- A month of work on speed, more than 180 changes: the emulator's threads are spread over the small cores as well, the cores of the device are measured and shared out by the emulator itself, and the graphics, VU1 and sound do less work for the same picture.
- **Potato mode**, off by default, for devices that cannot cope: fewer frames, fewer sparks, sometimes a slightly softer picture, but the game does not run in slow motion. Turn it on in a heavy fight: it tries the settings out on that very place and keeps the mildest that hold.
- **Filler pictures**, for Potato mode: the camera's movement is filled in between the game's own frames.

If your game runs well as it is, leave Potato mode off.

## Measured

God of War II on an Anbernic RG405M (Unisoc T618), the same fight, with the device held down on purpose (small cores at a third of their clock, GPU at its lowest):

| | Speed, of 60 | The game's own frames |
|---|---|---|
| Potato mode off | 24 | 24 |
| Potato mode on | about 60 | 24-39 |

Tested in play: God of War II and Dragon Ball Z Sparking! Meteor. Other games: please try them and tell us.

## Problems

Please report them **here**, not to ARMSX2: the game, the device, what happened, and the newest `ARMSX2_perf_...` file from `Documents/ARMSX2` if there is one. The crash report window inside this version still sends to ARMSX2's side; please do not use it for PotatoX2.

You need your own PS2 BIOS and your own games. Do not ask for them here.

## Building

As ARMSX2: see [its README](README-ARMSX2.md). The Android app is in `platforms/android` (`gradlew :app:assembleGithubRelease`).

## Licence

GPL-3.0, as PCSX2 and ARMSX2: see [COPYING.GPLv3](COPYING.GPLv3). The built-in Mali driver is a changed [malisx2](https://github.com/bmdhacks/malisx2) (MIT).
