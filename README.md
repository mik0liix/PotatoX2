<div align="center">

<img src="docs/potatox2/icon.png" width="140" alt="PotatoX2">

# PotatoX2

**A PlayStation 2 emulator for weak Android devices**

*We do not promise 60. We make the old slipper cope.*

**[⬇ Download the APK](https://github.com/mik0liix/PotatoX2/releases)**

[Українською](README.uk.md) · [Problems](../../issues) · [Built on ARMSX2](https://github.com/ARMSX2/ARMSX2)

<img src="docs/potatox2/colossus.jpg" width="560" alt="God of War II, the Colossus fight">

<sub>A real screen from the console, in play, with Potato mode on and only five of its eight cores left on.</sub>

**The same fight in God of War II on an Anbernic RG405M: ARMSX2 3.0.1 shows 18 frames a second, PotatoX2 shows 60.<br>All of them real frames, without Potato mode.** [How it was measured](#against-armsx2)

</div>

## What it is

A changed version of [ARMSX2](https://github.com/ARMSX2/ARMSX2), which is itself built on [PCSX2](https://pcsx2.net). **Most of the code is theirs**; about 34 thousand lines of the emulator's core are new here. Without their years of work this would not exist. Thank you!

This is **version 2.2**, still a test version. It was made and tested mostly on one device, and mostly in God of War II.

## What 2.0 adds

- **New in 2.2: less work for the graphics chip.** On built-in-driver Mali devices, recorded fights in Dragon Ball Z Sparking! Meteor cost it about 8 to 9% less and God of War II about 2% less, with every pixel the same as in 2.1 (7 recorded frames of 4 games, chip held at 384 MHz). Where the processor is what holds a game back, the speed stays the same.
- **The game no longer waits for the sound.** A thread of its own works the sound out while the game goes on. Always on, in every game. On a console slowed down on purpose, a fight in Dragon Ball Z Sparking! Meteor ran about 5% faster, and in our check the sound itself was the same as before to the bit.
- **Potato mode: the game does not prepare a frame nobody will see.** Until now a late frame was only not drawn, and the game prepared it all the same. Now it leaves out its own share of the work too. Only in Dragon Ball Z Sparking! Meteor (SLPS-25815) so far: which functions may be left out was found by hand. [Numbers below](#what-we-measured-in-play).
- **Potato mode: an even step.** Where the game really loses speed, exactly every other frame is left out until it gets easier. Where it keeps up, almost nothing is touched.
- **Fixed:** in games that turn the screen before they draw, Potato mode could hide the fresh frame and show the old one; in Dragon Ball the end of the subtitles went missing with it.

It installs over the earlier ones; saves and settings stay.

## What is different from ARMSX2

- **Less work for the same picture.** December 2026 went into speed: graphics, VU1, sound, the Mali driver.
- **It arranges its own threads.** It measures the cores of the device and gives the best one to the heaviest thread; the graphics threads can live on the small cores.
- **Potato mode**, off by default, for devices that cannot cope.

<table><tr><td width="50%"><img src="docs/potatox2/warrior.jpg" alt="The potato warrior"></td><td>

### 🥔 Potato mode

Turn it on **in a heavy fight**. While the potato warrior fights, the mode tries settings out on that very place and keeps the mildest that hold.

**You pay:** fewer frames, half the sparks, sometimes a softer picture, up to a frame of extra input delay.

**You get:** a game that does not run in slow motion.

If your game runs well already, leave it off.

</td></tr></table>

**It is not plain frame skipping:**

- **The game itself makes fewer frames.** Many frame skippers let the frame be worked out and then throw it away. Here the game gets less time and makes fewer frames by itself, so that work is never done. God of War II can do this.
- **If a game cannot, the mode still tries to help:** it leaves out the drawing of late frames. That saves the drawing, but not the game's own calculations, so it helps less. In Dragon Ball Z Sparking! Meteor, from 2.0 on, the game leaves out its share as well.
- **It decides as you play.** In easy places the frames come back.

**Filler pictures**, a switch under Potato mode, smooth the movement of the camera between the game's own frames. They do not draw a moving sword or enemy anew. They work only in games that can make fewer frames by themselves, the mode checks that; in others they stay out of the way even when switched on.

## Against ARMSX2

Pictures per second that reached the screen, **without** Potato mode. Anbernic RG405M at its normal clocks, the same saved fights, the same default settings, each run started from a cooled chip, 27 December 2026:

| | ARMSX2 3.0.1, the version we started from | PotatoX2, the first version (test-1) | |
|---|---|---|---|
| **God of War II**, the game's full rate is 60 | 19.0 / 18.1 / 18.2 = **18.4** | 59.9 / 59.8 / 59.9 = **59.9** | **3.2 times** |
| **Dragon Ball Z Sparking! Meteor**, full rate 30 | 17.1 / 17.1 / 17.2 = **17.1** | 29.4 / 29.3 / 29.3 = **29.3** | **1.7 times** |

Dragon Ball cannot make fewer frames by itself, so 17 of 30 there means a fight in slow motion.

What these numbers are **not**: a promise for every game and device. Two games, one device, 40 seconds of a fight at a time. Ours keeps the chip busier and hotter, so a long session can be slower than this: in ordinary play the heavy places of God of War II gave 52 to 60. ARMSX2 ran on the device's own Mali driver, ours on the built-in one, so a part of the gain is the driver.

## What we measured in play

God of War II, Anbernic RG405M (Unisoc T618, 2019), read from the emulator's own log during real play. **Speed** is how fast the game's time runs, 60 is full speed; **frames** are those the game itself made.

| The console was made weaker on purpose | Potato mode | Speed | Frames |
|---|---|---|---|
| All cores and the GPU slowed down, big cores to 1.2 GHz, small to 0.6 GHz | off | **24** | 24 |
| the same fight | on | **about 60** | 24–39 |
| One big core and four small ones, clocks like an Amlogic S928X TV box | off | about 40 | about 40 |
| the same place, the Colossus | on | **about 60** | about 31 |

**Dragon Ball Z Sparking! Meteor, version 2.0**, 28 December 2026, the same saved fight, the same slowed down console (1.2 and 0.6 GHz), one run each:

| Potato mode | Speed of the game | Frames on the screen |
|---|---|---|
| off | about **70%** | all, but in slow motion |
| on | **95–100%** | every other one, about 15 a second |

At its normal clocks the same console holds this fight by itself, and Potato mode took away only 5 frames of 990.

The God of War II numbers are one person's play sessions, not a laboratory test, and one game. The last two rows of that table imitate a TV box's processor. We have not run it on a real TV box.

## What we do not know

- **Other games.** God of War II was tested the most, Dragon Ball Z Sparking! Meteor and SpongeBob: Battle for Bikini Bottom a little. The rest is up to you to find out.
- **Other phones.** A friend's Redmi 9 runs God of War II well, in his words. Phones with Adreno graphics have not been tried.
- How much Potato mode gives in other games that cannot make fewer frames by themselves: we have numbers for Dragon Ball only.
- Version 2.0 was run in Dragon Ball and God of War II, mostly for short stretches. Nobody has played it for long or listened to the new sound for long yet.

## Before you install

- Android, 64-bit ARM. You need your **own** PS2 BIOS and games; please do not ask for them here.
- PotatoX2 and ARMSX2 share an internal name and cannot be installed side by side. Removing ARMSX2 may delete its saves: **copy them first**.
- Please report problems **[here](../../issues)**, not to ARMSX2: the game, the device, what happened. "Report a problem" in the app opens that page in the browser; nothing is sent until you send it yourself.
- From version 2.1 "Check for updates" in the app looks for our versions, the ones in [Releases](https://github.com/mik0liix/PotatoX2/releases). In 2.0 and test-1 it still looks for ARMSX2's, and the crash report window there sends to a server that is not ours: please use neither, and download 2.1 by hand once.

## Who made it

Ideas, direction and testing: **mik0liix**. Most of the new code was written together with an AI, Claude by Anthropic, as the commits say.

## Building and licence

Building is as in ARMSX2, see [its README](README-ARMSX2.md); the app is in `platforms/android`, `gradlew :app:assembleGithubRelease`.

GPL-3.0, like PCSX2 and ARMSX2: [COPYING.GPLv3](COPYING.GPLv3). The built-in Mali driver is a changed [malisx2](https://github.com/bmdhacks/malisx2) (MIT).

<sub>PlayStation is a trademark of Sony. God of War belongs to Sony. This project has nothing to do with either and contains no games and no BIOS.</sub>
