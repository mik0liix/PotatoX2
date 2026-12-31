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

This is **version 2.3.1**. We called 2.2 the last one, then found more. No further updates are planned. The code is open: take it and carry on.

## What 2.3.1 adds

- **Draws of one kind go together.** A game sends its picture in thousands of small pieces. The emulator now joins the pieces that look alike, where the order cannot be seen. Recorded scenes played in the app: Colin McRae Rally 2005 from 6.0 to 8.7 frames per second, World Rally Championship from 10.0 to 11.9. God of War II, Dragon Ball Z Sparking! Meteor and SpongeBob gain nothing from it.

## What 2.3 adds

- **Less work for the graphics chip in heavy games.** The emulator sees for itself where a game draws the same thing twice, and does it once. In recorded scenes Stolen takes 25% less of the chip's time, Colin McRae Rally 2005 13%, Neo Contra 15 to 36% in two scenes of three.
- **More speed where the processor is weak.** The app finds the best cores for its threads and remembers them for each game.
- **Saves travel between two devices without a router,** directly over Wi-Fi.
- **Arsi.** A tabby cat now lives by the warrior's feet in the Potato mode film.

The numbers and what is not checked yet: [Releases](https://github.com/mik0liix/PotatoX2/releases).

## What 2.0 added

- **The game no longer waits for the sound.** A thread of its own works the sound out while the game goes on. Always on, in every game. On a console slowed down on purpose, a fight in Dragon Ball Z Sparking! Meteor ran about 5% faster, and in our check the sound itself was the same as before to the bit.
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
- **If a game cannot, the mode still tries to help:** it leaves out the drawing of late frames. That saves the drawing, but not the game's own calculations, so it helps less.
- **It decides as you play.** In easy places the frames come back.

**Filler pictures**, a switch under Potato mode, smooth the movement of the camera between the game's own frames. They do not draw a moving sword or enemy anew. They work only in games that can make fewer frames by themselves, the mode checks that; in others they stay out of the way even when switched on.

## Against ARMSX2

Pictures per second that reached the screen, **without** Potato mode. Anbernic RG405M at its normal clocks, the same saved places, the same default settings, each run started from a cooled chip, 30 December 2026:

| | ARMSX2 3.0.1 | PotatoX2 2.3 | |
|---|---|---|---|
| **God of War II**, full rate 60 | 18.2 | **59.7** | **3.3 times**, +228% |
| **Dragon Ball Z Sparking! Meteor**, full rate 30 | 17.2 | **29.2** | **1.7 times**, +70% |
| **SpongeBob: Battle for Bikini Bottom**, full rate 60 | 4.5 | **51.5** | **11.6 times** |

The first two are at or near the game's own full rate, they cannot go higher. So we also slowed the same console down on purpose (big cores to 1.2 GHz, small to 0.6 GHz, the graphics chip to 384 MHz):

| Slowed console | ARMSX2 3.0.1 | PotatoX2 2.3 | |
|---|---|---|---|
| **God of War II** | 13.2 | **42.2** | **3.2 times**, +219% |
| **Dragon Ball Z Sparking! Meteor** | 12.2 | **23.4** | **1.9 times**, +92% |
| **SpongeBob: Battle for Bikini Bottom** | 3.8 | **25.0** | **6.6 times** |

One run each, 40 seconds at a time, one device; God of War II and Dragon Ball at normal clocks repeat what three runs each showed on 27 December. SpongeBob stands still in one place of a level. Dragon Ball cannot make fewer frames by itself, so 17 of 30 there means a fight in slow motion. In long ordinary play the heavy places of God of War II give 52 to 60.

ARMSX2 ran on the device's own Mali driver, ours on the built-in one: the driver is a part of our work.

## What we measured in play

God of War II, Anbernic RG405M (Unisoc T618, 2019), read from the emulator's own log during real play. **Speed** is how fast the game's time runs, 60 is full speed; **frames** are those the game itself made.

| The console was made weaker on purpose | Potato mode | Speed | Frames |
|---|---|---|---|
| All cores and the GPU slowed down, big cores to 1.2 GHz, small to 0.6 GHz | off | **24** | 24 |
| the same fight | on | **about 60** | 24–39 |
| One big core and four small ones, clocks like an Amlogic S928X TV box | off | about 40 | about 40 |
| the same place, the Colossus | on | **about 60** | about 31 |

The God of War II numbers come from real play. The last two rows of that table imitate a TV box's processor on the same console.

## Where it was tested

- **Games:** God of War II the most, then Dragon Ball Z Sparking! Meteor and SpongeBob: Battle for Bikini Bottom. Other games run on the same emulator: try yours.
- **Anbernic RG405M** (Unisoc T618, Mali): the main device, all the numbers above are from it.
- **realme GT 2** (Snapdragon 888, Adreno 660): God of War II and SpongeBob at 60 frames a second.
- **Redmi 9:** God of War II runs well, in the words of the friend who plays it there.
- **The driver is picked for your chip.** On Mali ours is inside. On Snapdragon the first setup offers Turnip; to change it later: Settings, Renderer, "GPU driver".

## What did you run it on?!

People put Doom on a thermometer. We are after the weakest thing that runs a PS2 game.

| Device | Game | How it went |
|---|---|---|
| Anbernic RG405M pretending to be a TV box: only its 4 small A55 cores, graphics chip at 384 MHz, Potato mode on | God of War II | over two minutes of a fight at **98.7%** speed, about 25 frames a second |
| **Your potato** | ? | ? |

**[Show us yours](../../issues/new?template=potato_hall.yaml):** a photo, the device, the game. Slow counts too. A fridge gets a place of honour, if it runs 64-bit Android 10 or newer.

## Before you install

- Android, 64-bit ARM. You need your **own** PS2 BIOS and games; please do not ask for them here.
- PotatoX2 and ARMSX2 share an internal name and cannot be installed side by side. Removing ARMSX2 may delete its saves: **copy them first**.
- No further updates are planned, so please do not count on fixes. You can still tell other players what works **[here](../../issues)**: the game, the device, what happened. Please do not write to ARMSX2 about it. "Report a problem" in the app opens that page in the browser; nothing is sent until you send it yourself.
- Still on 2.0 or test-1? Download 2.3.1 by hand from [Releases](https://github.com/mik0liix/PotatoX2/releases): "Check for updates" there looks for ARMSX2's versions, and the crash report window sends to a server that is not ours.

## Who made it

Ideas, direction and testing: **mik0liix**. Most of the new code was written together with an AI, Claude by Anthropic, as the commits say.

## Building and licence

Building is as in ARMSX2, see [its README](README-ARMSX2.md); the app is in `platforms/android`, `gradlew :app:assembleGithubRelease`.

GPL-3.0, like PCSX2 and ARMSX2: [COPYING.GPLv3](COPYING.GPLv3). The built-in Mali driver is a changed [malisx2](https://github.com/bmdhacks/malisx2) (MIT).

<sub>PlayStation is a trademark of Sony. God of War belongs to Sony. This project has nothing to do with either and contains no games and no BIOS.</sub>
