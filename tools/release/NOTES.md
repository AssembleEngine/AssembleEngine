The engine's programs with Skirmish, the demo game. This is an early prerelease.

**To play:** download the archive for your system, unpack it, and run `play`, `battle` or
`battle2` (`.sh` on Linux, `.bat` on Windows). You need a GPU with a Vulkan 1.3 driver. The
`README.md` inside has the controls and how to play over a network.

| System | State |
|---|---|
| Linux x64 | Needs glibc 2.39 or newer: Ubuntu 24.04, Debian 13, Fedora 40 |
| Windows x64 | **Not yet tested on a real GPU.** Not signed, so Windows may warn about an unknown publisher |
| Linux arm64 | **Experimental.** On one machine, an NVIDIA DGX Spark, the client locked up the GPU twice, which took a reboot to clear |

**To make a game:** download the SDK archive too, and see its `README.md`. Use the SDK and the
programs of one version together.

AssembleEngine and Skirmish are under the Apache License 2.0. `THIRD_PARTY.txt` in each archive of
the programs covers the third-party parts.
