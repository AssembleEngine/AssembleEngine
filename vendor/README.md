# Vendored sources

## RmlUi

`rmlui-6.3.tar.gz` contains the unmodified build files, license, headers and library
sources from [RmlUi 6.3](https://github.com/mikke89/RmlUi/releases/tag/6.3),
commit `ba95ffe8bfb6370efb2cdcca927eaad4710c5413`. Cargo can build RmlUi without fetching its
source over the network. The `ae_ui` build compiles the core library with `RMLUI_FONT_ENGINE=none`
and supplies the engine's font backend through the C ABI.

To regenerate the archive from the upstream checkout:

```sh
git archive ba95ffe8bfb6370efb2cdcca927eaad4710c5413 \
    CMakeLists.txt CMake Include Source Samples/CMakeLists.txt LICENSE.txt \
    | gzip -n > rmlui-6.3.tar.gz
```
