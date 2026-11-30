cmake_minimum_required(VERSION 3.16)
project(ae_ui LANGUAGES C CXX)

# Not EXCLUDE_FROM_ALL: the Visual Studio generators leave an excluded directory's targets out of
# the top-level solution, and `cmake --build --target rmlui_core` then asks MSBuild for a
# rmlui_core.vcxproj in the build root, which does not exist (MSB1009). build.rs builds only
# rmlui_core, so including the directory builds nothing more.
add_subdirectory("${RMLUI_SOURCE}" rmlui)
# Compile the C ABI shim with the same configuration and headers as RmlUi.
target_sources(rmlui_core PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/bridge.cpp")
set_target_properties(rmlui_core PROPERTIES ARCHIVE_OUTPUT_DIRECTORY "$<1:${CMAKE_BINARY_DIR}/lib>")
