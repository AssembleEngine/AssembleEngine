// The particles' LSD radix sort, 8 bits a pass, over the live keys
// (cmd.instanceCount of them). Ported from ~/particles (itself from
// VkRadixSort, https://github.com/MircoWerner/VkRadixSort): keys only (the
// key carries the slot), the count read from the indirect buffer, and the
// buffers chosen by direction (0: keys -> keysTmp, 1: back).
//
// VkRadixSort is itself based on Intel's Embree (`rthwif/builder/gpu/sort.h`,
// Copyright 2009-2021 Intel Corporation, Apache-2.0). VkRadixSort's licence, which
// covers particles_sort_histogram.comp and particles_sort_scatter.comp too:
//
// MIT License
//
// Copyright (c) 2023 Mirco Werner
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#define PARTICLES_WRITE
#define AE_PUSH_WORDS uint shift; uint direction; uint pushPad0; uint pushPad1; uint pushPad2; uint pushPad3; uint pushPad4; uint aeTable;
#define AE_TABLE ae.aeTable
#include "particles_common.glsl"

#define WORKGROUP_SIZE 256
#define RADIX_SORT_BINS 256
#define BLOCKS_PER_WORKGROUP 4u

layout(local_size_x = WORKGROUP_SIZE) in;


uint numWorkgroups() {
    return (u.pool.x + BLOCKS_PER_WORKGROUP * WORKGROUP_SIZE - 1u) / (BLOCKS_PER_WORKGROUP * WORKGROUP_SIZE);
}

uint keyIn(uint i) {
    return ae.direction == 0u ? keys[i] : keysTmp[i];
}

void keyOut(uint i, uint key) {
    if (ae.direction == 0u) {
        keysTmp[i] = key;
    } else {
        keys[i] = key;
    }
}
