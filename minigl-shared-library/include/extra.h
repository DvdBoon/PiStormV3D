/*
 * (C) 2025-2026 Dennis van der Boon
 *
 * Compatibility header for MiniGL demo sources that `#include <extra.h>`
 * under `#ifdef __VBCC__`. Not MiniGL's own API.
 *
 * `warp.c` needs nothing from it. `varray.c` passes
 * `W3D_PRIMITIVE_TRIANGLES`/`W3D_INDEX_UBYTE` to `glDrawElements` in one
 * branch of its `No_Pipeline` toggle. They are aliased to
 * `GL_TRIANGLES`/`GL_UNSIGNED_BYTE` because `GLDrawElements`
 * (`gl/src/vertexelements.c`) flags `GL_INVALID_OPERATION` for any mode
 * other than `GL_TRIANGLES` (or `_STRIP`/`_FAN`) and drops the draw.
 */

#ifndef W3D_PRIMITIVE_TRIANGLES
#define W3D_PRIMITIVE_TRIANGLES GL_TRIANGLES
#endif

#ifndef W3D_INDEX_UBYTE
#define W3D_INDEX_UBYTE GL_UNSIGNED_BYTE
#endif
