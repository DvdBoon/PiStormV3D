/*
 * (C) 2025-2026 Dennis van der Boon
 *
 * Compatibility header for original MiniGL/demos sources that
 * `#include <extra.h>` under `#ifdef __VBCC__`. That header came from the
 * original author's own environment; it was never bundled with the public
 * MiniGL distribution and is not part of MiniGL's own API.
 *
 * `warp.c` needs nothing real from it at all and builds clean against a
 * completely empty stub -- its own `#include <extra.h>` is unused.
 *
 * `varray.c` is the one real case: it calls `glDrawElements` twice in an
 * if/else, toggled by its own `No_Pipeline` flag -- one branch uses
 * plain GL constants (`GL_TRIANGLES`/`GL_UNSIGNED_BYTE`), the OTHER uses
 * raw Warp3D primitive-type constants (`W3D_PRIMITIVE_TRIANGLES`/
 * `W3D_INDEX_UBYTE`) for the exact same logical draw call -- a
 * deliberate A/B comparing the abstracted GL path against a "closer to
 * the metal" Warp3D path, not a typo. Both branches draw the same
 * indexed cube.
 *
 * In the real Warp3D SDK, `W3D_PRIMITIVE_TRIANGLES` and `W3D_INDEX_UBYTE`
 * are both 0, which does not equal this port's own `GL_TRIANGLES` /
 * `GL_UNSIGNED_BYTE`. The original's own `GLDrawElements`
 * (`MiniGL/src/vertexelements.c`) never forwards its `mode` parameter to
 * Warp3D at all -- it always hardcodes its OWN
 * `W3D_PRIMITIVE_TRIANGLES`/`_TRIFAN`/`_TRISTRIP` calls from its own
 * dispatch logic -- so the ORIGINAL was lenient about whatever `mode`
 * value it received. This port's own `GLDrawElements`
 * (`gl/src/vertexelements.c`) is NOT lenient: it checks
 * `mode == GL_TRIANGLES` (or `_STRIP`/`_FAN`) and flags
 * `GL_INVALID_OPERATION` otherwise, so passing the real, unaliased
 * `W3D_PRIMITIVE_TRIANGLES` (0) would silently drop the draw here,
 * unlike in the original.
 *
 * Aliasing these two names to their GL equivalents, rather than defining
 * the real Warp3D values, is therefore the correct fix for this port
 * specifically.
 */

#ifndef W3D_PRIMITIVE_TRIANGLES
#define W3D_PRIMITIVE_TRIANGLES GL_TRIANGLES
#endif

#ifndef W3D_INDEX_UBYTE
#define W3D_INDEX_UBYTE GL_UNSIGNED_BYTE
#endif
