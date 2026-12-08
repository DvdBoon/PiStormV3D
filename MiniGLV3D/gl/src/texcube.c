/*
 * texcube.c -- GL_ARB_texture_cube_map's state (stage C of GLBench's
 * Motherboard support).
 *
 * MIT licence for this file's own code; it is linked into a library under
 * the Hyperion MiniGL Open Source License.
 *
 * WHAT LIVES WHERE. A cube map texture object is a V3DTexture with `cube` set
 * (v3d_texture.h: six faces in one allocation); glBindTexture, glTexImage2D
 * with a face target, glTexSubImage2D, the copies and glTexParameteri on
 * GL_TEXTURE_CUBE_MAP are texture.c's, beside the 2D target's. Each unit's
 * cube-map enable and binding are in the context's TexUnit[] (context.h).
 */

#include "sysinc.h"
#include <string.h>

/* ------------------------------------------------------------------------
 * State
 * ------------------------------------------------------------------------ */

/* GL's defaults (GL 1.3 table 6.15): no cube map enabled or bound. At
 * context creation, from tex_UnitDefaults. */
void tex_CubeDefaults(GLcontext context)
{
	int u;

	for (u = 0; u < MGL_TEXUNITS; u++)
	{
		MGLTexUnit *t = &context->TexUnit[u];

		t->EnabledCube = GL_FALSE;
		t->CubeBinding = 0;
	}
}
