/*
 * texcube.c -- GL_ARB_texture_cube_map's state and texture coordinate
 * generation per unit (stage C of GLBench's Motherboard support).
 *
 * MIT licence for this file's own code; it is linked into a library under
 * the Hyperion MiniGL Open Source License.
 *
 * WHAT LIVES WHERE. A cube map texture object is a V3DTexture with `cube` set
 * (v3d_texture.h: six faces in one allocation); glBindTexture, glTexImage2D
 * with a face target, glTexSubImage2D, the copies and glTexParameteri on
 * GL_TEXTURE_CUBE_MAP are texture.c's, beside the 2D target's. Each unit's
 * cube-map enable and binding are in the context's TexUnit[] (context.h).
 *
 * TEXGEN PER UNIT. GL 1.3 makes texture coordinate generation per texture
 * unit, for S, T, R and Q. Unit 0's S and T keep the fields they always had
 * (TextureGenS/T_State, TexGenModeS/T, ObjectPlaneS/T, EyePlaneS/T), which the
 * variant path's CPU texgen reads (draw.c, v_GenTexCoords: sphere map, object
 * and eye linear, into u0/v0); everything else -- unit 0's R, units 1-3's S,
 * T and R -- is in TexUnit[]. The tex_Gen* accessors below pick the field. Q
 * is not generated (glEnable(GL_TEXTURE_GEN_Q) stays GL_INVALID_ENUM).
 */

#include "sysinc.h"
#include <string.h>

/* ------------------------------------------------------------------------
 * State
 * ------------------------------------------------------------------------ */

/* Unit u's GL_TEXTURE_GEN_S/T/R enable (c 0, 1, 2). */
GLboolean *tex_GenOn(GLcontext context, int u, int c)
{
	if (u == 0 && c == 0)
		return &context->TextureGenS_State;
	if (u == 0 && c == 1)
		return &context->TextureGenT_State;
	return &context->TexUnit[u].GenOn[c];
}

GLenum *tex_GenMode(GLcontext context, int u, int c)
{
	if (u == 0 && c == 0)
		return &context->TexGenModeS;
	if (u == 0 && c == 1)
		return &context->TexGenModeT;
	return &context->TexUnit[u].GenMode[c];
}

GLfloat *tex_GenObjectPlane(GLcontext context, int u, int c)
{
	if (u == 0 && c == 0)
		return context->ObjectPlaneS;
	if (u == 0 && c == 1)
		return context->ObjectPlaneT;
	return context->TexUnit[u].ObjectPlane[c];
}

GLfloat *tex_GenEyePlane(GLcontext context, int u, int c)
{
	if (u == 0 && c == 0)
		return context->EyePlaneS;
	if (u == 0 && c == 1)
		return context->EyePlaneT;
	return context->TexUnit[u].EyePlane[c];
}

/* GL's defaults (GL 1.3 tables 6.14 and 6.15): no cube map, texgen off, mode
 * GL_EYE_LINEAR, planes S (1,0,0,0), T (0,1,0,0), R (0,0,0,0); r 0. Unit 0's S
 * and T are context.c's. At context creation, from tex_UnitDefaults. */
void tex_CubeDefaults(GLcontext context)
{
	int u, c, k;

	for (u = 0; u < MGL_TEXUNITS; u++)
	{
		MGLTexUnit *t = &context->TexUnit[u];

		t->EnabledCube = GL_FALSE;
		t->CubeBinding = 0;
		for (c = 0; c < 3; c++)
		{
			t->GenOn[c]   = GL_FALSE;
			t->GenMode[c] = GL_EYE_LINEAR;
			for (k = 0; k < 4; k++)
				t->ObjectPlane[c][k] = t->EyePlane[c][k] = (k == c && c < 2) ? 1.0f : 0.0f;
		}
		context->CurTexR[u] = 0.0f;
	}
	context->ExtTexRFilled = 0;
}
