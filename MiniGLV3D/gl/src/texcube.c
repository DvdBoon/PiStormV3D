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
 *
 * WHICH DRAWS. A unit with a cube map enabled, or one generating a coordinate
 * the variant path does not (GL_REFLECTION_MAP or GL_NORMAL_MAP, or any mode
 * on units 1-3), sets ExtTexDraw (tex_UnitNeedsExt, through texture.c's
 * tex_UpdateExtended): the draw goes through the generated shaders
 * (drawext.c), which computes those coordinates here, on the CPU, per vertex
 * (tex_ExtGenVertex) -- the GL 1.3 2.10.4 formulas, from the eye-space
 * position (the modelview times the object position) and the eye-space normal
 * (the object normal times InvRot, as v_GenTexCoords takes it), normalised
 * when GL_NORMALIZE or GL_RESCALE_NORMAL is on, as GL says. The texture matrix
 * then applies (drawext.c: unit 0's, s,t,r with q 1 for a cube map). Lighting
 * stays on the GPU.
 */

#include "sysinc.h"
#include <math.h>
#include <string.h>

extern GLboolean *tex_UnitEnable(GLcontext context, int u);     /* texture.c */
extern GLint     *tex_UnitBinding(GLcontext context, int u);
extern int        g_mglv3d_vb_normals;                          /* draw.c */
extern void       m_BuildInverted(GLcontext context);           /* matrix.c */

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
		t->Enabled3D = GL_FALSE;
		t->Binding3D = 0;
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

/* A mode this driver generates for coordinate c (0 s, 1 t, 2 r): GL refuses
 * GL_SPHERE_MAP for r (GLTexGeni), so it is only S's and T's. */
static int tc_Generated(GLenum mode, int c)
{
	switch (mode)
	{
		case GL_OBJECT_LINEAR:
		case GL_EYE_LINEAR:
		case GL_REFLECTION_MAP:
		case GL_NORMAL_MAP:
			return 1;
		case GL_SPHERE_MAP:     /* 0x2402, gl.h's and GL's alike */
			return c < 2;
	}
	return 0;
}

/*
 * Whether unit u (enabled, 2D or cube) needs the extended draw for its own
 * sake: a cube map, or a coordinate generated in a way the variant path does
 * not -- GL_REFLECTION_MAP or GL_NORMAL_MAP on unit 0's S or T, any mode on
 * units 1-3's S or T (the variant path generates unit 0's only). r is read by
 * a cube map alone, which is the first test. texture.c, tex_UpdateExtended.
 */
GLboolean tex_UnitNeedsExt(GLcontext context, int u)
{
	int c;

	if (context->TexUnit[u].EnabledCube || context->TexUnit[u].Enabled3D)
		return GL_TRUE;
	for (c = 0; c < 2; c++)
	{
		GLenum mode = *tex_GenMode(context, u, c);

		if (!*tex_GenOn(context, u, c) || !tc_Generated(mode, c))
			continue;
		if (u > 0 || mode == GL_REFLECTION_MAP || mode == GL_NORMAL_MAP)
			return GL_TRUE;
	}
	return GL_FALSE;
}

/* ------------------------------------------------------------------------
 * The extended draw's side (drawext.c)
 * ------------------------------------------------------------------------ */

/*
 * The texture unit u samples in an extended draw, NULL for none, and *cube
 * whether it is a cube map. GL 1.3 3.8.15: a cube map enabled takes
 * precedence over the 2D texture; an incomplete one -- not all six faces
 * specified, or none bound -- turns the unit off rather than falling back to
 * the 2D texture. A 2D texture without level 0 is off too (GL 1.1 3.8.8).
 */
V3DTexture *tex_ExtUnitTexture(GLcontext context, int u, int *cube)
{
	V3DTexture *t;

	*cube = 0;
	if (context->TexUnit[u].EnabledCube)
	{
		GLint name = context->TexUnit[u].CubeBinding;

		*cube = 1;
		t = (name != 0) ? context->textureObjects[name] : NULL;
		if (t != NULL && t->cube && t->width != 0 && t->cube_faces == 0x3F)
			return t;
		return NULL;
	}
	/* A 3D texture: *cube 2, three coordinates as a cube map's. */
	if (context->TexUnit[u].Enabled3D)
	{
		GLint name = context->TexUnit[u].Binding3D;

		*cube = 2;
		t = (name != 0) ? context->textureObjects[name] : NULL;
		if (t != NULL && t->dim3 && t->width != 0)
			return t;
		return NULL;
	}
	if (*tex_UnitEnable(context, u) == GL_TRUE)
	{
		t = context->textureObjects[*tex_UnitBinding(context, u)];
		if (t != NULL && t->width != 0)
			return t;
	}
	return NULL;
}

/*
 * The coordinates an extended draw generates on the CPU for unit u: bit c for
 * s, t, r. Not unit 0's S and T in the modes v_GenTexCoords performs (sphere
 * map, object and eye linear): the variant path's texgen ran before the draw
 * (v_EnsureTransformState) and they are in u0/v0. r only for a cube map.
 */
int tex_ExtGenMask(GLcontext context, int u, int cube)
{
	int c, mask = 0;

	for (c = 0; c < 3; c++)
	{
		GLenum mode = *tex_GenMode(context, u, c);

		if (!*tex_GenOn(context, u, c) || !tc_Generated(mode, c))
			continue;
		if (c == 2 && !cube)
			continue;
		if (u == 0 && c < 2 && mode != GL_REFLECTION_MAP && mode != GL_NORMAL_MAP)
			continue;
		mask |= 1 << c;
	}
	return mask;
}

/*
 * THE VERTEX'S EYE-SPACE QUANTITIES, computed once a vertex and shared by every
 * unit that generates from them. Keyed on the vertex's address, and forgotten
 * at each draw's start (tex_ExtGenBegin): the modelview may have changed while
 * the vertex buffer stayed where it was.
 */
static struct
{
	const MGLVertex *v;
	int    have;            /* TC_EYE | TC_NORMAL | TC_REFL */
	int    normalize;       /* GL_NORMALIZE or GL_RESCALE_NORMAL: unit eye normals */
	float  e[4];            /* eye position */
	float  n[3];            /* eye normal */
	float  r[3];            /* reflection vector, u - 2 n (n.u) */
	float  m;               /* the sphere map's 1 / (2 sqrt(rx^2 + ry^2 + (rz + 1)^2)) */
} s_tc;

#define TC_EYE    1
#define TC_NORMAL 2
#define TC_REFL   4

void tex_ExtGenBegin(GLcontext context)
{
	if (context->InvRotValid == GL_FALSE)
		m_BuildInverted(context);
	s_tc.v = NULL;
	s_tc.have = 0;
	s_tc.normalize = (context->Normalize_State || context->RescaleNormal_State) ? 1 : 0;
}

static void tc_Eye(GLcontext context, const MGLVertex *v)
{
	#define a(x) (CurrentMV->v[OF_##x])
	s_tc.e[0] = a(11) * v->v.x + a(12) * v->v.y + a(13) * v->v.z + a(14) * v->v.w;
	s_tc.e[1] = a(21) * v->v.x + a(22) * v->v.y + a(23) * v->v.z + a(24) * v->v.w;
	s_tc.e[2] = a(31) * v->v.x + a(32) * v->v.y + a(33) * v->v.z + a(34) * v->v.w;
	s_tc.e[3] = a(41) * v->v.x + a(42) * v->v.y + a(43) * v->v.z + a(44) * v->v.w;
	#undef a
	s_tc.have |= TC_EYE;
}

/* The eye normal as v_GenTexCoords takes it: the vertex's normal (its own in
 * an array draw, NormalBuffer[0] where none was given) times InvRot. */
static void tc_Normal(GLcontext context, const MGLVertex *v)
{
	int nbp = (context->NormalBufferPointer > 0 || g_mglv3d_vb_normals) ? (int)v->normal : 0;
	const MGLNormal *nb = &context->NormalBuffer[nbp];
	const GLfloat *b = context->InvRot;

	s_tc.n[0] = nb->x * b[0] + nb->y * b[3] + nb->z * b[6];
	s_tc.n[1] = nb->x * b[1] + nb->y * b[4] + nb->z * b[7];
	s_tc.n[2] = nb->x * b[2] + nb->y * b[5] + nb->z * b[8];
	if (s_tc.normalize)
	{
		float l2 = s_tc.n[0] * s_tc.n[0] + s_tc.n[1] * s_tc.n[1] + s_tc.n[2] * s_tc.n[2];

		if (l2 > 0.0f)
		{
			/* In double: (float)sqrt((double)f) becomes sqrtf, which the
			 * library's 68881 maths does not have (drawext.c says the same). */
			float r = (float)(1.0 / sqrt((double)l2));

			s_tc.n[0] *= r;
			s_tc.n[1] *= r;
			s_tc.n[2] *= r;
		}
	}
	s_tc.have |= TC_NORMAL;
}

/* r = u - 2 n (n.u), u the unit vector from the eye to the vertex (GL 1.3
 * 2.10.4); and the sphere map's scale. A vertex at the eye itself has no
 * direction: u is taken as (0,0,-1), the view direction. */
static void tc_Refl(GLcontext context, const MGLVertex *v)
{
	float ux, uy, uz, l2, d, rz1;

	if (!(s_tc.have & TC_EYE))
		tc_Eye(context, v);
	if (!(s_tc.have & TC_NORMAL))
		tc_Normal(context, v);
	ux = s_tc.e[0];
	uy = s_tc.e[1];
	uz = s_tc.e[2];
	l2 = ux * ux + uy * uy + uz * uz;
	if (l2 > 0.0f)
	{
		float r = (float)(1.0 / sqrt((double)l2));

		ux *= r;
		uy *= r;
		uz *= r;
	}
	else
	{
		ux = 0.0f;
		uy = 0.0f;
		uz = -1.0f;
	}
	d = 2.0f * (s_tc.n[0] * ux + s_tc.n[1] * uy + s_tc.n[2] * uz);
	s_tc.r[0] = ux - s_tc.n[0] * d;
	s_tc.r[1] = uy - s_tc.n[1] * d;
	s_tc.r[2] = uz - s_tc.n[2] * d;
	rz1 = s_tc.r[2] + 1.0f;
	l2 = s_tc.r[0] * s_tc.r[0] + s_tc.r[1] * s_tc.r[1] + rz1 * rz1;
	s_tc.m = (l2 > 0.0f) ? (float)(0.5 / sqrt((double)l2)) : 0.0f;
	s_tc.have |= TC_REFL;
}

/*
 * Unit u's generated coordinates for vertex v, over str[0..2] (s, t, r) where
 * `mask` (tex_ExtGenMask) says; the others are left as they came. GL 1.3
 * 2.10.4: OBJECT_LINEAR p . (xo,yo,zo,wo); EYE_LINEAR p' . (xe,ye,ze,we), p'
 * the plane through the inverse modelview at glTexGen time; SPHERE_MAP
 * rx/m + 1/2, ry/m + 1/2, m = 2 sqrt(rx^2 + ry^2 + (rz + 1)^2);
 * REFLECTION_MAP (rx, ry, rz); NORMAL_MAP (nx, ny, nz).
 */
void tex_ExtGenVertex(GLcontext context, int u, int mask, const MGLVertex *v, GLfloat *str)
{
	int c;

	if (v != s_tc.v)
	{
		s_tc.v = v;
		s_tc.have = 0;
	}
	for (c = 0; c < 3; c++)
	{
		const GLfloat *p;

		if (!(mask & (1 << c)))
			continue;
		switch (*tex_GenMode(context, u, c))
		{
			case GL_OBJECT_LINEAR:
				p = tex_GenObjectPlane(context, u, c);
				str[c] = p[0] * v->v.x + p[1] * v->v.y + p[2] * v->v.z + p[3] * v->v.w;
				break;
			case GL_EYE_LINEAR:
				if (!(s_tc.have & TC_EYE))
					tc_Eye(context, v);
				p = tex_GenEyePlane(context, u, c);
				str[c] = p[0] * s_tc.e[0] + p[1] * s_tc.e[1] + p[2] * s_tc.e[2] + p[3] * s_tc.e[3];
				break;
			case GL_REFLECTION_MAP:
				if (!(s_tc.have & TC_REFL))
					tc_Refl(context, v);
				str[c] = s_tc.r[c];
				break;
			case GL_NORMAL_MAP:
				if (!(s_tc.have & TC_NORMAL))
					tc_Normal(context, v);
				str[c] = s_tc.n[c];
				break;
			default:    /* GL_SPHERE_MAP, s and t */
				if (!(s_tc.have & TC_REFL))
					tc_Refl(context, v);
				str[c] = s_tc.r[c] * s_tc.m + 0.5f;
				break;
		}
	}
}

/*
 * Unit 0's texture matrix for a cube map: the s, t and r rows with q 1 (its
 * fourth column the translation), as m[0..11] = row s, row t, row r. 0 when
 * those rows are the identity's, the test on the bit patterns draw.c's
 * v_TexMatrixActive makes.
 */
int tex_ExtTexMatrix3(GLcontext context, GLfloat *m)
{
	const ULONG *b = (const ULONG *)context->Texture[context->TextureNr].v;
	const float *f = (const float *)b;

	if (b[OF_11] == 0x3F800000UL && b[OF_22] == 0x3F800000UL && b[OF_33] == 0x3F800000UL &&
	    b[OF_12] == 0UL && b[OF_13] == 0UL && b[OF_14] == 0UL &&
	    b[OF_21] == 0UL && b[OF_23] == 0UL && b[OF_24] == 0UL &&
	    b[OF_31] == 0UL && b[OF_32] == 0UL && b[OF_34] == 0UL)
		return 0;
	m[0] = f[OF_11]; m[1]  = f[OF_12]; m[2]  = f[OF_13]; m[3]  = f[OF_14];
	m[4] = f[OF_21]; m[5]  = f[OF_22]; m[6]  = f[OF_23]; m[7]  = f[OF_24];
	m[8] = f[OF_31]; m[9]  = f[OF_32]; m[10] = f[OF_33]; m[11] = f[OF_34];
	return 1;
}
