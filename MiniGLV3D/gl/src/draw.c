/*
 * (C) 1999 by Hyperion
 * All rights reserved
 *
 * This file is part of the MiniGL library project
 * See the file Licence.txt for more details
 *
 */

/*
 * Modified by Dennis van der Boon for use on the PiStorm with Pi4.
 * Copyright 2025-2026.
 */

/*
 * MiniGLV3D fork of MiniGL/src/draw.c.
 *
 * Every terminal draw function in the original ends in an immediate-mode
 * Warp3D call (W3D_DrawTriangle/W3D_DrawTriFanV/W3D_DrawArray/etc -- one
 * call rasterizes one primitive RIGHT NOW). V3D has no equivalent: it's
 * tile-based, geometry must be BINNED across a whole frame's worth of
 * draw calls, then RENDERED once at the end. See
 * context.c's own header comment (gl_FrameBegin/gl_FramePresent) for the
 * frame-accumulation architecture this file's terminal functions plug
 * into: gl_FrameBegin (context.c, extern here) guarantees a frame is
 * being accumulated; MGLSwitchDisplay (context.c) is what actually
 * submits, later, once the whole frame -- however many draw calls -- has
 * been appended to the binning list.
 *
 * VERTEX PIPELINE
 *
 * The original's v_ToScreen did a FULL CPU-side perspective-divide +
 * viewport-scale, producing literal screen-pixel coordinates -- because
 * Warp3D's immediate-mode rasterizer expected already-transformed,
 * already-screen-space vertices (it did no transform of its own).
 * V3D's vertex/coordinate shaders are NOT that kind of rasterizer target
 * -- their own QPU instructions (`x_p = x_s / w_s * scale_p * 0.5 *
 * 256.0`, see backend/hw/v3d_assembler.c's g_vertex_shader_assembly/
 * g_coordinate_shader_assembly) take RAW OBJECT-SPACE position, multiply
 * by a uniform 4x4 matrix to get clip-space (x_s/y_s/w_s), THEN do the
 * perspective-divide+scale themselves, on the GPU. Feeding these shaders
 * v_ToScreen's already-divided-and-scaled output would double-apply that
 * math and produce garbage.
 *
 * So: v_ToScreen is not ported at all. Instead, the emitters below feed
 * the shader RAW OBJECT-SPACE vertex data -- captured by
 * vertexbuffer_min.c's GLVertex4f into `.v.x/y/z/w` (V3DVertex's own
 * fields) at glVertex-call time -- plus the current
 * context->CombinedMatrix (MiniGL's own ModelView*Projection combined
 * matrix, matrix.c) as the shader's uniform matrix. The mapping from
 * CombinedMatrix's OF_11..OF_44 access (matrix.h) onto the shader
 * uniform's M_00..M_33 naming (v3d_my_uniforms, below) is derived in
 * gl_EmitPrimitiveV3DEx's own uniform-setup comment.
 *
 * gl_EmitPrimitiveV3D's use_clip_space parameter is the exception: with
 * it set, the emitter reads `.bx/.by/.bz` (clip-space) instead of
 * `.v.x/y/z` and feeds an IDENTITY matrix instead of
 * context->CombinedMatrix -- the position is already transformed, so
 * transforming it again would double-apply the matrix. dh_DrawPoly/
 * dh_DrawLine (hclip.c's two terminal calls) use this path for vertices
 * that only exist as clip-space interpolation results and have no
 * object-space value to hand the shader otherwise.
 *
 * v3d_my_uniforms/byteswap64/g_default_values_buff -- duplicated here
 * rather than shared; there is no backend header that declares them.
 */

#include "sysinc.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "../../backend/include/v3d_device.h"
#include "../../backend/include/v3d_context.h"
#include "../../backend/include/v3d_commands.h"
#include "../../backend/include/v3d_clbuf.h"
#include "../../backend/include/v3d_shader_assembler.h"
#include "../../backend/include/v3d_texture.h"
#include "../../backend/hw/v3d_hw.h"
#include "../../backend/hw/v3d_debug.h"
#include <string.h>

/* swap_float32_into (v3d_commands.c) inlined for this file. A draw writes about
 * 9 floats per vertex and 85 per draw into the CL buffers, and the out-of-line
 * call costs a jsr, link/unlk and a stack round trip for each. Same operation:
 * `val` is a float parameter, so the conversion to float happens at the call
 * site, and only its bits -- never the swapped value -- are
 * handled afterwards, as integers. v3d_commands.c keeps the function for its
 * own callers.
 *
 * The result goes out with a typed ULONG store: a memcpy into the void*
 * destination makes GCC route every value through a stack temporary, and the
 * destinations are state_buf claims that take one long move. */
static inline void swap_float32_into_inline(void *dst, float val)
{
	ULONG u;

	memcpy(&u, &val, sizeof(u));
	*(ULONG *)dst = LE32(u);
}
#define swap_float32_into(dst, val) swap_float32_into_inline((dst), (val))


extern void gl_FrameBegin(GLcontext context); /* context.c */
extern void hc_ClipAndDrawPoly(GLcontext context, MGLPolygon *poly, ULONG or_codes); /* hclip.c */
extern void hc_ClipAndDrawLine(GLcontext context, MGLPolygon *poly, ULONG or_codes); /* hclip.c */
extern GLboolean hc_DecideFrontface(GLcontext context, MGLVertex *v0, MGLVertex *v1, MGLVertex *v2); /* hclip.c */
extern void m_CombineMatrices(GLcontext context); /* matrix.c */
extern void m_BuildInverted(GLcontext context); /* matrix.c */
extern int g_mgl_mtex_flush_pending; /* texture.c */

/* gl_FrameBegin returns at once while a pass is open and no split is pending;
 * that test is made here, so the common case costs no call. */
static inline void d_FrameBegin(GLcontext context)
{
	V3DContext* backend = &context->backend;

	if (!backend->frame_active || backend->force_new_pass)
		gl_FrameBegin(context);
}

/* From the author's earlier rpiv3d.library, duplicated per this file's own
 * header comment */
static v3d_u64 byteswap64(v3d_u64 x)
{
	v3d_u64 hi_lo_swapped = (x << 32) | (x >> 32);
	v3d_u32 hi = (v3d_u32)(hi_lo_swapped >> 32);
	v3d_u32 lo = (v3d_u32)hi_lo_swapped;
	return ((v3d_u64)LE32(hi) << 32) | LE32(lo);
}

/* Duplicated per this file's header comment. scale_p and scale_p_y are the
 * separate X/Y screen-space scales (see v3d_assembler.c's own comment on the
 * vertex/coordinate shaders' x_p/y_p formulas). Every vertex/coordinate
 * shader variant reads TWO uniforms here (rf10, then a second register) in
 * this exact order -- scale_p_y must stay the 2nd field, right after
 * scale_p, or the M_00.. uniform stream shifts out of sync with what the
 * shaders expect. */
typedef struct v3d_my_uniforms
{
	float scale_p;
	float scale_p_y;
	float M_00, M_10, M_20, M_30;
	float M_01, M_11, M_21, M_31;
	float M_02, M_12, M_22, M_32;
	float M_03, M_13, M_23, M_33;
	/* glDepthRange. APPENDED, deliberately -- uniforms are read
	 * sequentially by the shaders, so anything inserted before the matrix
	 * would be consumed as M_00/M_10 by the COORDINATE shader, which reads
	 * the first 18 and stops. Appending means the coordinate shader (and any
	 * other that does not want them) simply never reads these two, while the
	 * six render-pass vertex shaders that DO read them find them exactly
	 * where their two trailing ldunifrf reads expect. That asymmetry is the
	 * whole reason these go last rather than next to scale_p_y, which sits
	 * mid-stream because every shader reads it. */
	float z_scale, z_offset;
} v3d_my_uniforms;

static float g_default_values_buff[] = { 0.0f, 0.0f, 0.0f, 1.0f };

void d_DrawPoints        (GLcontext);
void d_DrawLines         (GLcontext);
void d_DrawLineStrip     (GLcontext);
void d_DrawLineLoop      (GLcontext);
void d_DrawTriangles     (GLcontext);
void d_DrawTriangleFan   (GLcontext);
void d_DrawTriangleStrip (GLcontext);
void d_DrawQuads         (GLcontext);
void d_DrawQuadStrip     (GLcontext);
void d_DrawTrianglesVA   (GLcontext);
void d_DrawFlat	         (GLcontext);
void d_DrawWireframe     (GLcontext, int);   /* glPolygonMode GL_LINE/GL_POINT */
static void d_DrawWireframeLocked(GLcontext, int, GLenum, const GLvoid *, int);

/*
 * glPolygonMode, tested at the top of each polygon d_Draw*. Both faces must
 * agree: there is one decomposition, and a front mode differing from the back
 * would need the geometry emitted twice with complementary cull state. MESA
 * does not support that either on this hardware, and warns; here a mix simply
 * stays filled rather than being half-applied.
 */
#define WIREFRAME_WANTED(c) \
	((c)->CurPolygonMode != GL_FILL && (c)->CurPolygonMode == (c)->CurPolygonModeBack)
/* d_DrawMtexPoly/d_DrawSmoothPoly/d_DrawNormalPoly (the original's own
 * GL_POLYGON dispatch, chosen by smooth/texture state at glBegin time) are
 * not ported -- GL_POLYGON reuses d_DrawTriangleFan directly instead
 * (vertexbuffer_min.c's GLBegin), since a convex polygon triangulates
 * identically to a fan from vertex 0, and d_DrawTriangleFan already
 * dispatches smooth/textured/fog/blend purely from GL state via the shared
 * gl_EmitPrimitiveV3D -- the three-way split only existed because Warp3D
 * needed a different vertex-buffer shape per case. d_DrawTrianglesVA (a
 * Surgeon addition upstream: a vertex-array path for unclipped chains of
 * triangles) and d_DrawFlat are declared here but not ported either. */

INLINE GLvoid v_Transform(GLcontext context);

/*
 * GL_TEXTURE_GEN_S/T. Three modes are performed: GL_SPHERE_MAP (spherical
 * environment mapping via a reflection vector), GL_OBJECT_LINEAR and
 * GL_EYE_LINEAR. Any other mode leaves that coordinate exactly as the
 * application supplied it -- texture.c's GLTexGeni records the requested
 * mode without judging it, and the tests below decide what is generated.
 *
 * SIMPLER than the original: that version also computed clip-space
 * position as a side effect, because it REPLACED v_Transform's own
 * position-transform branch entirely (the original's v_Transform made
 * texgen and position-transform mutually exclusive). This fork's
 * v_Transform (below) always does the position transform first, so this
 * function only needs the eye-space intermediate the reflection and
 * eye-linear formulas use, not clip-space too. Not static -- referenced
 * from v_Transform, which vbcc treats as having external linkage (INLINE,
 * not static) and won't let reference a static callee.
 *
 * Eye-space position: ModelView (CurrentMV, context.h's macro for the
 * top of the modelview stack -- NOT context->CombinedMatrix, texgen
 * needs a real eye-space intermediate the clip-space path doesn't
 * keep) applied to `.v.x/y/z/w` -- the RAW OBJECT-SPACE copy GLVertex4f
 * preserves for the vertex shader's own matrix multiply (see
 * vertexbuffer_min.c's own header comment) -- deliberately NOT
 * `.bx/.by/.bz/.bw`, which v_Transform's position-transform loop
 * overwrites with CLIP-space.
 *
 * Eye-space normal: object-space normal (NormalBuffer[vert->normal])
 * times context->InvRot (matrix.c's m_BuildInverted -- the standard
 * inverse-transpose-of-rotation normal transform). Falls back to
 * NormalBuffer[0] if no glNormal3f was ever called
 * (NormalBufferPointer==0), matching the original's own fallback exactly.
 *
 * Reflection vector r = u - 2*(n.u)*n (u = normalized eye-space view
 * vector, pointing from the origin -- i.e. the eye, in eye space -- to
 * the vertex), then s = rx/(2m)+0.5, t = ry/(2m)+0.5, m = sqrt(rx^2+
 * ry^2+(rz+1)^2) -- the standard OpenGL GL_SPHERE_MAP formula,
 * unchanged from the original.
 */
/* GL_SPHERE_MAP keeps this header's own positional value, so a client built
 * against REAL GL headers passes the spec value instead -- both spellings
 * count. See GLTexGeni in texture.c for the whole account. */
#define MGL_SPHERE_MAP_SPEC 0x2402

static int v_IsSphereMap(GLenum mode)
{
	return (mode == GL_SPHERE_MAP || mode == MGL_SPHERE_MAP_SPEC);
}

/* The two linear modes carry their real spec values (gl.h), so one test each. */
static int v_IsObjectLinear(GLenum mode) { return (mode == GL_OBJECT_LINEAR); }
static int v_IsEyeLinear(GLenum mode)    { return (mode == GL_EYE_LINEAR); }

static int v_IsGenerated(GLenum mode)
{
	return (v_IsSphereMap(mode) || v_IsObjectLinear(mode) || v_IsEyeLinear(mode));
}

/* Enabled AND set to a mode this driver actually performs. The gates below
 * use this so a client that asked for object-linear does not pay for the
 * per-vertex reflection maths on its way to not getting one. */
int v_TexGenActive(GLcontext context)
{
	return ((context->TextureGenS_State == GL_TRUE && v_IsGenerated(context->TexGenModeS))
	     || (context->TextureGenT_State == GL_TRUE && v_IsGenerated(context->TexGenModeT)));
}

extern int g_mglv3d_vb_normals;   /* below, beside g_mglv3d_vb_gather */

void v_GenTexCoords(GLcontext context, int vertex)
{
	MGLVertex *vert = &context->VertexBuffer[vertex];
	float ex, ey, ez, ew;
	float ux, uy, uz, ul;
	float nx, ny, nz, nu;
	float rx, ry, rz, m;
	int nbp;
	int sOn = (context->TextureGenS_State == GL_TRUE);
	int tOn = (context->TextureGenT_State == GL_TRUE);

	/* GL_OBJECT_LINEAR first: s = p . (xo,yo,zo,wo), a plain dot product
	 * against the OBJECT coordinates, which .v.x/y/z/w still hold here (the
	 * position transform writes .bx/by/bz/bw and leaves these alone). It
	 * needs none of the eye-space work below, and must not be gated behind
	 * it -- the zero-length early-out further down would otherwise skip a
	 * perfectly well-defined object-linear coordinate. */
	#define OBJDOT(p) ((p)[0]*vert->v.x + (p)[1]*vert->v.y \
	                 + (p)[2]*vert->v.z + (p)[3]*vert->v.w)

	if (sOn && v_IsObjectLinear(context->TexGenModeS))
		vert->v.u0 = OBJDOT(context->ObjectPlaneS);
	if (tOn && v_IsObjectLinear(context->TexGenModeT))
		vert->v.v0 = OBJDOT(context->ObjectPlaneT);

	#undef OBJDOT

	/* Everything past this point needs eye coordinates. */
	if (!((sOn && (v_IsEyeLinear(context->TexGenModeS) || v_IsSphereMap(context->TexGenModeS)))
	   || (tOn && (v_IsEyeLinear(context->TexGenModeT) || v_IsSphereMap(context->TexGenModeT)))))
		return;

	#define a(x) (CurrentMV->v[OF_##x])

	ex = a(11)*vert->v.x + a(12)*vert->v.y + a(13)*vert->v.z + a(14)*vert->v.w;
	ey = a(21)*vert->v.x + a(22)*vert->v.y + a(23)*vert->v.z + a(24)*vert->v.w;
	ez = a(31)*vert->v.x + a(32)*vert->v.y + a(33)*vert->v.z + a(34)*vert->v.w;
	ew = a(41)*vert->v.x + a(42)*vert->v.y + a(43)*vert->v.z + a(44)*vert->v.w;

	#undef a

	/* GL_EYE_LINEAR: s = p' . (xe,ye,ze,we), with p' already carrying the
	 * inverse-modelview transform applied by glTexGenfv at specification
	 * time. Also above the early-out, for the same reason. */
	#define EYEDOT(p) ((p)[0]*ex + (p)[1]*ey + (p)[2]*ez + (p)[3]*ew)

	if (sOn && v_IsEyeLinear(context->TexGenModeS))
		vert->v.u0 = EYEDOT(context->EyePlaneS);
	if (tOn && v_IsEyeLinear(context->TexGenModeT))
		vert->v.v0 = EYEDOT(context->EyePlaneT);

	#undef EYEDOT

	/* Only sphere map is left, and only it needs the reflection vector. */
	if (!((sOn && v_IsSphereMap(context->TexGenModeS))
	   || (tOn && v_IsSphereMap(context->TexGenModeT))))
		return;

	ul = (float)sqrt((double)(ex*ex + ey*ey + ez*ez));
	if (ul == 0.0f)
	{
		D(("v_GenTexCoords: zero-length eye-space vector for vertex %ld, skipping\n", (LONG)vertex));
		return;
	}
	ul = 1.0f / ul;
	ux = ex * ul; uy = ey * ul; uz = ez * ul;

	nbp = (context->NormalBufferPointer > 0 || g_mglv3d_vb_normals) ? (int)vert->normal : 0;

	#define nrm(c) (context->NormalBuffer[nbp].c)
	#define b(x) (context->InvRot[x])

	nx = nrm(x)*b(0) + nrm(y)*b(3) + nrm(z)*b(6);
	ny = nrm(x)*b(1) + nrm(y)*b(4) + nrm(z)*b(7);
	nz = nrm(x)*b(2) + nrm(y)*b(5) + nrm(z)*b(8);

	#undef b
	#undef nrm

	nu = (nx*ux + ny*uy + nz*uz) * 2.0f;

	rx = ux - nx*nu;
	ry = uy - ny*nu;
	rz = uz - nz*nu + 1.0f;

	m = 0.5f / (float)sqrt((double)(rx*rx + ry*ry + rz*rz));

	/* Per coordinate, and only where the mode really is sphere map: a
	 * coordinate asking for anything else keeps the texcoord the application
	 * supplied instead of being overwritten with a reflection. */
	if (context->TextureGenS_State == GL_TRUE && v_IsSphereMap(context->TexGenModeS))
		vert->v.u0 = rx*m + 0.5f;
	if (context->TextureGenT_State == GL_TRUE && v_IsSphereMap(context->TexGenModeT))
		vert->v.v0 = ry*m + 0.5f;
}

/* Out of line on purpose: the generation maths needs FP registers, and
 * inlined it would make every d_Draw* save and restore fp2-fp7. */
static __attribute__((noinline)) void v_RunTexGen(GLcontext context)
{
	int i;

	if (context->InvRotValid == GL_FALSE)
	{
		m_BuildInverted(context);
	}

	for (i = 0; i < context->VertexBufferPointer; i++)
	{
		v_GenTexCoords(context, i);
	}
}

/* The transform state every d_Draw* needs before it emits. Nothing calls
 * v_Transform, so this is the only place either job happens:
 * context->CombinedMatrix, recomputed only when GL matrix state changed
 * since the last draw (gl_EmitPrimitiveV3D reads it directly to build the
 * GPU's transform uniform), and the GL_TEXTURE_GEN_S/T generation, run only
 * when texgen is enabled for a mode this driver performs -- so a draw
 * without texgen pays one test. */
INLINE void v_EnsureTransformState(GLcontext context)
{
	if (context->CombinedValid == GL_FALSE)
	{
		m_CombineMatrices(context);
	}

	if (v_TexGenActive(context))
		v_RunTexGen(context);
}

/*
 * A deliberate no-op, not a stub. The original's own PrepTexCoords
 * (MiniGL/src/draw.c) multiplies each vertex's normalized 0..1 s/t by the
 * bound texture's pixel width/height, converting to Warp3D's own
 * texel-space vertex format (`W3D_Vertex.u/v` wants texel coordinates, not
 * normalized UV). V3D's texture-sampling hardware (the TMU) wants
 * NORMALIZED 0..1 coordinates directly, so porting the texel-space
 * multiply here would be actively WRONG for this backend, not just
 * unnecessary -- GLTexCoord2f/4f (vertexbuffer_min.c) already write
 * exactly what gl_EmitPrimitiveV3D's texcoord attribute buffer needs,
 * with no further per-vertex processing required.
 */
INLINE void PrepTexCoords(GLcontext context, int start, const int numverts, GLboolean cullfan)
{
}

/*
 * THE TEXTURE MATRIX (GL_TEXTURE).
 *
 * GL transforms every texture coordinate by the texture matrix, after texgen
 * and before the texture is sampled. This driver applies it HERE -- on the way
 * out of the vertex buffer and into the attribute buffer gl_EmitPrimitiveV3DEx
 * builds -- rather than in glTexCoord2f or in the two array gatherers, for one
 * reason: the vertex buffer is NOT written once per draw. glLockArrays fills it
 * once and any number of glDrawElements calls then read it back
 * (d_DrawTrianglesLocked), so a transform applied in place at fill time would
 * be applied a second and a third time by those draws. The attribute buffer is
 * rebuilt from scratch on every draw, so transforming on the way into it runs
 * exactly once per vertex per draw -- and still picks up a texture matrix that
 * changed between two draws over the same locked range.
 *
 * Only the s,t plane is carried. r is always 0 in this driver (glTexCoord4f
 * takes an r and discards it) and the transform treats q as 1 -- glTexCoord4f's
 * q is kept separately in `.q`, for the per-pixel perspective divide -- so the
 * third column drops out and the fourth is a plain translation. A PROJECTIVE texture matrix -- one with a
 * non-trivial fourth ROW -- is therefore NOT applied: doing that correctly
 * needs a per-pixel divide, which none of the fragment shaders perform.
 *
 * Unit 1's coordinates (ARB multitexture) are left alone. GL gives each texture
 * unit its own texture matrix; GL 1.1 has exactly one, and that is what this
 * is, so it belongs to unit 0.
 */
/*
 * DECLARED volatile AT ITS USE SITE, AND THAT IS NOT DECORATION.
 * Without it GCC parks the six coefficients in fp2..fp7 for the whole of
 * gl_EmitPrimitiveV3DEx, so the function's prologue saves and restores SIX
 * floating-point registers instead of three, on EVERY draw call, whether or not
 * any texture matrix is ever set. volatile forces them to stay in memory: the
 * prologue is exactly what it would be without this feature, and the only thing
 * it costs is a reload per use on the rare path where a texture matrix really is
 * active.
 *
 * Filling the struct only on the active path, WITHOUT volatile, is the trap: a
 * conditionally defined struct wrecks GCC's register allocation and costs far
 * more than it saves. With volatile it is free.
 */
typedef struct
{
	float a, b, tx;    /* s' = a*s + b*t + tx */
	float c, d, ty;    /* t' = c*s + d*t + ty */
} v_TexMatrix;

static int v_TexMatrixActive(GLcontext context, volatile v_TexMatrix *t)
{
	/* INTEGER compares on the IEEE bit patterns, not float compares, and the
	 * coefficients are not even loaded unless the matrix turns out to be doing
	 * something. Asked once per DRAW. A float version of this test costs six
	 * FPU loads on the path every draw takes, and pulls the coefficients into
	 * registers that gl_EmitPrimitiveV3DEx then has to save and restore on
	 * every single draw call.
	 *
	 * Safe direction: 1.0f is 0x3F800000 and nothing else, +0.0f is 0 and
	 * nothing else. -0.0f (0x80000000) fails the test, so a matrix holding a
	 * negative zero is treated as ACTIVE and transformed -- which produces the
	 * same numbers, just by the slow path. The error can only ever go that way;
	 * a matrix that is doing something can never be mistaken for identity.
	 *
	 * The cast is fine under this project's -fno-strict-aliasing, and Matrix.v
	 * is float[16], so the alignment is already right. */
	const ULONG *b = (const ULONG *)context->Texture[context->TextureNr].v;

	if (b[OF_11] == 0x3F800000UL && b[OF_22] == 0x3F800000UL &&
	    b[OF_12] == 0UL && b[OF_14] == 0UL &&
	    b[OF_21] == 0UL && b[OF_24] == 0UL)
		return 0;

	{
		const float *m = (const float *)b;

		t->a = m[OF_11]; t->b = m[OF_12]; t->tx = m[OF_14];
		t->c = m[OF_21]; t->d = m[OF_22]; t->ty = m[OF_24];
	}
	return 1;
}

/* KEEP THE TERNARY. A "tidier" version that hoists both coordinates into locals
 * under ONE shared `if` costs several times as much extra code, because GCC then
 * spills the float temporaries in all three branches rather than folding each
 * ternary straight into the argument it feeds. */
#define TEXMAT_S(act, tm, v) ((act) ? ((tm).a*(v)->v.u0 + (tm).b*(v)->v.v0 + (tm).tx) : (v)->v.u0)
#define TEXMAT_T(act, tm, v) ((act) ? ((tm).c*(v)->v.u0 + (tm).d*(v)->v.v0 + (tm).ty) : (v)->v.v0)

INLINE GLvoid v_Transform(GLcontext context)
{
	int i;

	/* Position transform -- unconditional, regardless of texgen state,
	 * unlike the original, where the two were mutually exclusive (see
	 * v_GenTexCoords' own comment). */
	if (context->CombinedValid == GL_FALSE)
	{
		m_CombineMatrices(context);
	}

	if (context->WOne_Hint == GL_FALSE)
	{
		#define a(x) (context->CombinedMatrix.v[OF_##x])

		float a11 = a(11);
		float a12 = a(12);
		float a13 = a(13);
		float a14 = a(14);
		float a21 = a(21);
		float a22 = a(22);
		float a23 = a(23);
		float a24 = a(24);
		float a31 = a(31);
		float a32 = a(32);
		float a33 = a(33);
		float a34 = a(34);
		float a41 = a(41);
		float a42 = a(42);
		float a43 = a(43);
		float a44 = a(44);

		MGLVertex *v = &context->VertexBuffer[0];

		i = context->VertexBufferPointer;
		do
		{
			float x = v->bx;
			float y = v->by;
			float z = v->bz;
			float w = v->bw;

			v->bx = a11*x + a12*y + a13*z + a14*w;
			v->by = a21*x + a22*y + a23*z + a24*w;
			v->bz = a31*x + a32*y + a33*z + a34*w;
			v->bw = a41*x + a42*y + a43*z + a44*w;

			v++;
		} while (--i);

		#undef a
	}
	else
	{
		#define a(x) (context->CombinedMatrix.v[OF_##x])

		float a11 = a(11);
		float a12 = a(12);
		float a13 = a(13);
		float a14 = a(14);
		float a21 = a(21);
		float a22 = a(22);
		float a23 = a(23);
		float a24 = a(24);
		float a31 = a(31);
		float a32 = a(32);
		float a33 = a(33);
		float a34 = a(34);
		float a41 = a(41);
		float a42 = a(42);
		float a43 = a(43);
		float a44 = a(44);

		MGLVertex *v = &context->VertexBuffer[0];

		i = context->VertexBufferPointer;

		do
		{
			float x = v->bx;
			float y = v->by;
			float z = v->bz;

			v->bx = a11*x + a12*y + a13*z + a14;
			v->by = a21*x + a22*y + a23*z + a24;
			v->bz = a31*x + a32*y + a33*z + a34;
			v->bw = a41*x + a42*y + a43*z + a44;

			v++;
		} while (--i);

		#undef a
	}

	/* GL_TEXTURE_GEN_S/T -- see v_GenTexCoords' own comment for the full
	 * account. Runs AFTER the position transform above, reading the
	 * object-space `.v.x/y/z/w` copy (untouched by that transform, which
	 * only writes `.bx/by/bz/bw`). */
	if (v_TexGenActive(context))
	{
		if (context->InvRotValid == GL_FALSE)
			m_BuildInverted(context);

		for (i = 0; i < context->VertexBufferPointer; i++)
		{
			v_GenTexCoords(context, i);
		}
	}
}

/* Multitexture buffer. The original's bodies allocate a literal
 * W3D_VAVertex-typed buffer (Warp3D vertex-array-hardware-specific), which
 * this backend has no use for, so both are empty here. AllocMtex returns
 * GL_TRUE so MGLInitContext's error check (context.c) doesn't fail context
 * creation over a buffer that is never allocated. */
GLboolean AllocMtex(int size)
{
	return GL_TRUE;
}

void FreeMtex(void)
{
}

/* dh_DrawPoly/dh_DrawLine (hclip.c's two terminal calls for anything that
 * needs real clipping) are implemented further down, right after
 * gl_EmitPrimitiveV3D -- they call it directly (with use_clip_space=
 * GL_TRUE), so they need to come after its definition in this file. */

/* Lazily assembles and uploads every shader variant's machine code, once
 * per context lifetime (backend->shaders_ready) -- a context that only ever
 * calls GLClear never needs this, so it doesn't belong in v3d_context_init.
 * The code memory is ONE PACKED allocation, sized from the variants' real
 * sizes, in the order the offsets below give -- no fixed slot stride. Adding a
 * variant needs no edit here; see v3d_shader_assembler.h's enum comment for
 * what it does need. */
/*
 * Where each shader variant's code sits, as a byte offset into
 * shader_code_mem. Filled by gl_EnsureShaders and read by every draw-time
 * selector, so the upload and the selection cannot disagree about an address.
 * The layout is identical for every context -- same shaders, same sizes -- so
 * one table serves them all.
 */
/*
 * SHADER ORDER. The shaders are laid end to end in this order and
 * g_shader_offset[n] is the running sum of the sizes before shader n, so
 * g_shader_offset[0] = 0, [1] = size of shader 0, [2] = [1] + size of shader 1.
 * The selectors below pick a shader by this index, so the address is one
 * table read and no shift.
 */
static const UBYTE g_shader_variant[] =
{
	V3D_SHADER_VARIANT_VERTEX_TEXTURED,                        /*   0 */
	V3D_SHADER_VARIANT_COORDINATE_TEXTURED,                    /*   1 */
	V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED,                    /*   2 */
	V3D_SHADER_VARIANT_VERTEX_SMOOTH,                          /*   3 */
	V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_SMOOTH,             /*   4 */
	V3D_SHADER_VARIANT_VERTEX_SMOOTH_TEXTURED,                 /*   5 */
	V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH,               /*   6 */
	V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_FOG,                /*   7 */
	V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_ALPHATEST,          /*   8 */
	V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_FOG,                  /*   9 */
	V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_ALPHATEST,            /*  10 */
	V3D_SHADER_VARIANT_VERTEX_MULTITEXTURE,                    /*  11 */
	V3D_SHADER_VARIANT_FRAGMENT_MULTITEXTURE,                  /*  12 */
	V3D_SHADER_VARIANT_COORDINATE_CLIPSPACE,                   /*  13 */
	V3D_SHADER_VARIANT_VERTEX_SMOOTH_TEXTURED_CLIPSPACE,       /*  14 */
	V3D_SHADER_VARIANT_VERTEX_MULTITEXTURE_CLIPSPACE,          /*  15 */
	V3D_SHADER_VARIANT_FRAGMENT_MULTITEXTURE_DECAL,            /*  16 */
	V3D_SHADER_VARIANT_FRAGMENT_MULTITEXTURE_REPLACE,          /*  17 */
	V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_ALPHATEST_GREATER,  /*  18 */
	V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_ALPHATEST_GREATER,    /*  19 */
	V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_COLORMOD,             /*  20 */
	V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_ALPHATEST_GREATER, /*  21 */
	V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_ALPHATEST,     /*  22 */
	V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_ALPHATEST_NEVER,    /*  23 */
	V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_ALPHATEST_NEVER,      /*  24 */
	V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_ALPHATEST_NEVER, /*  25 */
	V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_ALPHATEST_LESS,     /*  26 */
	V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_ALPHATEST_LESS,       /*  27 */
	V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_ALPHATEST_LESS, /*  28 */
	V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_ALPHATEST_EQUAL,    /*  29 */
	V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_ALPHATEST_EQUAL,      /*  30 */
	V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_ALPHATEST_EQUAL, /*  31 */
	V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_ALPHATEST_LEQUAL,   /*  32 */
	V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_ALPHATEST_LEQUAL,     /*  33 */
	V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_ALPHATEST_LEQUAL, /*  34 */
	V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_ALPHATEST_NOTEQUAL, /*  35 */
	V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_ALPHATEST_NOTEQUAL,   /*  36 */
	V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_ALPHATEST_NOTEQUAL, /*  37 */
	V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_FOG_ALPHATEST,      /*  38 */
	V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_FOG_ALPHATEST,        /*  39 */
	V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_FOG_ALPHATEST_GREATER, /*  40 */
	V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_FOG_ALPHATEST_GREATER, /*  41 */
	V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_FOG_ALPHATEST_LESS, /*  42 */
	V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_FOG_ALPHATEST_LESS,   /*  43 */
	V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_FOG_ALPHATEST_EQUAL, /*  44 */
	V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_FOG_ALPHATEST_EQUAL,  /*  45 */
	V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_FOG_ALPHATEST_LEQUAL, /*  46 */
	V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_FOG_ALPHATEST_LEQUAL, /*  47 */
	V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_FOG_ALPHATEST_NOTEQUAL, /*  48 */
	V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_FOG_ALPHATEST_NOTEQUAL, /*  49 */
	V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_FOG_ALPHATEST_NEVER, /*  50 */
	V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_FOG_ALPHATEST_NEVER,  /*  51 */
	V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_SMOOTH_FOG,         /*  52 */
	V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_FOG,           /*  53 */
	V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_FOG_ALPHATEST, /*  54 */
	V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_FOG_ALPHATEST_GREATER, /*  55 */
	V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_FOG_ALPHATEST_LESS, /*  56 */
	V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_FOG_ALPHATEST_EQUAL, /*  57 */
	V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_FOG_ALPHATEST_LEQUAL, /*  58 */
	V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_FOG_ALPHATEST_NOTEQUAL, /*  59 */
	V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_FOG_ALPHATEST_NEVER, /*  60 */
	V3D_SHADER_VARIANT_FRAGMENT_MULTITEXTURE_FOG,              /*  61 */
	V3D_SHADER_VARIANT_FRAGMENT_MULTITEXTURE_DECAL_FOG,        /*  62 */
	V3D_SHADER_VARIANT_FRAGMENT_MULTITEXTURE_REPLACE_FOG,      /*  63 */
	V3D_SHADER_VARIANT_VERTEX_LIT,                             /*  64 */
	V3D_SHADER_VARIANT_VERTEX_LIT_TEXTURED,                    /*  65 */
	V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_POINT_SMOOTH,       /*  66 */
	V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_SMOOTH_POINT_SMOOTH, /*  67 */
	V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_POINT_SMOOTH,         /*  68 */
	V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_POINT_SMOOTH,  /*  69 */
	V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_SMOOTH_ALPHATEST,  /*  70 */
	V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_SMOOTH_ALPHATEST_GREATER,  /*  71 */
	V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_SMOOTH_ALPHATEST_LESS,  /*  72 */
	V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_SMOOTH_ALPHATEST_EQUAL,  /*  73 */
	V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_SMOOTH_ALPHATEST_LEQUAL,  /*  74 */
	V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_SMOOTH_ALPHATEST_NOTEQUAL,  /*  75 */
	V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_SMOOTH_ALPHATEST_NEVER,  /*  76 */
	V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_SMOOTH_FOG_ALPHATEST,  /*  77 */
	V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_SMOOTH_FOG_ALPHATEST_GREATER,  /*  78 */
	V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_SMOOTH_FOG_ALPHATEST_LESS,  /*  79 */
	V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_SMOOTH_FOG_ALPHATEST_EQUAL,  /*  80 */
	V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_SMOOTH_FOG_ALPHATEST_LEQUAL,  /*  81 */
	V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_SMOOTH_FOG_ALPHATEST_NOTEQUAL,  /*  82 */
	V3D_SHADER_VARIANT_FRAGMENT_UNTEXTURED_SMOOTH_FOG_ALPHATEST_NEVER,  /*  83 */
	V3D_SHADER_VARIANT_VERTEX_LIT_REALW,                        /*  84 */
	V3D_SHADER_VARIANT_VERTEX_LIT_MULTITEXTURE,                 /*  85 */
	V3D_SHADER_VARIANT_FRAGMENT_LIT_MULTITEXTURE,               /*  86 */
	V3D_SHADER_VARIANT_VERTEX_LIT_COLORMATERIAL,                  /*  87 */
	V3D_SHADER_VARIANT_VERTEX_LIT_TEXTURED_COLORMATERIAL,         /*  88 */
	V3D_SHADER_VARIANT_VERTEX_LIT_REALW_COLORMATERIAL,            /*  89 */
	V3D_SHADER_VARIANT_VERTEX_LIT_MULTITEXTURE_COLORMATERIAL,     /*  90 */
	V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_COLORMOD_ENVADD,         /*  91 */
	V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_COLORMOD_ENVBLEND,       /*  92 */
	V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_ENVADD,           /*  93 */
	V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_ENVBLEND,         /*  94 */
	V3D_SHADER_VARIANT_VERTEX_BESWAP,                             /*  95 */
	V3D_SHADER_VARIANT_COORDINATE_BESWAP,                         /*  96 */
	V3D_SHADER_VARIANT_FRAGMENT_MULTITEXTURE_ADD,                 /*  97 */
	V3D_SHADER_VARIANT_FRAGMENT_MULTITEXTURE_ADD_FOG,             /*  98 */
	V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_COLORMOD_ENVDECAL,       /*  99 */
	V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_ENVDECAL,         /* 100 */
	V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_ENVADD_ALPHATEST,        /* 101 */
	V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_ENVADD_ALPHATEST_GREATER,  /* 102 */
	V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_ENVADD_ALPHATEST_LESS,   /* 103 */
	V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_ENVADD_ALPHATEST_EQUAL,  /* 104 */
	V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_ENVADD_ALPHATEST_LEQUAL, /* 105 */
	V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_ENVADD_ALPHATEST_NOTEQUAL, /* 106 */
	V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_ENVADD_ALPHATEST_NEVER,  /* 107 */
	V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_ENVADD_ALPHATEST, /* 108 */
	V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_ENVADD_ALPHATEST_GREATER,  /* 109 */
	V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_ENVADD_ALPHATEST_LESS,     /* 110 */
	V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_ENVADD_ALPHATEST_EQUAL,    /* 111 */
	V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_ENVADD_ALPHATEST_LEQUAL,   /* 112 */
	V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_ENVADD_ALPHATEST_NOTEQUAL, /* 113 */
	V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_ENVADD_ALPHATEST_NEVER,    /* 114 */
	V3D_SHADER_VARIANT_VERTEX_MULTITEXTURE_COLOUR,                         /* 115 */
	V3D_SHADER_VARIANT_FRAGMENT_MULTITEXTURE_COLOUR_ALPHATEST_GREATER,     /* 116 */
	V3D_SHADER_VARIANT_FRAGMENT_MULTITEXTURE_ALPHATEST_GREATER,            /* 117 */
	/* The multi-light shaders, in enum order and together: the selection names
	 * them by variant (slot n holds variant n from the byte-swap pair on). */
	V3D_SHADER_VARIANT_VERTEX_LIT_N2,                             /* 118 */
	V3D_SHADER_VARIANT_VERTEX_LIT_N4,                             /* 119 */
	V3D_SHADER_VARIANT_VERTEX_LIT_N8,                             /* 120 */
	V3D_SHADER_VARIANT_VERTEX_LIT_TEXTURED_N2,                    /* 121 */
	V3D_SHADER_VARIANT_VERTEX_LIT_TEXTURED_N4,                    /* 122 */
	V3D_SHADER_VARIANT_VERTEX_LIT_TEXTURED_N8,                    /* 123 */
	V3D_SHADER_VARIANT_VERTEX_LIT_TEXTURED_SEPSPEC,               /* 124 */
	V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_SEPSPEC,          /* 125 */
	V3D_SHADER_VARIANT_VERTEX_LIT_SPOT_N2,                        /* 126 */
	V3D_SHADER_VARIANT_VERTEX_LIT_SPOT_N4,                        /* 127 */
	V3D_SHADER_VARIANT_VERTEX_LIT_SPOT_N8,                        /* 128 */
	V3D_SHADER_VARIANT_VERTEX_LIT_TEXTURED_SPOT_N2,               /* 129 */
	V3D_SHADER_VARIANT_VERTEX_LIT_TEXTURED_SPOT_N4,               /* 130 */
	V3D_SHADER_VARIANT_VERTEX_LIT_TEXTURED_SPOT_N8,               /* 131 */
	V3D_SHADER_VARIANT_VERTEX_SMOOTH_SKIN,                        /* 132 */
	V3D_SHADER_VARIANT_VERTEX_SMOOTH_TEXTURED_SKIN,               /* 133 */
	V3D_SHADER_VARIANT_COORDINATE_SKIN,                           /* 134 */
	V3D_SHADER_VARIANT_VERTEX_LIT_LOCAL_N2,                       /* 135 */
	V3D_SHADER_VARIANT_VERTEX_LIT_LOCAL_N4,                       /* 136 */
	V3D_SHADER_VARIANT_VERTEX_LIT_LOCAL_N8,                       /* 137 */
	V3D_SHADER_VARIANT_VERTEX_LIT_TEXTURED_LOCAL_N2,              /* 138 */
	V3D_SHADER_VARIANT_VERTEX_LIT_TEXTURED_LOCAL_N4,              /* 139 */
	V3D_SHADER_VARIANT_VERTEX_LIT_TEXTURED_LOCAL_N8,              /* 140 */
	V3D_SHADER_VARIANT_VERTEX_LIT_REALW_SPOT_N2,                  /* 141 */
	V3D_SHADER_VARIANT_VERTEX_LIT_REALW_SPOT_N4,                  /* 142 */
	V3D_SHADER_VARIANT_VERTEX_LIT_REALW_SPOT_N8,                  /* 143 */
	V3D_SHADER_VARIANT_VERTEX_LIT_REALW_LOCAL_N2,                 /* 144 */
	V3D_SHADER_VARIANT_VERTEX_LIT_REALW_LOCAL_N4,                 /* 145 */
	V3D_SHADER_VARIANT_VERTEX_LIT_REALW_LOCAL_N8,                 /* 146 */
	V3D_SHADER_VARIANT_VERTEX_LIT_MULTITEXTURE_SPOT_N2,           /* 147 */
	V3D_SHADER_VARIANT_VERTEX_LIT_MULTITEXTURE_SPOT_N4,           /* 148 */
	V3D_SHADER_VARIANT_VERTEX_LIT_MULTITEXTURE_SPOT_N8,           /* 149 */
	V3D_SHADER_VARIANT_VERTEX_LIT_MULTITEXTURE_LOCAL_N2,          /* 150 */
	V3D_SHADER_VARIANT_VERTEX_LIT_MULTITEXTURE_LOCAL_N4,          /* 151 */
	V3D_SHADER_VARIANT_VERTEX_LIT_MULTITEXTURE_LOCAL_N8,          /* 152 */
};

/* EXACTLY ONE ENTRY PER VARIANT, checked by the compiler: a table one short
 * would leave a zero (slot 0's shader uploaded twice and selected in its
 * place), one long would write past g_shader_offset. An array of negative
 * size is the C89 way to stop the build on a false condition. */
typedef char g_shader_variant_count_check[(sizeof(g_shader_variant) == V3D_MAX_SHADER_VARIANTS) ? 1 : -1];

/* FROM THE BYTE-SWAP PAIR ON, SLOT n HOLDS VARIANT n (only slots 3..8 are
 * permuted), so the selectors name the appended shaders by their enum value
 * instead of a slot number: a number written for one order of appends points
 * at another shader once a second append lands first, a name cannot.
 * gl_EnsureShaders checks the correspondence once, before anything uses it. */
#define V3D_SLOT(variant) (variant)
/* The skinned twin of the smooth vertex shader (slot 3) or its textured one (5). */
#define d_SKIN_SLOT(tex) ((tex) ? V3D_SLOT(V3D_SHADER_VARIANT_VERTEX_SMOOTH_TEXTURED_SKIN) \
                                : V3D_SLOT(V3D_SHADER_VARIANT_VERTEX_SMOOTH_SKIN))

static ULONG g_shader_offset[V3D_MAX_SHADER_VARIANTS];   /* byte offset of each shader */

/*
 * ONE ASSEMBLY AT A TIME. The pool and the assembler's scratch are file
 * statics (v3d_assembler.c), and gl_EnsureShaders runs on a context's FIRST
 * DRAW, not at its creation, outside any lock the shell takes for it. Two
 * programs drawing for the first time together would assemble into the same
 * pool, and the second's v3d_assemble_builtin_shaders would free it under the
 * first (and both would garble the shared assembler statics). So
 * assemble, upload and free hold this semaphore. It is made on first use:
 * Forbid covers only that InitSemaphore, never the assembly itself.
 */
static struct SignalSemaphore s_shader_sem;
static volatile int s_shader_sem_made;

static void d_ShaderLock(struct ExecBase* SysBase)
{
	if (!s_shader_sem_made)
	{
		Forbid();
		if (!s_shader_sem_made)
		{
			InitSemaphore(&s_shader_sem);
			s_shader_sem_made = 1;
		}
		Permit();
	}
	ObtainSemaphore(&s_shader_sem);
}

/* The same lock, for the extended path's run-time assembly (drawext.c):
 * obtain non-zero takes it, zero releases it. Its own code, not a call of
 * d_ShaderLock, which the emitter has inlined through gl_EnsureShaders. */
void mglv3d_ShaderSem(struct ExecBase* SysBase, int obtain)
{
	if (!obtain)
	{
		ReleaseSemaphore(&s_shader_sem);
		return;
	}
	if (!s_shader_sem_made)
	{
		Forbid();
		if (!s_shader_sem_made)
		{
			InitSemaphore(&s_shader_sem);
			s_shader_sem_made = 1;
		}
		Permit();
	}
	ObtainSemaphore(&s_shader_sem);
}

static int gl_EnsureShadersLocked(GLcontext context)
{
	V3DContext* backend = &context->backend;
	ULONG total = 0;
	int i;

	/* Again, under the lock: two tasks drawing into the same context may both
	 * have seen it unset, and the first has assembled and uploaded since. */
	if (backend->shaders_ready)
		return 0;

	D(("gl_EnsureShaders: assembling and validating shaders\n"));

	/* See V3D_SLOT: a table whose appended entries are out of enum order
	 * would select wrong shaders everywhere; refuse it here, once. Before the
	 * assembly: the check reads only the const table, and a refusal after it
	 * would have to free the pool. */
	for (i = V3D_SHADER_VARIANT_VERTEX_BESWAP; i < V3D_MAX_SHADER_VARIANTS; i++)
		if (g_shader_variant[i] != i)
		{
			E(("gl_EnsureShaders: shader slot %ld does not hold variant %ld\n", (LONG)i, (LONG)i));
			return -1;
		}

	if (!v3d_assemble_builtin_shaders(&context->device))
	{
		D(("gl_EnsureShaders: v3d_assemble_builtin_shaders failed\n"));
		return -1;
	}

	/*
	 * THE LAYOUT IS COMPUTED, NOT LITERAL. The shaders are laid end to end and
	 * each one's offset is recorded in g_shader_offset, which BOTH this upload
	 * and every selector read. They cannot disagree: there is one number per
	 * shader, not two literals that have to be kept equal by hand. Nothing
	 * imposes a per-shader stride, so nothing caps a shader's length below the
	 * host capacity, and the allocation is exactly what the code needs.
	 *
	 * Alignment comes free: the shader record holds the address >> 3, and every
	 * offset here is a sum of whole 8-byte instructions.
	 */
	for (i = 0; i < V3D_MAX_SHADER_VARIANTS; i++)
	{
		g_shader_offset[i] = total;
		total += (ULONG)v3d_shader_variants[g_shader_variant[i]].numInstructions * 8;
	}

	if (v3d_mem_alloc(&context->device, &backend->shader_code_mem, total) < 0)
	{
		D(("gl_EnsureShaders: v3d_mem_alloc failed for %ld bytes\n", (LONG)total));
		v3d_free_builtin_shaders(&context->device);
		return -2;
	}
	/* No explicit memset here -- v3d_mem_alloc's own AllocVec call already
	 * uses MEMF_CLEAR, so this memory arrives pre-zeroed. */

	for (i = 0; i < V3D_MAX_SHADER_VARIANTS; i++)
	{
		const V3DAssembledShader* s = &v3d_shader_variants[g_shader_variant[i]];
		v3d_u64* dst = (v3d_u64*)((ULONG)backend->shader_code_mem.hostptr + g_shader_offset[i]);
		int k;

		for (k = 0; k < s->numInstructions; k++)
			dst[k] = byteswap64(s->instructions[k]);
	}
	/* The host copy has done its job: the GPU's is the one every draw uses,
	 * so the pool goes now rather than staying for the library's life. */
	v3d_free_builtin_shaders(&context->device);

	{
		struct ExecBase* const SysBase = context->device.sysbase;
		ULONG len = (ULONG)backend->shader_code_mem.size;
		CachePreDMA(backend->shader_code_mem.hostptr, &len, 0);
	}

	backend->shaders_ready = TRUE;
	D(("gl_EnsureShaders: OK, %ld variants in %ld bytes (was 114 x 1024 = 116736), code_mem=%08lx\n",
	   (LONG)V3D_MAX_SHADER_VARIANTS, (LONG)total, (ULONG)backend->shader_code_mem.hostptr));
	return 0;
}

static int gl_EnsureShaders(GLcontext context)
{
	struct ExecBase* const SysBase = context->device.sysbase;
	int rc;

	if (context->backend.shaders_ready)
		return 0;

	d_ShaderLock(SysBase);
	rc = gl_EnsureShadersLocked(context);
	ReleaseSemaphore(&s_shader_sem);
	return rc;
}

/*
 * The shader state record, its attribute-record descriptors and the vertex
 * data for `count` vertices -- named by `indices`, into
 * context->VertexBuffer -- are built per draw call, bound with glShaderState
 * and drawn with the primitive-list packet below.
 *
 * The state record is rebuilt fresh on every draw call rather than cached
 * across the draw calls of a frame: glShaderStateAttributeRecord's
 * own ordering constraint -- attribute records must immediately follow
 * their state record in the CL -- means a cached state record's attribute
 * data would need a FIXED vertex-buffer address, which a new glBegin/glEnd's
 * fresh vertex data cannot reuse anyway.
 */

static void gl_EnsureDrawState(GLcontext context)
{
	V3DContext* backend = &context->backend;

	if (backend->draw_state_configured)
		return;

	/* MESA-exact: CLIP_WINDOW and the viewport group are per
	 * draw (gl_EmitPrimitiveV3D / gl_EmitCullBlendState, dirty-cached), and
	 * this function is called after the first draw's blend group so that the
	 * per-pass residue left here (BLEND_CONSTANT_COLOR, the ZERO_ALL flags,
	 * TF specs, OQ, SAMPLE_STATE, VCM_CACHE_SIZE)
	 * lands exactly where MESA's first draw emits it (v3dx_emit.c:569-703).
	 *
	 * CfgBits and the blend-config packets are NOT here: their effp/erfp/cp
	 * (cull-face) and be (blend-enable) bits have to vary per draw call
	 * within a single frame, so they are rebuilt from live GL state in
	 * gl_EmitCullBlendState instead. This function keeps only what does not
	 * vary within a pass. */

	/* POINT_SIZE and LINE_WIDTH are NOT here: glPointSize and glLineWidth are
	 * ordinary GL state that applies to every primitive issued after them, so
	 * a once-per-pass value would give a pass whichever size happened to be
	 * live at its first draw. They are emitted per draw from
	 * gl_EmitCullBlendState, dirty-cached so an unchanged value costs a float
	 * compare and no CL bytes. MESA sends POINT_SIZE on every draw on ver==42
	 * anyway (v3dx_emit.c:429-434, a binner-FIFO erratum workaround that needs
	 * "any CLE command" per draw).
	 *
	 * ColorWriteMasks is NOT here either, for the same reason as CfgBits:
	 * glColorMask can be toggled more than once within a single frame, so a
	 * once-per-pass value would only ever reflect whichever call happened to
	 * be active when the first draw of the pass ran. It is emitted per draw
	 * call from gl_EmitCullBlendState. */
	BlendConstantColor(backend, 0, 0, 0, 0);
	DoCommand(backend, v3d_OP_ZERO_ALL_FLAT_SHADE_FLAGS);
	DoCommand(backend, v3d_OP_ZERO_ALL_NON_PERSPECTIVE_FLAGS);
	DoCommand(backend, v3d_OP_ZERO_ALL_CENTROID_FLAGS);
	TransformFeedbackSpecs(backend, FALSE, 0);
	OcclusionQueryCounter(backend, 0);
	SampleState(backend, 1.0, 0xF);
	/* Once per pass. MESA instead sends VCM_CACHE_SIZE before every
	 * GL_SHADER_STATE, with the VS input segment folded to 1 (v3dx_draw.c:865,
	 * vir.c:837); this driver sends (4,4) once per pass. */
	VCMCacheSize(backend, 4, 4);

	backend->draw_state_configured = TRUE;
	D(("gl_EnsureDrawState: configured per-pass residue\n"));
}

/* MESA-style dirty caching of per-draw state packets. MESA emits each of
 * these only when its dirty flag is set (v3dx_emit.c). One last-emitted copy
 * per packet type, invalidated by g_v3d_cl_generation at every pass start, so
 * nothing can outlive the CL it was written into (the counter is bumped
 * wherever a CL is restarted, including the mid-frame intermediate pass).
 *
 * NOT cached, on purpose, because MESA does not: GL_SHADER_STATE (a fresh
 * record every draw under immediate-mode submission) and the primitives.
 * VCM_CACHE_SIZE is per pass (gl_EnsureDrawState).
 *
 * Field order: 32-bit fields first, then the UWORDs, then the UBYTEs. v3d_hw.h's
 * #pragma pack(push,1) is still in force here, so interleaving them would leave
 * ints at odd offsets, which GCC reads with byte loads. */
typedef struct
{
	v3d_u32 gen;
	int   cfg_valid;
	int   do_valid;
	float do_f, do_u;
	int   ps_valid;
	float ps;
	int   lw_valid;
	float lw;
	int   vp_valid;
	int   cw_valid;
	int   bl_valid;
	int   cwm_valid;
	int   cwm;
	int   fs_valid;
	v3d_u32 fs_mask;
	UWORD vp_sx, vp_sy, vp_ax, vp_ay;
	UWORD cw_l, cw_b, cw_w, cw_h;
	UBYTE cfg_effp, cfg_erfp, cfg_cp, cfg_edo, cfg_dtf, cfg_zue, cfg_eze, cfg_ezue, cfg_be, cfg_wf;
	UBYTE bl_on, bl_src, bl_dst, bl_eq, bl_asrc, bl_adst, bl_aeq;
} mglv3d_dedup_cache;

static mglv3d_dedup_cache s_dd = { 0xFFFFFFFFUL };

/* Resets every entry when the CL generation moved: one compare per draw. */
static void dd_sync(void)
{
	extern v3d_u32 g_v3d_cl_generation;

	if (s_dd.gen != g_v3d_cl_generation)
	{
		s_dd.gen = g_v3d_cl_generation;
		s_dd.cfg_valid = 0;
		s_dd.do_valid  = 0;
		s_dd.vp_valid  = 0;
		s_dd.cw_valid  = 0;
		s_dd.bl_valid  = 0;
		s_dd.cwm_valid = 0;
		s_dd.ps_valid  = 0;
		s_dd.lw_valid  = 0;
		s_dd.fs_valid  = 0;
	}
}

/*
 * GL_CULL_FACE + GL_BLEND. Called fresh from gl_EmitPrimitiveV3D every draw
 * call, unlike gl_EnsureDrawState above, which only fires once per pass --
 * an application may toggle either around individual draw calls.
 *
 * effp/erfp/cp mapping cross-checked against MESA's real, currently-
 * shipping V3D Vulkan driver (v3dvx_cmd_buffer.c, v3d_X_cmd_buffer_emit_
 * viewport-equivalent -- the cull-mode/front-face block that fills in
 * v3d_cfg_bits), not guessed at, per this project's own hard constraint
 * on CLE-adjacent hardware behavior:
 *
 *   config.enable_forward_facing_primitive = !(cull_mode & FRONT_BIT);
 *   config.enable_reverse_facing_primitive = !(cull_mode & BACK_BIT);
 *   config.clockwise_primitives = front_face == COUNTER_CLOCKWISE;
 *     -- MESA's own comment on this last line: "Seems like the hardware
 *     is backwards regarding this setting..." -- i.e. this is a real,
 *     confirmed hardware quirk (cp=TRUE when the API's front face is
 *     CCW), not an arbitrary choice; matched here exactly rather than
 *     "fixed" to look more intuitive.
 *
 * GL_FRONT culls forward-facing (front) primitives -> effp=FALSE.
 * GL_BACK culls reverse-facing (back) primitives -> erfp=FALSE.
 * GL_FRONT_AND_BACK culls both -> both FALSE (culls everything, a
 * legal/real GL_FRONT_AND_BACK result). CullFace_State GL_FALSE, the
 * default, keeps both TRUE.
 *
 * blend_enable (be) comes straight from context->Blend_State. The
 * smooth/multitextured/textured/multitex_env arguments are not read here:
 * they describe the draw shape, which nothing in this function branches on;
 * the callers pass what they already have.
 * BlendEnables/BlendCfg carry the real v3d_blend_factor values GLBlendFunc/
 * glBlendFuncSeparate store in blend_srcmode/blend_dstmode and the
 * equations glBlendEquation stores (others.c). mask=0x0F (all 4 possible
 * render target slots, per MESA's own gallium driver convention for the
 * non-independent-blend case, v3dx_state.c/v3dx_emit.c --
 * V3D_MAX_RENDER_TARGETS is a FIXED hardware maximum of 4 for V3D 4.2, not
 * "however many targets this app uses"). When blending is disabled,
 * BlendEnables(mask=0) is still emitted (matches MESA's own "always emit,
 * mask=0 means off" pattern) rather than skipped, keeping the CL packet
 * stream shape consistent. */

/*
 * GL_FLAT IN THE HARDWARE, for a draw with per-vertex colours whose
 * triangles take different provoking colours (d_FlatHw). The smooth shaders
 * read the colour as varyings -- s,t,r,g,b,a textured, r,g,b,a untextured
 * (d_BuildShaderRecord's varying counts) -- and FLAT_SHADE_FLAGS makes the
 * marked varyings take the provoking vertex's value instead of interpolating
 * it; with direct3d_provoking_vertex off that is the LAST vertex of each
 * triangle, GL's rule for triangles, strips and fans. While
 * g_mglv3d_flat_hw is set, gl_EmitPrimitiveV3DEx marks the colour varyings
 * of a smooth single-textured or untextured draw; otherwise none are (every
 * pass starts with ZERO_ALL_FLAT_SHADE_FLAGS, gl_EnsureDrawState). Mesa
 * emits the same packet for a flat-shaded colour input (v3dx_emit.c,
 * emit_varying_flags): offset 0, lower varyings unchanged, higher zeroed.
 */
int g_mglv3d_flat_hw = 0;

/* A triangle draw in the hardware's polygon mode (d_SkinDraw): 1 drawn as
 * its wireframe, 2 as its point fill -- CFG_BITS' Direct3D wireframe
 * triangles and point-fill bits, which MESA sets for a GL_LINE or GL_POINT
 * polygon mode (v3dx_emit.c). The triangles are culled by their facing
 * first. 0 for every other draw. */
int g_mglv3d_wire_hw = 0;

/* Set by d_FlatHw: the flags may differ from what the next draw needs, so the
 * emitter syncs them (d_SyncFlatShade), until a draw has put them back to
 * zero. Every other draw tests this one word: the sync as a call per draw
 * cost GLQuake 1.5-2 %. */
static int s_flat_fs = 0;

/* Packet 98, written as the hardware reads it: the opcode, then one
 * little-endian word -- varying offset (bits 0-3), the actions for the lower
 * (4-5) and higher (6-7) numbered varyings, the flags for varyings 0..23 (8-31). */
static void d_FlatShadeFlags(V3DContext *backend, v3d_u32 mask)
{
	v3d_u8 *p;
	v3d_u32 w;

	if (mask == 0)
	{
		DoCommand(backend, v3d_OP_ZERO_ALL_FLAT_SHADE_FLAGS);
		return;
	}
	p = (v3d_u8 *)v3d_buffer_claim_memory(backend->current_buf, 5);
	if (p == NULL)
		return;
	w = (mask << 8) | ((v3d_u32)V3D_VARYING_FLAGS_ACTION_ZEROED << 6)
	    | ((v3d_u32)V3D_VARYING_FLAGS_ACTION_UNCHANGED << 4);
	p[0] = (v3d_u8)v3d_OP_FLAT_SHADE_FLAGS;
	p[1] = (v3d_u8)w;
	p[2] = (v3d_u8)(w >> 8);
	p[3] = (v3d_u8)(w >> 16);
	p[4] = (v3d_u8)(w >> 24);
}

/* The flags this draw needs, sent when they differ from the last sent in this
 * pass. Out of line and noinline: gl_EmitPrimitiveV3DExOne holds the vertex
 * packing loops, and this block inlined there cost 13 % on 1000 cubes a frame
 * (P3DTest cubes) although it never ran beyond its compare. */
static __attribute__((noinline)) void d_SyncFlatShade(V3DContext *backend, v3d_u32 fm)
{
	dd_sync();
	if (!s_dd.fs_valid || s_dd.fs_mask != fm)
	{
		d_FlatShadeFlags(backend, fm);
		s_dd.fs_valid = 1;
		s_dd.fs_mask  = fm;
	}
	if (fm == 0)
		s_flat_fs = 0;
}

/* A 16-bit target (Target565) has no alpha, so GL reads its destination alpha
 * as 1 (GL_ALPHA_BITS 0) -- but the tile buffer is RGBA8 and holds whatever
 * alpha the fragments wrote, which the hardware's DSTALPHA factors would
 * read. The factors as they are with destination alpha 1: DSTALPHA is ONE,
 * INVDSTALPHA ZERO, and SRC_ALPHA_SATURATE's colour factor min(As, 1 - Ad)
 * ZERO. The alpha channel's own factors are left: it is not stored. Out of
 * line: gl_EmitCullBlendState is inlined into the vertex-packing emitter,
 * where code that a 32-bit target never runs would still cost. */
static __attribute__((noinline)) UBYTE gl_BlendNoDstAlpha(UBYTE f, int colour_src)
{
	if (f == V3D_BLEND_FACTOR_DSTALPHA)
		return V3D_BLEND_FACTOR_ONE;
	if (f == V3D_BLEND_FACTOR_INVDSTALPHA)
		return V3D_BLEND_FACTOR_ZERO;
	if (colour_src && f == V3D_BLEND_FACTOR_SRCALPHASATURATE)
		return V3D_BLEND_FACTOR_ZERO;
	return f;
}

/* vp_sx..vp_ay: the viewport packets' UWORDs, (UWORD)(sx/sy/ax/ay * 2.0f),
 * computed by gl_EmitPrimitiveV3DEx together with the ClipWindow rectangle. */
static void gl_EmitCullBlendState(GLcontext context, GLboolean smooth, GLboolean multitextured, GLboolean textured, int multitex_env,
                                  UWORD vp_sx, UWORD vp_sy, UWORD vp_ax, UWORD vp_ay, UBYTE primType)
{
	V3DContext* backend = &context->backend;
	GLboolean effp, erfp, cp, be;
	UBYTE dtf, zue, wf;
	UBYTE bsrc, bdst;

	if (context->CullFace_State == GL_TRUE)
	{
		effp = (context->CurrentCullFace == GL_FRONT || context->CurrentCullFace == GL_FRONT_AND_BACK) ? GL_FALSE : GL_TRUE;
		erfp = (context->CurrentCullFace == GL_BACK  || context->CurrentCullFace == GL_FRONT_AND_BACK) ? GL_FALSE : GL_TRUE;
	}
	else
	{
		effp = GL_TRUE;
		erfp = GL_TRUE;
	}
	/* MESA (v3dx_emit.c): points and lines are discarded unless
	 * forward-facing primitives are enabled, and GL culls polygons alone. */
	if ((primType & 15) < V3D_PRIM_TRIANGLES)
		effp = GL_TRUE;
	wf = ((primType & 15) >= V3D_PRIM_TRIANGLES) ? (UBYTE)g_mglv3d_wire_hw : 0;
	/* DrawCPFace is GL_CCW for the window and GL_CW for a framebuffer object,
	 * whose unflipped Y reverses every triangle's winding on screen. */
	cp = (context->CurrentFrontFace == context->DrawCPFace) ? GL_TRUE : GL_FALSE;

	/* Every blended draw goes to the fixed-function hardware blend. */
	be = (context->Blend_State == GL_TRUE) ? GL_TRUE : GL_FALSE;

	/* Depth test function straight from GLDepthFunc (context->backend.zmode).
	 * With GL_DEPTH_TEST off the compare is ALWAYS, as GL specifies. */
	dtf = (context->DepthTestEff == GL_TRUE) ? (UBYTE)context->backend.zmode : V3D_COMPARE_FUNC_ALWAYS;

	/* MESA-exact: z_updates_enable = depth test on AND glDepthMask on
	 * (v3dx_emit.c, config.z_updates_enable = zsa->base.depth_writemask
	 * inside the depth_enabled gate). */
	zue = (context->DepthTestEff == GL_TRUE && context->DepthMask == GL_TRUE) ? TRUE : FALSE;

	{
		int colormask = (context->ColorMaskR ? 0 : 0x1) |
		                (context->ColorMaskG ? 0 : 0x2) |
		                (context->ColorMaskB ? 0 : 0x4) |
		                (context->ColorMaskA ? 0 : 0x8);
		/* MESA-style dedup (see mglv3d_dedup_cache above). */
		dd_sync();

		/* POINT_SIZE and LINE_WIDTH, per draw. glPointSize and glLineWidth
		 * apply to every primitive issued after them, so a value set between
		 * two draws of one pass has to reach the second. Dirty-cached: a
		 * program that sets the size once pays one float compare per draw and
		 * emits nothing. */
		if (!s_dd.ps_valid || s_dd.ps != context->CurrentPointSize)
		{
			PointSize(backend, context->CurrentPointSize);
			s_dd.ps = context->CurrentPointSize;
			s_dd.ps_valid = 1;
		}
		if (!s_dd.lw_valid || s_dd.lw != context->CurrentLineWidth)
		{
			LineWidth(backend, context->CurrentLineWidth);
			s_dd.lw = context->CurrentLineWidth;
			s_dd.lw_valid = 1;
		}

		/* eze (early_z_enable) and ezue (early_z_updates_enable) share
		 * one condition, matching MESA's gallium driver (v3dx_emit.c),
		 * which inside its depth_enabled gate sets
		 * `config.early_z_enable = config.early_z_updates_enable;`. The
		 * one case where they differ is handled below. */
		{
			/* Accumulate this draw's early-Z direction into the frame's,
			 * MESA's v3d_update_job_ez (v3dx_draw.c) -- see ez_state's own
			 * comment (v3d_context.h) for the model. The direction itself is
			 * NOT derived here: depth_ez_dir is cached and only recomputed
			 * when glDepthFunc or GL_DEPTH_TEST changes, because deriving it
			 * per draw is real cost for a byte-identical packet. This is the
			 * hot path.
			 *
			 * The `draw_ez != ez_state` test is the fast path and carries the
			 * whole steady state: once the frame has settled on a direction
			 * and every draw agrees, this is ONE comparison and nothing else
			 * runs. The body only executes when a draw genuinely disagrees
			 * with the frame so far, which is rare. */
			UBYTE eze_ezue;
			{
				V3DContext* bk = &context->backend;
				UBYTE draw_ez = bk->depth_ez_dir;

				if (draw_ez != bk->ez_state)
				{
					if (draw_ez == V3D_EZ_DISABLED)
					{
						bk->ez_state = V3D_EZ_DISABLED;
					}
					else if (draw_ez != V3D_EZ_UNDECIDED)
					{
						if (bk->ez_state == V3D_EZ_UNDECIDED)
						{
							bk->ez_state = draw_ez;
							/* Latch the first decided direction -- that, not
							 * the running state, configures the frame's
							 * packet, so a frame conflicting later keeps the
							 * direction its early draws used. */
							if (bk->first_ez_state == V3D_EZ_UNDECIDED)
								bk->first_ez_state = draw_ez;
						}
						else
						{
							/* Two directions in one frame: V3D has only one,
							 * so the frame gives up early-Z from here on. */
							bk->ez_state = V3D_EZ_DISABLED;
						}
					}
					/* draw_ez UNDECIDED against a decided frame: compatible
					 * with either direction, so it changes nothing. */
				}

				eze_ezue = (context->DepthTestEff == GL_TRUE
				            && bk->ez_state != V3D_EZ_DISABLED) ? TRUE : FALSE;
			}

			/* Hardware depth offset, MESA-exact: for a draw with polygon
			 * offset MESA sets CFG_BITS.enable_depth_offset and emits
			 * DEPTH_OFFSET immediately after CFG_BITS (v3dx_emit.c:299 then
			 * 404-417), followed by POINT_SIZE and LINE_WIDTH (429-440) --
			 * the RASTERIZER group -- then the VIEWPORT group (442-504), then
			 * the blend packets (506-570).
			 *
			 * Plain GL state drives it: glEnable(GL_POLYGON_OFFSET_FILL) +
			 * glPolygonOffset(), or the Amiga-only glEnable(MGL_Z_OFFSET) +
			 * mglSetZOffset(). */
			GLboolean edo_want = (context->PolygonOffsetFill_State == GL_TRUE ||
			                      context->ZOffset_State == GL_TRUE) ? GL_TRUE : GL_FALSE;
			UBYTE edo = edo_want ? TRUE : FALSE;
			float edo_f = 0.0f, edo_u = 0.0f;
			UBYTE ezue = eze_ezue;

			if (edo)
			{
				/* The two entry points carry DIFFERENT quantities.
				 * glPolygonOffset already speaks the packet's language:
				 * `units` in multiples of the minimum resolvable depth
				 * difference -- pass it through. MGLSetZOffset is a DIRECT
				 * [0,1] depth delta (the Warp3D-era convention) and must be
				 * converted into MRD multiples. MGL_ZOFFSET_UNITS_SCALE is
				 * CALIBRATED, NOT DERIVED: it maps a -0.0009 depth delta, the
				 * magnitude that convention uses, onto -2.0 units, the
				 * GL-conventional magnitude.
				 *
				 * CALIBRATED AGAINST the depth-offset verification demo, which
				 * is a magnitude SWEEP, not a pass/fail test: it draws
				 * glPolygonOffset at -1000, -10 and -2 beside
				 * mglSetZOffset(-0.0009) on a real Z tie, and -2.0 is the
				 * smallest GL magnitude that reliably wins it on this
				 * hardware. 2222 is what puts the MGL convention's one
				 * canonical value there.
				 *
				 * DO NOT "FIX" THIS INTO THE DIMENSIONAL CONVERSION. A [0,1]
				 * delta against the hardware's 1/2^24 offset step would scale
				 * by 16777216, turning -0.0009 into -15099 units -- some 7500x
				 * the magnitude the sweep showed is needed, which peels
				 * surfaces apart instead of breaking a tie. The dimensional
				 * answer is right about units and wrong about this API: what
				 * callers pass is the Warp3D knob where -0.0009 means "nudge
				 * it just enough", not a depth delta they computed. */
				#define MGL_ZOFFSET_UNITS_SCALE 2222.0f

				if (context->PolygonOffsetFill_State == GL_TRUE)
				{
					edo_f = context->PolygonOffsetFactor;
					edo_u = context->PolygonOffsetUnits;
				}
				else
				{
					edo_f = 0.0f;
					edo_u = context->ZOffset * MGL_ZOFFSET_UNITS_SCALE;
				}
			}

			/* MESA, v3dx_emit.c:345-360: early_z_updates_enable = (job ez_state
			 * != DISABLED) is set OUTSIDE the depth-test gate and early_z_enable
			 * only inside it, so a depth-off draw in a non-disabled job is
			 * (eze=0, ezue=1) with zue=0. Scoped to exactly those draws:
			 * depth test off AND no z writes. */
			if (context->DepthTestEff != GL_TRUE && !zue)
			{
				ezue = (context->backend.ez_state != V3D_EZ_DISABLED) ? TRUE : FALSE;
			}

			/* CFG_BITS: MESA re-emits on RASTERIZER|ZSA|PRIM_MODE|BLEND dirty,
			 * i.e. when any of these inputs changed; the other arguments are
			 * compile-time constants at this call site. */
			if (!s_dd.cfg_valid ||
			    s_dd.cfg_effp != (UBYTE)effp || s_dd.cfg_erfp != (UBYTE)erfp ||
			    s_dd.cfg_cp   != (UBYTE)cp   || s_dd.cfg_edo  != edo ||
			    s_dd.cfg_dtf  != dtf         || s_dd.cfg_zue  != zue ||
			    s_dd.cfg_eze  != eze_ezue    || s_dd.cfg_ezue != ezue ||
			    s_dd.cfg_be   != (UBYTE)be   || s_dd.cfg_wf   != wf)
			{
				CfgBits(backend, effp, erfp, cp, edo, V3D_LINE_RASTERIZATION_DIAMOND_EXIT, 0, wf != 0,
				        dtf, zue, eze_ezue, ezue, FALSE, be, wf == 2, FALSE);
				s_dd.cfg_valid = 1;
				s_dd.cfg_effp = (UBYTE)effp; s_dd.cfg_erfp = (UBYTE)erfp; s_dd.cfg_cp = (UBYTE)cp;
				s_dd.cfg_edo  = edo;         s_dd.cfg_dtf  = dtf;         s_dd.cfg_zue = zue;
				s_dd.cfg_eze  = eze_ezue;    s_dd.cfg_ezue = ezue;        s_dd.cfg_be  = (UBYTE)be;
				s_dd.cfg_wf   = wf;
			}

			/* MESA's RASTERIZER group, in MESA's order and adjacency: CFG_BITS
			 * -> DEPTH_OFFSET (v3dx_emit.c:404-417). MESA follows with
			 * POINT_SIZE (every draw on ver==42) and LINE_WIDTH; this driver
			 * sends those per draw, dirty-cached.
			 * The order and adjacency are kept because they are MESA's. */
			if (edo &&
			    (!s_dd.do_valid || s_dd.do_f != edo_f || s_dd.do_u != edo_u))
			{
				DepthOffset(backend, edo_f, edo_u);
				s_dd.do_valid = 1; s_dd.do_f = edo_f; s_dd.do_u = edo_u;
			}

			/* MESA's VIEWPORT group follows the rasterizer group and precedes the
			 * blend packets (v3dx_emit.c:442-504) -- always all four:
			 * CLIPPER_XY_SCALING, CLIPPER_Z_SCALE_AND_OFFSET,
			 * CLIPPER_Z_MIN_MAX_CLIPPING_PLANES, VIEWPORT_OFFSET, from the real
			 * glViewport (context->ax/ay centre, sx/sy half-extents, viewport.c).
			 * The two Z packets stay LITERAL on purpose: the render-pass vertex
			 * shaders bake the same 0.5 scale and 0.5 offset into their own zs
			 * computation (v3d_assembler.c) and the two must agree, so this is
			 * not the place a depth range can be applied.
			 *
			 * Cached as one group, like MESA's V3D_DIRTY_VIEWPORT: all four or
			 * none. */
			{
				if (!s_dd.vp_valid ||
				    s_dd.vp_sx != vp_sx || s_dd.vp_sy != vp_sy ||
				    s_dd.vp_ax != vp_ax || s_dd.vp_ay != vp_ay)
				{
					ClipperXYScaling(backend, vp_sx, vp_sy, context->DrawFBO == NULL);
					ClipperZScaleAndOffset(backend, 0.5f, 0.5f);
					ClipperZMinMaxClippingPlanes(backend, 0.0f, 1.0f);
					ViewportOffset(backend, vp_ax, 0, vp_ay, 0);
					s_dd.vp_valid = 1;
					s_dd.vp_sx = vp_sx; s_dd.vp_sy = vp_sy; s_dd.vp_ax = vp_ax; s_dd.vp_ay = vp_ay;
				}
			}
		}

		/* Blend packets: MESA re-emits them on V3D_DIRTY_BLEND only. The key is
		 * the enable plus the six BLEND_CFG fields (only meaningful when on). */
		bsrc = (UBYTE)backend->blend_srcmode;
		bdst = (UBYTE)backend->blend_dstmode;
		if (context->Target565 && !context->DrawFBO)   /* an object is RGBA8, with alpha */
		{
			bsrc = gl_BlendNoDstAlpha(bsrc, 1);
			bdst = gl_BlendNoDstAlpha(bdst, 0);
		}
		if (!s_dd.bl_valid || s_dd.bl_on != (UBYTE)be ||
		    (be && (s_dd.bl_src  != bsrc ||
		            s_dd.bl_dst  != bdst ||
		            s_dd.bl_eq   != (UBYTE)backend->blend_color_equation ||
		            s_dd.bl_asrc != (UBYTE)backend->blend_alpha_srcmode ||
		            s_dd.bl_adst != (UBYTE)backend->blend_alpha_dstmode ||
		            s_dd.bl_aeq  != (UBYTE)backend->blend_alpha_equation)))
		{
		s_dd.bl_valid = 1;
		s_dd.bl_on   = (UBYTE)be;
		s_dd.bl_src  = bsrc;
		s_dd.bl_dst  = bdst;
		s_dd.bl_eq   = (UBYTE)backend->blend_color_equation;
		s_dd.bl_asrc = (UBYTE)backend->blend_alpha_srcmode;
		s_dd.bl_adst = (UBYTE)backend->blend_alpha_dstmode;
		s_dd.bl_aeq  = (UBYTE)backend->blend_alpha_equation;
		if (be)
		{
			/* mask=0x0F, not 0x01 -- cross-checked against MESA's real gallium
			 * driver (v3dx_emit.c): for the common non-independent-blend case
			 * (exactly this project's situation, one framebuffer, no MRT), it
			 * sets BLEND_ENABLES.mask/BLEND_CFG.render_target_mask to
			 * (1 << V3D_MAX_RENDER_TARGETS) - 1, and V3D_MAX_RENDER_TARGETS is
			 * a FIXED HARDWARE maximum of 4 for V3D 4.2 (v3d_limits.h), not
			 * "however many render targets this app actually uses" -- i.e.
			 * 0x0F regardless of only one attachment being real. 0x01
			 * ("just RT0") does not match how the real driver programs this
			 * and produces solid black instead of a real blend. */
			BlendEnables(backend, 0x0F);
			/* Colour and alpha carry their OWN factors and equation, from
			 * glBlendFuncSeparate/glBlendEquation: the packet has six
			 * independent fields. A program that only calls glBlendFunc
			 * gets the colour pair in both halves (others.c passes it
			 * twice) and the ADD both equations start at. */
			BlendCfg(backend, 0x0F,
			         bdst, bsrc,
			         (UBYTE)backend->blend_color_equation,
			         (UBYTE)backend->blend_alpha_dstmode, (UBYTE)backend->blend_alpha_srcmode,
			         (UBYTE)backend->blend_alpha_equation);
		}
		else
		{
			BlendEnables(backend, 0x00);
		}
		}

		/* Real glColorMask, per draw call rather than once per pass -- see
		 * gl_EnsureDrawState's own comment for why.
		 *
		 * Bit layout: the plain, UNSWAPPED Gallium PIPE_MASK_R/G/B/A
		 * convention (bit0=R, 1=G, 2=B, 3=A, inverted so 1=disable and
		 * 0=write-enabled). COLOR_WRITE_MASKS' bit-to-channel mapping does
		 * NOT follow this project's own shader-side R/B vfpack-slot
		 * convention; it is a separate, plain, hardware-fixed indexing. */
		if (!s_dd.cwm_valid || s_dd.cwm != colormask)
		{
			ColorWriteMasks(backend, colormask);
			s_dd.cwm_valid = 1;
			s_dd.cwm = colormask;
		}
	}
}

/*
 * `primType` (V3D_PRIM_TRIANGLES/_POINTS/_LINES/_TRIANGLEFAN/...) only
 * reaches the primitive-list packet's own mode argument -- VertexArrayPrims,
 * or IndexedPrimList on the indexed path: the attribute-record and
 * shader-binding logic below is identical whatever the primitive shape.
 * `count` is the vertex count for the whole batch.
 *
 * use_clip_space: when GL_TRUE, the emitter reads `.bx/.by/.bz` (clip-space,
 * as produced by hclip.c's clip-plane interpolation) instead of `.v.x/y/z`
 * (raw object-space), and feeds an IDENTITY matrix instead of
 * context->CombinedMatrix -- the position is already transformed, so
 * transforming it again would double-apply the matrix. Used by
 * dh_DrawPoly/dh_DrawLine (hclip.c's clipped-primitive terminal calls) for
 * vertices that only exist as clip-space interpolation results and have no
 * object-space value to hand the shader otherwise. See this file's header
 * comment for the vertex pipeline background.
 *
 * A real per-vertex w reaches the shader only where the draw is also
 * combined or multitextured: those shapes declare a 4-component position
 * record and take a clip-space coordinate shader. A flat or smooth-only
 * clip-space draw packs 3 components, so the identity matrix leaves w at 1
 * and the vertex's real .bw is not used.
 */
/* Draws per FRAGMENT shader slot, so a run says which shaders a game runs
 * rather than leaving it to inference from the hot-shader counters. Read and
 * cleared by the frame profiler. Guarded with its increment -- ungated it is
 * half a kilobyte of BSS in the resident library that nothing ever reads. */
#ifndef MGLV3D_NO_FRAME_CENSUS
ULONG g_mglv3d_frag_shader_draws[128];
#endif

int g_mglv3d_frame_prim_calls = 0;
int g_mglv3d_frame_prim_verts = 0;
int g_mglv3d_frame_prim_maxcount = 0;
UBYTE g_mglv3d_frame_prim_types_seen = 0; /* bit N set = primType N used this frame */
/* Incremented once per gl_FramePresent call -- which means every real present
 * AND every intermediate pass split, since gl_FrameBegin's split branch calls
 * gl_FramePresent directly and the ++ sits above that function's own
 * frame_active early-out. So this is a BIN GENERATION, not a frame count.
 *
 * STARTS AT 1, not 0: V3DTexture.last_draw_frame uses 0 as its never-drawn
 * sentinel and is zeroed by v3d_texture_alloc's memset, so a counter starting
 * at 0 would make the first upload of every texture look like a mid-frame
 * reuse hazard. See that field's comment (v3d_texture.h). */
int g_mglv3d_frame_number = 1;

extern v3d_u32 g_v3d_cl_generation;

/* The caller's FPCR. The driver runs under it, so every memo of an FPU result
 * carries it in its key. */
static inline ULONG d_ReadFPCR(void)
{
	ULONG v;

	__asm__ volatile ("fmove.l %%fpcr,%0" : "=d"(v));
	return v;
}

/* A float's bit pattern, read as an integer: no FPU register involved. */
static inline ULONG d_Bits(const float* f)
{
	return *(const ULONG*)f;
}

/* The caches below are driver-private: laid out normally, not under the
 * pack(1) that v3d_hw.h leaves in force. */
#pragma pack(push, 4)

/*
 * Texture state-record cache: the shader-state and sampler records
 * v3d_texture_emit_state wrote for a texture, shared by both units. Direct-
 * mapped on the V3DTexture pointer.
 *
 * The records are a pure function of the texture fields that function reads
 * (every one is in the entry and compared on every lookup, filter and wrap
 * included -- tex_SetFilter/tex_SetWrap change them without invalidating
 * anything; no_alpha too, which picks the alpha swizzle and the form of the
 * border colour) and of FPCR. The addresses stay valid for the whole
 * control-list generation: state_buf is append-only until the CL is reset,
 * which bumps g_v3d_cl_generation, and a block replaced by growth is retired
 * only after its render wait. texture_mem.hostptr in the key covers texture
 * renaming.
 *
 * fragpair: where a [p0][p1] TMU config pair naming exactly these two records
 * was written this generation, for reuse as the whole fragment-uniform stream
 * of a combined, unfogged, non-point draw. 0 = none.
 */
#define D_TEXCACHE_SIZE 64

typedef struct
{
	V3DTexture* tex;
	v3d_u8*     sb_start;
	void*       hostptr;
	v3d_u32     gen;
	ULONG       fpcr;
	v3d_u32     level0_offset;
	ULONG       ts_addr, ss_addr;
	ULONG       fragpair;
	v3d_u16     width, height;
	v3d_u8      max_level_uploaded, tiling_format, ub_pad;
	v3d_u8      min_filter, mag_filter, mip_filter_nearest, wrap_s, wrap_t;
	v3d_u32     lod_key;            /* V3DTexture.lod_key: the four GL_SGIS_texture_lod values */
	v3d_u32     border_key;         /* V3DTexture.border_key: GL_TEXTURE_BORDER_COLOR */
	v3d_u8      max_aniso, no_alpha;
	short       lod_bias;           /* the unit's GL_TEXTURE_LOD_BIAS_EXT, s8.8 (d_LodBias) */
} d_texcache_entry;

static d_texcache_entry s_texcache[D_TEXCACHE_SIZE];

static inline d_texcache_entry* d_TexCacheSlot(const V3DTexture* tex)
{
	ULONG p = (ULONG)tex;

	return &s_texcache[((p >> 4) ^ (p >> 10)) & (D_TEXCACHE_SIZE - 1)];
}

/* A unit's GL_TEXTURE_LOD_BIAS_EXT in the sampler's s8.8 (texture.c holds it
 * to +-15, so it fits). */
static inline short d_LodBias(GLcontext context, int unit)
{
	return (short)(context->TexLodBias[unit] * 256.0f);
}

static inline int d_TexCacheHit(const d_texcache_entry* e, const V3DTexture* tex, const v3d_u8* sb_start, ULONG fpcr,
                                short lod_bias)
{
	/* Every field XORed and ORed into one word, so a hit costs one branch
	 * rather than one per field. */
	return (((ULONG)e->tex ^ (ULONG)tex) | (e->gen ^ g_v3d_cl_generation) | (ULONG)(e->lod_bias ^ lod_bias) |
	        ((ULONG)e->sb_start ^ (ULONG)sb_start) | (e->fpcr ^ fpcr) |
	        ((ULONG)e->hostptr ^ (ULONG)tex->texture_mem.hostptr) | (e->level0_offset ^ tex->levels[0].offset) |
	        (ULONG)(e->width ^ tex->width) | (ULONG)(e->height ^ tex->height) |
	        (ULONG)(e->max_level_uploaded ^ tex->max_level_uploaded) | (ULONG)(e->tiling_format ^ tex->tiling_format) |
	        (ULONG)(e->ub_pad ^ tex->ub_pad) | (ULONG)(e->min_filter ^ tex->min_filter) |
	        (ULONG)(e->mag_filter ^ tex->mag_filter) | (ULONG)(e->mip_filter_nearest ^ tex->mip_filter_nearest) |
	        (ULONG)(e->wrap_s ^ tex->wrap_s) | (ULONG)(e->wrap_t ^ tex->wrap_t) |
	        (e->lod_key ^ tex->lod_key) | (e->border_key ^ tex->border_key) |
	        (ULONG)(e->max_aniso ^ tex->max_aniso) | (ULONG)(e->no_alpha ^ tex->no_alpha)) == 0;
}

/* After v3d_texture_emit_state: sb_start is read now, so a claim that grew
 * state_buf is already reflected in the key. */
static inline void d_TexCacheFill(d_texcache_entry* e, V3DTexture* tex, const v3d_static_buffer* sb, ULONG fpcr,
                                  ULONG ts_addr, ULONG ss_addr, short lod_bias)
{
	e->tex                = tex;
	e->lod_bias           = lod_bias;
	e->sb_start           = sb->start;
	e->hostptr            = tex->texture_mem.hostptr;
	e->gen                = g_v3d_cl_generation;
	e->fpcr               = fpcr;
	e->level0_offset      = tex->levels[0].offset;
	e->ts_addr            = ts_addr;
	e->ss_addr            = ss_addr;
	e->fragpair           = 0;
	e->width              = tex->width;
	e->height             = tex->height;
	e->max_level_uploaded = tex->max_level_uploaded;
	e->tiling_format      = tex->tiling_format;
	e->ub_pad             = tex->ub_pad;
	e->min_filter         = tex->min_filter;
	e->mag_filter         = tex->mag_filter;
	e->mip_filter_nearest = tex->mip_filter_nearest;
	e->wrap_s             = tex->wrap_s;
	e->wrap_t             = tex->wrap_t;
	e->lod_key            = tex->lod_key;
	e->border_key         = tex->border_key;
	e->max_aniso          = tex->max_aniso;
	e->no_alpha           = tex->no_alpha;
}

#pragma pack(pop)

/*
 * Evict one texture from the cache above: called when a texture is deleted
 * and when it is renamed.
 *
 * The rename (v3d_texture_rename swaps tex->texture_mem and keeps the
 * V3DTexture*) is also caught by texture_mem.hostptr in the key; the eviction
 * stays so neither mechanism depends on the other.
 *
 * DO NOT "simplify" this by bumping g_v3d_cl_generation instead. That value
 * means THE COMMAND LIST WAS RESTARTED, which a rename does not do, and
 * gl_EmitPrimitiveV3DEx's transform-feedback dedup (s_tf_gen) reads it with
 * exactly that meaning: on a generation change it resets s_tf_prim WITHOUT
 * emitting TransformFeedbackSpecs, because it assumes gl_EnsureDrawState is
 * about to. Mid-pass, gl_EnsureDrawState returns early (draw_state_configured
 * is still set), so a spurious bump would swallow a needed re-emit whenever the
 * primitive type changed across the rename.
 */
void gl_InvalidateTexStateCache(V3DTexture *tex)
{
	d_texcache_entry* e = d_TexCacheSlot(tex);

	if (e->tex == tex)
		e->tex = NULL;
}

/* Lock-aware GL_TRIANGLES (vertexelements.c, DrawLockedTriangles).
 * `indices`/`count` below then name the locked vertices one each, and this
 * carries the caller's own index list, drawn with IndexedPrimList instead of
 * VertexArrayPrims. */
typedef struct mglv3d_indexed_draw
{
	const GLvoid *indices;
	GLenum        type;
	int           nidx;
	int           first;   /* lockfirst: subtracted from every index */
} mglv3d_indexed_draw;

extern unsigned long g_mglv3d_lock_epoch;

/* Positions packed by the first indexed draw of a lock, reused by the rest.
 * Only valid for the same lock epoch, in the same control-list generation and
 * build slot, and while state_buf has neither moved nor grown: the address
 * points into that block. */
static struct
{
	FLOAT        *buf;
	unsigned long epoch;
	v3d_u32       gen;
	int           slot;
	v3d_u8       *start;
	int           capacity;
	int           nverts;
} s_lockpos = { NULL, 0, 0, 0, NULL, 0, 0 };

/* The identity index list, defined with d_AllocSeq below. */
static int *s_seq;

/* Inline copies of v3d_commands.c's CurrentBufferAddress and AlignBuffer:
 * the same arithmetic on context->current_buf, without the call. */
static inline ULONG d_CurrentBufferAddress(V3DContext* context)
{
	v3d_static_buffer* buffer = context->current_buf;

	return ((ULONG)buffer->start + buffer->used);
}

static inline void d_AlignBuffer(V3DContext* context, ULONG alignment)
{
	v3d_static_buffer* buffer = context->current_buf;

	buffer->used = (buffer->used + (alignment - 1)) & ~(alignment - 1);
}

/* Inline copies of v3d_commands.c's glShaderState, VertexArrayPrims,
 * IndexBufferSetup and IndexedPrimList. Same packet macro body (including the
 * zeroing), same field stores; only the claim's fits-case is inline, and a
 * claim that does not fit still goes through v3d_buffer_claim_memory. */
static inline void d_glShaderState(V3DContext* context, ULONG staterecordAddress, ULONG attr_count)
{
	ULONG* swivel;

	v3d_static_buffer* buffer = context->current_buf;

	V3D_BUFFER_ALLOC_OPERATION_WITH(v3d_buffer_claim_memory_fast, buffer, v3d_OP_GL_SHADER_STATE,
	                                v3d_gl_shader_state, glshaderState);

	glshaderState->address_rshift_5           = staterecordAddress >> 5;
	glshaderState->number_of_attribute_arrays = attr_count;

	swivel    = (ULONG*)((UBYTE*)glshaderState + 1);
	swivel[0] = (ULONG)LE32(swivel[0]);
}

static inline void d_VertexArrayPrims(V3DContext* context, UBYTE mode, ULONG length, ULONG index)
{
	v3d_static_buffer* buffer = context->current_buf;

	V3D_BUFFER_ALLOC_OPERATION_WITH(v3d_buffer_claim_memory_fast, buffer, v3d_OP_VERTEX_ARRAY_PRIMS,
	                                v3d_vertex_array_prims, vertexarrayPrims);

	vertexarrayPrims->mode                  = mode;
	vertexarrayPrims->length                = LE32(length);
	vertexarrayPrims->index_of_first_vertex = LE32(index);
}

static inline void d_IndexedPrimList(V3DContext* context, UBYTE mode, UBYTE indexType, ULONG length, BOOL enablePrimitiveRestarts, ULONG indexOffset)
{
	v3d_static_buffer* buffer = context->current_buf;
	ULONG temp;

	V3D_BUFFER_ALLOC_OPERATION_WITH(v3d_buffer_claim_memory_fast, buffer, v3d_OP_INDEXED_PRIM_LIST,
	                                v3d_indexed_prim_list, indexedPrimList);

	indexedPrimList->mode       = mode;
	indexedPrimList->index_type = indexType;

	temp = (length & 0x7FFFFFFF) | (enablePrimitiveRestarts ? 0x80000000 : 0);
	indexedPrimList->length_and_restart = LE32(temp);
	indexedPrimList->index_offset       = LE32(indexOffset);
}

static inline void d_IndexBufferSetup(V3DContext* context, ULONG address, ULONG size)
{
	v3d_static_buffer* buffer = context->current_buf;

	V3D_BUFFER_ALLOC_OPERATION_WITH(v3d_buffer_claim_memory_fast, buffer, v3d_OP_INDEX_BUFFER_SETUP,
	                                v3d_index_buffer_setup, indexBufferSetup);

	indexBufferSetup->address = LE32(address);
	indexBufferSetup->size    = LE32(size);
}

/* Per-vertex writers for gl_EmitPrimitiveV3DEx's unswitched pack loops. Each
 * is one arm of the per-vertex chain that function keeps for texture-matrix
 * draws: the same values into the same slots, in the same order. */
static inline void d_PackPos3(FLOAT* p, const MGLVertex* v)
{
	swap_float32_into(&p[0], v->v.x);
	swap_float32_into(&p[1], v->v.y);
	swap_float32_into(&p[2], v->v.z);
}

/*
 * The object-space NORMAL, byte-swapped into the GPU's scratch, for a lit draw.
 *
 * Why a gather at all, rather than pointing an attribute record straight at
 * NormalBuffer -- there are two independent blockers and both are fatal:
 *
 *   - The attribute record has NO byte-order field. Every other attribute in
 *     this driver reaches the GPU big-endian-swapped through a packed scratch
 *     buffer for exactly this reason.
 *
 *   - MGLVertex.normal is a GLuint INDEX into NormalBuffer, not a normal. It
 *     advances once per glNormal3f CALL, so N consecutive vertices sharing one
 *     normal all carry the same index, and a vertex emitted before any
 *     glNormal3f carries 0. No base + index * stride record can follow that.
 *
 * WHICH SLOT. Exactly draw.c's texgen rule, and getting this wrong throws away
 * the most common way an application sets a normal:
 *
 *     nbp = (NormalBufferPointer > 0) ? v->normal : 0
 *
 * SLOT 0 IS NOT A FALLBACK, IT IS THE CURRENT NORMAL. GLBegin copies the last
 * pushed normal down into slot 0 and then rewinds the pointer to 0
 * (vertexbuffer_min.c), so a glNormal3f issued BEFORE glBegin -- which is how
 * nearly every application and every scene in glxsglut does it -- lives in
 * slot 0 with the pointer at 0. Substituting a constant there instead of
 * reading it discards that normal and shades the whole object with (0,0,1).
 * It is the same rule GL_CURRENT_NORMAL answers with (others.c).
 *
 * THE (0,0,1) SUBSTITUTION then applies only where it should: no glNormal3f has
 * ever happened, so slot 0 still holds the (0,0,0) context.c initialises it to,
 * while GL's default current normal is (0,0,1).
 *
 * It is detected by VALUE rather than by a "was a normal ever set" flag: the
 * value test needs no extra state and reads the same whichever path wrote the
 * normal.
 *
 * The cost of the value test, stated rather than hidden: an application that
 * really does set glNormal3f(0,0,0) gets (0,0,1) instead. GL would give it a zero
 * dot product and therefore ambient only. A zero normal is degenerate input --
 * texgen already skips it (see this file's v_GenTexCoords) -- and no real
 * application sets one, but it is a divergence and not a rounding difference.
 *
 * Doing the substitution here rather than changing NormalBuffer[0] at context
 * creation is what keeps it local: that global default feeds GL_SPHERE_MAP texgen
 * in every shipping game that never calls glNormal3f, and changing it would alter
 * their output.
 */
static inline void d_PackNormal3(FLOAT* p, const MGLVertex* v, const GLcontext context)
{
	int              nbp = (context->NormalBufferPointer > 0 || g_mglv3d_vb_normals) ? (int)v->normal : 0;
	const MGLNormal* n   = &context->NormalBuffer[nbp];

	if (nbp == 0 && n->x == 0.0f && n->y == 0.0f && n->z == 0.0f)
	{
		swap_float32_into(&p[0], 0.0f);
		swap_float32_into(&p[1], 0.0f);
		swap_float32_into(&p[2], 1.0f);
		return;
	}

	swap_float32_into(&p[0], n->x);
	swap_float32_into(&p[1], n->y);
	swap_float32_into(&p[2], n->z);
}

/* s,t,r,g then b,a -- the combined arm's order, see its R/B note. */
static inline void d_PackCombined(FLOAT* t, FLOAT* t2, const MGLVertex* v)
{
	swap_float32_into(&t[0], v->v.u0);
	swap_float32_into(&t[1], v->v.v0);
	swap_float32_into(&t[2], v->color.r);
	swap_float32_into(&t[3], v->color.g);
	swap_float32_into(&t2[0], v->color.b);
	swap_float32_into(&t2[1], v->color.a);
}

static inline void d_PackCombinedWhite(FLOAT* t, FLOAT* t2, const MGLVertex* v)
{
	swap_float32_into(&t[0], v->v.u0);
	swap_float32_into(&t[1], v->v.v0);
	swap_float32_into(&t[2], 1.0f);
	swap_float32_into(&t[3], 1.0f);
	swap_float32_into(&t2[0], 1.0f);
	swap_float32_into(&t2[1], 1.0f);
}

/* GL_REPLACE/GL_DECAL by the texture's base format (replace_kind in
 * gl_EmitPrimitiveV3DEx): the primary colour the modulate multiplies by. */
#define D_RK_WHITE  1   /* (1,1,1,1): the texel as it is */
#define D_RK_RGB    2   /* (r,g,b,1): an ALPHA texture under GL_REPLACE keeps Cf */
#define D_RK_A      3   /* (1,1,1,a): a texture without alpha keeps Af */

static inline void d_PackCombinedReplace(FLOAT* t, FLOAT* t2, const MGLVertex* v, int kind)
{
	swap_float32_into(&t[0], v->v.u0);
	swap_float32_into(&t[1], v->v.v0);
	swap_float32_into(&t[2], (kind == D_RK_RGB) ? v->color.r : 1.0f);
	swap_float32_into(&t[3], (kind == D_RK_RGB) ? v->color.g : 1.0f);
	swap_float32_into(&t2[0], (kind == D_RK_RGB) ? v->color.b : 1.0f);
	swap_float32_into(&t2[1], (kind == D_RK_A) ? v->color.a : 1.0f);
}

static inline void d_PackSmooth(FLOAT* t, const MGLVertex* v)
{
	swap_float32_into(&t[0], v->color.r);
	swap_float32_into(&t[1], v->color.g);
	swap_float32_into(&t[2], v->color.b);
	swap_float32_into(&t[3], v->color.a);
}

static inline void d_PackMulti(FLOAT* t, const MGLVertex* v)
{
	swap_float32_into(&t[0], v->v.u0);
	swap_float32_into(&t[1], v->v.v0);
	swap_float32_into(&t[2], v->v.u1);
	swap_float32_into(&t[3], v->v.v1);
}

static inline void d_PackTextured(FLOAT* t, const MGLVertex* v)
{
	swap_float32_into(&t[0], v->v.u0);
	swap_float32_into(&t[1], v->v.v0);
}

/* Set by vertexarray.c/vertexelements.c around a d_Draw* call, saying where
 * gl_EmitPrimitiveV3DEx gets its real-w answer: 0 -- not an array draw, so
 * read context->VBRealW, which GLVertex4f maintains; 1 -- the gather stored
 * w = q = 1.0f for every vertex, so there is no real w; 2 -- a 4-component
 * position array, where only d_HasRealW below can tell. Both gatherers store
 * q = 1.0f either way, so the position's component count alone picks 1 or 2. */
int g_mglv3d_vb_gather = 0;

/* Set by the array draws (DRAW_GATHERED, vertexarray.c/vertexelements.c)
 * when a normal array is enabled: each gathered vertex's `normal` indexes its
 * own NormalBuffer entry. Without it d_PackNormal3 and v_GenTexCoords read
 * vertex->normal only while NormalBufferPointer > 0 -- immediate mode's
 * counter, which an array draw leaves at 0 -- so a lit array draw would give
 * every vertex the first vertex's normal, unless immediate-mode normals came
 * just before. */
int g_mglv3d_vb_normals = 0;

/* Non-zero for a draw whose attribute records read the app's arrays
 * directly, set around the call by the same bracket that sets
 * g_mglv3d_vb_gather (vertexelements.c) and 0 everywhere else. The
 * caller owns the array-side half of the decision; the GL-state half
 * is ANDed in at the emitter. */
int g_mglv3d_direct = 0;

/* The draw's index bias, set beside g_mglv3d_direct. A record pointing at the
 * app's array is based at the array's element 0, while the driver's packed
 * buffers are based at the lock (or chunk) start, and ONE index bias serves
 * every record in a draw -- so the client address is offset by this instead. */
int g_mglv3d_direct_base = 0;

/* Non-zero to serve a direct draw with the byte-order-swapping shader pair
 * instead of the ordinary one, so the records may point at 68k-native vertex
 * data. It changes who swaps, not whether: the shader reverses each VPM input
 * (v3d_assembler.c, g_vertex_shader_beswap_assembly) in place of the CPU
 * swapping every float into a packed buffer.
 *
 * Only ONE shape has the pair -- plain textured flat, code slot 0 --
 * so the emitter admits it for that shape alone and every other draw is
 * unaffected. 0 leaves the whole driver on its ordinary path. */
int g_mglv3d_beswap = 0;

/* Can the emitter serve this draw's shape with records that read the app's own
 * arrays? Asked from vertexelements.c BEFORE the gather this allows it to skip.
 *
 * A SKIPPED GATHER CANNOT BE RECOVERED. If this says yes and
 * gl_EmitPrimitiveV3DEx then declines, the emitter packs from a vertex buffer
 * nobody filled. So every test here is on RAW state and is stricter than or
 * equal to the emitter's predicate, and the emitter adds nothing of its own.
 * Lighting ENABLED refuses outright although `lit` collapses to GL_FALSE for a
 * few shapes: gathering a draw that did not need it costs time, not gathering
 * one that did costs the frame.
 *
 * The emitter's two remaining terms are structural here rather than tested --
 * mglv3d_direct_arrays requires a 3-component position, which forces
 * g_mglv3d_vb_gather to 1 so d_HasRealW never runs and needs_real_w stays
 * GL_FALSE; and d_DrawTrianglesLocked passes use_clip_space=GL_FALSE. */
int mglv3d_direct_shape(GLcontext context)
{
	volatile v_TexMatrix texmat;
	V3DTexture* t0;
	GLboolean textured, smooth;

	if (context->Lighting_State)
		return 0;

	/* glPolygonMode GL_LINE/GL_POINT: d_DrawWireframeLocked builds its edges
	 * from the GATHERED vertex buffer, which this path never fills. */
	if (WIREFRAME_WANTED(context))
		return 0;

	/* bound_tex, including the incomplete-texture rule: glBindTexture creates
	 * the object on first bind, so one can exist with no level 0 (GL 1.1
	 * 3.8.8) and GL does not texture from it. */
	t0 = (context->Texture2D_State[0] == GL_TRUE)
	     ? context->textureObjects[context->CurrentBinding] : NULL;
	if (t0 != NULL && t0->width == 0)
		t0 = NULL;
	textured = (t0 != NULL) ? GL_TRUE : GL_FALSE;
	smooth   = (context->ShadeModel == GL_SMOOTH) ? GL_TRUE : GL_FALSE;

	/* Neither texcoords nor a colour: no attr1 for a record to describe. */
	if (!textured && !smooth)
		return 0;
	/* GL_FLAT with a colour array: each triangle takes its provoking vertex's
	 * colour (d_FlatLocked), which it reads from the gathered buffer. */
	if (!smooth && (context->ClientState & GLCS_COLOR))
		return 0;

	if (textured)
	{
		V3DTexture* t1 = (context->Texture2D_State[1] == GL_TRUE)
		                 ? context->textureObjects[context->VirtualBinding] : NULL;

		if (t1 != NULL && t1->width == 0)
			t1 = NULL;
		if (t1 != NULL)
			return 0;	/* multitexture takes packed buffers and its own shaders */

		/* GL_REPLACE and GL_DECAL want a constant white primary colour, which
		 * no array holds -- the hardware's answer is a stride-0 record, not
		 * this path. */
		if (context->TexEnv[0] == GL_REPLACE || context->TexEnv[0] == GL_DECAL)
			return 0;
		if (!(context->ClientState & GLCS_TEXTURE))
			return 0;
	}
	/* GL_COLOR_ARRAY disabled is NOT a refusal: GL gives every vertex the
	 * current colour, and a stride-0 record delivers exactly that from four
	 * bytes. See const_color in gl_EmitPrimitiveV3DEx. */

	/* A texture matrix transforms s,t per vertex; a record points at the
	 * untransformed array. Last because it is the costliest test. */
	if (v_TexMatrixActive(context, &texmat))
		return 0;

	return 1;
}

/* The real-w scan on bit patterns: 1.0f is 0x3F800000 and nothing else, and a
 * NaN differs from it either way, so this is `w != 1.0f || q != 1.0f`
 * without an FPU compare. */
static inline GLboolean d_HasRealW(const MGLVertex* vb, const int* indices, int count, int seq)
{
	int i;

	if (seq)
	{
		const MGLVertex* v = vb;

		for (i = 0; i < count; i++, v++)
			if ((d_Bits(&v->v.w) ^ 0x3F800000UL) | (d_Bits(&v->q) ^ 0x3F800000UL))
				return GL_TRUE;
	}
	else
	{
		for (i = 0; i < count; i++)
		{
			const MGLVertex* v = &vb[indices[i]];

			if ((d_Bits(&v->v.w) ^ 0x3F800000UL) | (d_Bits(&v->q) ^ 0x3F800000UL))
				return GL_TRUE;
		}
	}
	return GL_FALSE;
}

extern ULONG g_mglv3d_combined_serial; /* matrix.c */

/* One-shot latch for the "this texture environment has no variant" report,
 * a file static for the same reason the lit one below is. */
static int s_texenv_excl_said = 0;

/* One-shot latch for the "lighting is on but this draw cannot be lit" report.
 * A file static and not a context field: it is a diagnostic about the build's
 * capabilities, the same for every context, and a game could hit the condition
 * on every draw of every frame. */
static int s_lit_excl_said;

/* Shape flags of a shader state record: with the two code offsets and the
 * shader code base, every input of d_BuildShaderRecord except the per-draw
 * addresses. */
#define D_SR_COMBINED         0x001UL
#define D_SR_SMOOTH_ALPHATEST 0x002UL
#define D_SR_SMOOTH           0x004UL
#define D_SR_MULTITEXTURED    0x008UL
#define D_SR_TEXTURED         0x010UL
#define D_SR_ALPHATEST        0x020UL
#define D_SR_SMOOTH_POINT     0x040UL
/* Set when the draw's fragment shader is a SMOOTH-shape alpha
 * test variant that neither D_SR_ALPHATEST nor D_SR_SMOOTH_ALPHATEST already
 * covers: the untextured smooth family, and a lit draw's alpha test under
 * GL_FLAT. It exists so the passthrough-Z flag stays 1:1 with the shaders that
 * carry a `tlbu` write. */
#define D_SR_SMOOTH_SHAPE_ALPHATEST 0x080UL
#define D_SR_NEEDS_REAL_W     0x100UL
/* GL_COLOR_MATERIAL on a lit draw: the colour attribute record comes BACK,
 * as a fourth record when textured and in texbuf2's place when not. */
#define D_SR_COLORMATERIAL    0x400UL
/* Lit: the draw takes a lit vertex shader, carries a NORMAL attribute record and
 * carries NO colour one. It is the tenth bit and it is not a refinement of
 * `smooth` -- see the varying count below for why it must not be keyed on it. */
#define D_SR_LIT              0x200UL

/* MGL_ARRAY_TRANSFORMATIONS off: every attribute has its OWN record pointing
 * into the app's array, and the addresses and strides are patched in per draw.
 * Position 0-2, s,t 3-4, r,g,b,a 5-8 -- the same VPM words the fused shapes
 * produce, so the shaders are untouched. */
#define D_SR_DIRECT           0x800UL

/* The direct records read 68k-native data and the byteswap shader pair
 * reverses it, so position and s,t go in as INT with read_as_int_uint set --
 * raw words, no conversion on the way through the fetcher. Part of the shape
 * because it changes the record template, which is cached on shape alone. */
#define D_SR_BESWAP           0x1000UL
/* An unlit multitextured draw that takes the vertex colour (mt_colour in
 * gl_EmitPrimitiveV3DEx): a third record, r,g,b,a, after the two texcoord
 * pairs, eight varyings and two VPM input sectors. MTALPHATEST: the same
 * under GL_GREATER, whose shader carries the tlbu depth write. */
#define D_SR_MTCOLOUR         0x2000UL
#define D_SR_MTALPHATEST      0x4000UL
/* A lit textured draw with the secondary colour: three more varyings
 * (GL_EXT_separate_specular_color, the SEPSPEC pair). */
#define D_SR_SEPSPEC          0x8000UL
/* A buffer-object draw's colour-material colour: four normalized bytes from the
 * buffer's unswapped copy (d_DirectArrays), where the gathered draw packs four
 * floats. Both fill the same four VPM words. */
#define D_SR_VBOCOL           0x10000UL
/* A skinned draw (GL_ARB_vertex_blend, d_DirectArrays): the weight and palette
 * index records after the others, and the skinned shaders. Their component
 * counts less one are bits 18-19 and 20-21. */
#define D_SR_SKIN             0x20000UL
#define D_SR_WSIZE_SHIFT      18

/* The lit uniform tail, read in this order by the lit vertex shaders; the
 * stream is positional so the order is the contract, not a convention:
 *   0..11   modelview rows 1..3, four words each, for P_eye = MV . (p,1)
 *   12..20  the 3x3 inverse-transpose by rows, for N_eye = InvT . n
 *   21..23  the light position, in EYE space
 *   24      shininess
 *   25..27  diffuse product
 *   28..30  specular product
 *   31..34  base colour rgb + alpha
 * There is no view direction: eye-space V is (0,0,1) for a non-local viewer,
 * so the shaders use a constant rather than three words. */
#define D_LIT_TAIL_FLOATS 35
#define D_LIT_TAIL_BYTES  (D_LIT_TAIL_FLOATS * sizeof(float))
/* The multi-light tail (2, 4 or 8 lights): modelview and normal matrix (21),
 * shininess, base colour and alpha (5), then 15 words a light -- position (3),
 * k0 k1 k2 (3), ambient, diffuse and specular products (3 each). */
#define D_LIT_N_TAIL_FLOATS(n) (26 + 15 * (n))
#define D_LIT_N_TAIL_BYTES(n)  (D_LIT_N_TAIL_FLOATS(n) * sizeof(float))
/* The spot tier's tail (a spot light among them): the same 26 words, then 20
 * a light -- position (3), the spot axis (3), k0 k1 k2, the spot exponent,
 * the cone word, then the three products. */
#define D_LIT_S_TAIL_FLOATS(n) (26 + 20 * (n))
#define D_LIT_S_TAIL_BYTES(n)  (D_LIT_S_TAIL_FLOATS(n) * sizeof(float))

/* GL_COLOR_MATERIAL EXTENDS that tail rather than rearranging it. Every term
 * the vertex colour replaces stays linear in it, so light.c folds each one to
 * K0 + K1 * C and these ten words are the K1 half:
 *   35..43  three words PER CHANNEL, in r,g,b order: the base scale
 *           (emission and ambient together), the diffuse scale, then the
 *           specular scale. Grouped by channel and not by component because
 *           that is how the shaders read it -- one scratch register carries
 *           k = base + diffuse*N.L + specular*spec for one channel at a time.
 *   44      alpha scale
 * Words 0..34 keep their meaning, which is why the five shaders that read the
 * plain tail are untouched. */
#define D_LIT_CM_TAIL_FLOATS 45
#define D_LIT_CM_TAIL_BYTES  (D_LIT_CM_TAIL_FLOATS * sizeof(float))

/* The template patch below relies on this layout: a 36-byte record whose
 * per-draw addresses are the whole words at 8, 16, 24 and 32, then 16-byte
 * attribute records whose address is their word 0. */
typedef char d_sr_layout_check[(sizeof(v3d_gl_shader_state_record) == 36 &&
                                sizeof(v3d_gl_shader_state_attribute_record) == 16) ? 1 : -1];

#define D_SR_MAXWORDS ((sizeof(v3d_gl_shader_state_record) + 5 * sizeof(v3d_gl_shader_state_attribute_record)) / 4)

/*
 * The shader state record and its attribute records, as gl_EmitPrimitiveV3DEx
 * builds them, written to dst (36 + 16 * 2 or 3 bytes). The attribute records
 * go through glShaderStateAttributeRecord against a local buffer over dst,
 * which places them directly after the record.
 */
static __attribute__((noinline)) void d_BuildShaderRecord(V3DContext* backend, v3d_u8* dst, ULONG shape,
                                                          ULONG frag_code_offset, ULONG vex_code_offset,
                                                          ULONG default_attr_values_address, ULONG unif_frag_address,
                                                          ULONG unif_vex_address, ULONG unif_coord_address,
                                                          FLOAT* posbuf, FLOAT* texbuf, FLOAT* texbuf2,
                                                          FLOAT* colbuf)
{
	GLboolean combined         = (shape & D_SR_COMBINED)         ? GL_TRUE : GL_FALSE;
	GLboolean smooth_alphatest = (shape & D_SR_SMOOTH_ALPHATEST) ? GL_TRUE : GL_FALSE;
	GLboolean smooth           = (shape & D_SR_SMOOTH)           ? GL_TRUE : GL_FALSE;
	GLboolean multitextured    = (shape & D_SR_MULTITEXTURED)    ? GL_TRUE : GL_FALSE;
	GLboolean textured         = (shape & D_SR_TEXTURED)         ? GL_TRUE : GL_FALSE;
	GLboolean alphatest        = (shape & D_SR_ALPHATEST)        ? GL_TRUE : GL_FALSE;
	GLboolean smooth_point     = (shape & D_SR_SMOOTH_POINT)     ? GL_TRUE : GL_FALSE;
	GLboolean needs_real_w     = (shape & D_SR_NEEDS_REAL_W)     ? GL_TRUE : GL_FALSE;
	GLboolean lit              = (shape & D_SR_LIT)              ? GL_TRUE : GL_FALSE;
	GLboolean smooth_shape_alphatest = (shape & D_SR_SMOOTH_SHAPE_ALPHATEST) ? GL_TRUE : GL_FALSE;
	GLboolean colormaterial    = (shape & D_SR_COLORMATERIAL)    ? GL_TRUE : GL_FALSE;
	GLboolean vbocol           = (shape & D_SR_VBOCOL)           ? GL_TRUE : GL_FALSE;
	GLboolean mtcolour         = (shape & D_SR_MTCOLOUR)         ? GL_TRUE : GL_FALSE;
	GLboolean mtalphatest      = (shape & D_SR_MTALPHATEST)      ? GL_TRUE : GL_FALSE;
	GLboolean sepspec          = (shape & D_SR_SEPSPEC)          ? GL_TRUE : GL_FALSE;
	v3d_gl_shader_state_record* shader = (v3d_gl_shader_state_record*)dst;
	v3d_static_buffer attrs;
	v3d_static_buffer* saved_buf = backend->current_buf;
	ULONG* swivel;
	int i;

	/* Only about half this struct's real fields are explicitly assigned
	 * below (min_vertex/coordinate_shader_input/output_segments_required_*,
	 * turn_off_scoreboard, the per-shader instance/vertex-id read flags and
	 * more are never touched), and state_buf's addresses are reused across
	 * frames and draw calls without ever being re-zeroed. Without this
	 * memset a record built at a given state_buf offset picks up stale
	 * VPM-scheduling bits left there by a DIFFERENT draw call -- a
	 * different shader variant, with different segment-size needs. Same
	 * class as v3d_texture_shader_state/sampler_state; see
	 * backend/hw/v3d_texture.c's own comment. */
	memset(shader, 0, sizeof(*shader));

	shader->enable_clipping = TRUE;
	shader->fragment_shader_uses_real_pixel_centre_w_in_addition_to_centroid_w2 = TRUE;
	/* Only the smooth-point shaders read the implicit point coordinate; on any
	 * other shader the two extra varyings would shift every read. */
	shader->disable_implicit_point_line_varyings = smooth_point ? FALSE : TRUE;
	/* LIT FIRST, and NOT keyed on `smooth`. A lit draw pairs with the smooth
	 * fragment shaders whatever the GL shade model is, because its whole output
	 * is a per-vertex colour that has to be interpolated -- so it needs 6
	 * varyings textured (s,t,r,g,b,a) and 4 untextured (r,g,b,a) regardless.
	 *
	 * Keying this on `smooth` would give a GL_FLAT lit textured draw 2 varyings
	 * and shift every varying read in the fragment shader. GL_FLAT plus lighting
	 * is wrong by construction anyway -- a per-vertex lit colour exists to be
	 * interpolated -- so the lit arm deliberately overrides the shade model here
	 * rather than honouring it. */
	shader->number_of_varyings_in_fragment_shader =
		lit ? (multitextured ? 8 : (textured ? (sepspec ? 9 : 6) : 4))
		    : (mtcolour ? 8 :
		       ((combined || smooth_alphatest) ? 6 : (smooth ? 4 : (multitextured ? 4 : (textured ? 2 : 0)))));

	/* MESA sets this from prog_data.fs->lock_scoreboard_on_first_thrsw
	 * (v3dx_draw.c:490 and :583), and sets that flag true whenever a thrsw is
	 * emitted after a TLB load has already been emitted (nir_to_vir.c:167-172).
	 * Meaning: "do not wait until the LAST thread switch to take the scoreboard
	 * lock -- take it on the FIRST one", which is required when the shader
	 * reads the tile buffer, because the read must not happen before the lock.
	 * An unlocked ldtlb shows up as a tile-boundary "sprinkle" artifact.
	 *
	 * Set for exactly the shaders that read the TLB (ldtlb), as MESA does --
	 * locking the scoreboard earlier than needed costs inter-thread parallelism
	 * on every other draw. No variant shader reads the TLB, so this is 0. */
	shader->do_scoreboard_wait_on_first_thread_switch = 0;

	/* PASSTHROUGH DEPTH WRITE. Every alphatest shader variant carries a
	 * `tlbu` Z write, and so do the four smooth-point shaders.
	 *
	 * fragment_shader_does_z_writes tells the hardware the FEP must STOP
	 * writing depth because the QPU will do it instead. Setting it on a
	 * shader that has no tlbu write would mean NO depth gets written at
	 * all -- breaking depth in the opposite direction -- so it must stay
	 * exactly in step with which shaders carry the instruction.
	 *
	 * turn_off_early_z_test is MESA's prog_data.fs->disable_ez: set for a
	 * fragment shader that writes Z or discards. This driver has no compiler
	 * to derive it, so it goes with the same predicate. On its own it fixes
	 * nothing, because it only moves WHEN the FEP writes, not who writes;
	 * the pair is what matters. The CfgBits eze/ezue pair is deliberately
	 * NOT widened to match: MESA keeps early_z_enable on for exactly this
	 * shader shape (a passthrough INVARIANT Z write is writes_z_from_fep,
	 * which v3dx_draw.c leaves ez_state enabled for), so eze=1 alongside
	 * turn_off_early_z_test=1 is the reference driver's own normal state,
	 * not a contradiction. */
	{
		/* `alphatest` and `smooth_alphatest` are exactly the two umbrella
		 * predicates that select an alphatest shader, so they map 1:1 onto
		 * the shaders that have the instruction -- which is the lockstep
		 * this flag requires. Setting it for a shader WITHOUT a tlbu write
		 * would stop depth being written at all. */
		/* `alphatest` stays true for a combined fog+alphatest draw (the fog
		 * predicate does not exclude it), and every combined fog+alphatest
		 * shader carries the same `or tlbu` write, so this predicate covers
		 * them -- no extra term needed. fog && !alphatest selects a fog-only
		 * shader, which has NO tlbu, and this stays FALSE for it. */
		/* The four smooth-point shaders carry the same tlbu write (they
		 * discard outside the disc). */
		/* D_SR_SMOOTH_SHAPE_ALPHATEST covers the two shapes the first two
		 * predicates miss: the untextured smooth family, and a lit draw's
		 * alpha test under GL_FLAT, where `alphatest` is set but the shader
		 * taken is a smooth one. Both carry the same tlbu write. */
		GLboolean zwrite_shader = (alphatest || smooth_alphatest || smooth_point ||
		                           smooth_shape_alphatest || mtalphatest) ? GL_TRUE : GL_FALSE;
		shader->turn_off_early_z_test      = zwrite_shader ? TRUE : FALSE;
		shader->fragment_shader_does_z_writes = zwrite_shader ? TRUE : FALSE;
	}
	shader->coordinate_shader_output_vpm_segment_size = 1;
	shader->coordinate_shader_input_vpm_segment_size = 1;
	shader->vertex_shader_output_vpm_segment_size = 2;
	/* A deliberate deviation from MESA, which on V3D 4.2 never uses separate
	 * input/output VPM segments -- vir.c:837-848 folds the input into the
	 * output segment and v3dx_draw.c:613-618 sends a literal 1 here, paired
	 * with VCM_CACHE_SIZE before every GL_SHADER_STATE. */
	/* TWO SECTORS WHENEVER THE INPUT EXCEEDS 8 WORDS, which is the formula and
	 * not a shape list -- align(words, 8) / 8:
	 *   lit textured   3 position + 2 texcoord + 3 normal  = 8  -> 1
	 *   lit real-w     4 position + 2 texcoord + 3 normal  = 9  -> 2
	 *   combined       3 position + 2 texcoord + 4 colour   = 9  -> 2
	 *   smooth tex cs  4 position + 2 texcoord + 4 colour   = 10 -> 2 */
	shader->vertex_shader_input_vpm_segment_size =
		(((combined || smooth_alphatest) && !lit) || (lit && needs_real_w)
		  || (lit && multitextured) || (lit && colormaterial) || mtcolour)
			? 2 : 1;
	/* A skinned draw adds five words: 14 (textured) or 12, two sectors. Its
	 * coordinate shader reads 3 + 4 + 1 = 8, one. The input and output blocks
	 * are shared, so the output segment is at least the input, as MESA's
	 * MAX2 at vir.c:845-848 makes it: an input row past the output segment
	 * reads wrong. */
	if (shape & D_SR_SKIN)
		shader->vertex_shader_input_vpm_segment_size = 2;
	shader->address_of_default_attribute_values = LE32(default_attr_values_address);

	shader->fragment_shader_code_address_rshift_3 = (ULONG)((ULONG)backend->shader_code_mem.hostptr + g_shader_offset[frag_code_offset]) >> 3;
	shader->fragment_shader_uniforms_address = LE32(unif_frag_address);
	shader->fragment_shader_4_way_threadable = TRUE;
	shader->fragment_shader_start_in_final_thread_section = FALSE;
	shader->fragment_shader_propagate_nans = TRUE;

	shader->vertex_shader_code_address_rshift_3 = (ULONG)((ULONG)backend->shader_code_mem.hostptr + g_shader_offset[vex_code_offset]) >> 3;
	shader->vertex_shader_uniforms_address = LE32(unif_vex_address);
	shader->vertex_shader_4_way_threadable = TRUE;
	shader->vertex_shader_start_in_final_thread_section = TRUE;
	shader->vertex_shader_propagate_nans = TRUE;

	/* A needs_real_w draw routes to the real-w coordinate shader (slot 13,
	 * COORDINATE_CLIPSPACE) -- position-only, generic across every variant,
	 * unchanged by which vertex shader is paired with it -- instead of the
	 * shared COORDINATE_TEXTURED (slot 1) every other variant reuses. Slot
	 * numbers, not byte offsets: the shaders are packed, so the address comes
	 * from g_shader_offset below rather than slot * 1024. Must
	 * agree with posbuf's own 4-component widening below, since the
	 * coordinate and vertex shaders consume the same attribute records. */
	/* THE BINNING PASS NEEDS THE SWAP TOO. It reads position from the same
	 * record, so a beswap draw pairs with slot 96 or the primitive is binned
	 * from reversed coordinates. needs_real_w stays the outer test: it is
	 * never set for a beswap draw, so no existing arm moves. */
	shader->coordinate_shader_code_address_rshift_3 = (ULONG)((ULONG)backend->shader_code_mem.hostptr + g_shader_offset[(shape & D_SR_SKIN) ? V3D_SLOT(V3D_SHADER_VARIANT_COORDINATE_SKIN) : (needs_real_w ? 13 : ((shape & D_SR_BESWAP) ? 96 : 1))]) >> 3;
	shader->coordinate_shader_uniforms_address = LE32(unif_coord_address);
	shader->coordinate_shader_4_way_threadable = TRUE;
	shader->coordinate_shader_start_in_final_thread_section = TRUE;
	shader->coordinate_shader_propagate_nans = TRUE;

	swivel = (ULONG*)shader;
	swivel[3] = LE32(swivel[3]);
	swivel[5] = LE32(swivel[5]);
	swivel[7] = LE32(swivel[7]);

	attrs.start      = dst + sizeof(v3d_gl_shader_state_record);
	attrs.used       = 0;
	attrs.capacity   = 5 * sizeof(v3d_gl_shader_state_attribute_record);
	attrs.overflowed = 0;
	backend->current_buf = &attrs;

	/* Direct fetch: one record per attribute, NULL addresses because the caller
	 * patches them in at rec[9], rec[13] and rec[17]. The ADDRESS is the only
	 * field patched -- the stride and maximum_index below are what every direct
	 * draw of this shape gets, since the template is cached on `shape` alone.
	 * The predicate that sets D_SR_DIRECT admits exactly three shapes:
	 * textured+smooth, textured, smooth. */
	/* Direct: one record per attribute instead of the fused (s,t,r,g)+(b,a)
	 * pair. The VPM advances by number_of_values_read_by_vertex_shader (Mesa's
	 * nir_to_vir.c: index += vattr_sizes[i]), so 3,2,4 puts s,t at words 3-4
	 * and r,g,b,a at 5-8 -- exactly where the shaders read them
	 * (g_vertex_shader_smooth_textured_assembly: rf11,3 rf12,4 rf14,5 .. rf17,8).
	 *
	 * vec_size is the SOURCE width: VEC_2 over a 2-float texcoord buffer and
	 * VEC_4 over a 4-float colour buffer. attr1 is the texcoord when textured,
	 * otherwise the colour, otherwise two zeros -- never a filler in front of
	 * the colour, which would move it off those words. */
	if (shape & D_SR_DIRECT)
	{
		/* INT + read_as_int_uint for the byteswap pair: the fetcher hands the
		 * shader the 32 bits as they lie in the app's array and the shader
		 * reverses them. Only the float attributes take it -- the colour
		 * record below is four bytes, and a byte has no byte order. */
		const UBYTE braw  = (shape & D_SR_BESWAP) ? TRUE : FALSE;
		const UBYTE btype = (shape & D_SR_BESWAP) ? v3d_ATTRIBUTE_INT
		                                          : v3d_ATTRIBUTE_FLOAT;

		glShaderStateAttributeRecord(backend, NULL, braw, FALSE, FALSE, v3d_VEC_3,
		                              btype, 3, 3, 0,
		                              0, 0xFFFFFF);
		/* vec_size stays v3d_VEC_4 whatever the component count -- the count
		 * is carried by number_of_values_read_by_vertex_shader, which is how
		 * every record in this driver is declared. */
		/* THE COLOUR RECORD READS THE APP'S ARRAY. Four unsigned bytes with
		 * normalized_int_type set: the hardware scales 0..255 to 0.0..1.0 and
		 * delivers four VPM words, which is what the shaders already expect at
		 * words 5-8. Bytes have no byte order, so no copy and no swap.
		 * Its stride is the app's vertex stride, which is per-DRAW while this
		 * template is cached per SHAPE -- so it goes in as zero and the caller
		 * patches it, as it does the address.
		 * s,t is still packed by the driver and keeps the float record. */
		if (textured && (shape & D_SR_SMOOTH))
		{
			glShaderStateAttributeRecord(backend, NULL, FALSE, FALSE, FALSE, v3d_VEC_2,
			                              v3d_ATTRIBUTE_FLOAT, 2, 0, 0,
			                              0, 0xFFFFFF);
			glShaderStateAttributeRecord(backend, NULL, FALSE, TRUE, FALSE, v3d_VEC_4,
			                              v3d_ATTRIBUTE_BYTE, 4, 0, 0,
			                              0, 0xFFFFFF);
		}
		else if (textured)
			glShaderStateAttributeRecord(backend, NULL, braw, FALSE, FALSE, v3d_VEC_4,
			                              btype, 2, 0, 0,
			                              0, 0xFFFFFF);
		else
			glShaderStateAttributeRecord(backend, NULL, FALSE, TRUE, FALSE, v3d_VEC_4,
			                              v3d_ATTRIBUTE_BYTE, 4, 0, 0,
			                              0, 0xFFFFFF);
		/* A skinned draw: the weights (floats, the array's component count; a
		 * missing one reads the default, which the shaders' weight masks
		 * zero) and the four palette indices as ONE word, unit k in bits
		 * 8k-8k+7, which the shaders unpack. Both read by the coordinate
		 * shader too. */
		if (shape & D_SR_SKIN)
		{
			ULONG wn = ((shape >> D_SR_WSIZE_SHIFT) & 3) + 1;

			glShaderStateAttributeRecord(backend, NULL, FALSE, FALSE, FALSE,
			                              (UBYTE)(wn == 4 ? v3d_VEC_4 : wn), v3d_ATTRIBUTE_FLOAT, 4, 4, 0,
			                              0, 0xFFFFFF);
			glShaderStateAttributeRecord(backend, NULL, TRUE, FALSE, FALSE,
			                              v3d_VEC_1, v3d_ATTRIBUTE_INT, 1, 1, 0,
			                              0, 0xFFFFFF);
		}
		backend->current_buf = saved_buf;
		return;
	}

	/* needs_real_w declares posbuf as a real 4-component record (x,y,z,w)
	 * instead of 3 -- both novrbvs/novrbcs (values read by vertex/coordinate
	 * shader) go to 4, since BOTH real-w shaders read the real w, and this
	 * shifts every later attribute record's VPM offset by +1, matching
	 * g_coordinate_shader_clipspace_assembly/
	 * g_vertex_shader_smooth_textured_clipspace_assembly/
	 * g_vertex_shader_multitexture_clipspace_assembly's own shifted
	 * ldvpmv_in offsets (v3d_assembler.c). */
	if (needs_real_w)
	{
		glShaderStateAttributeRecord(backend, posbuf, FALSE, FALSE, FALSE, v3d_VEC_4,
		                              v3d_ATTRIBUTE_FLOAT, 4, 4, 0, (4 * sizeof(float)), 0xFFFFFF);
	}
	else
	{
		glShaderStateAttributeRecord(backend, posbuf, FALSE, FALSE, FALSE, v3d_VEC_3,
		                              v3d_ATTRIBUTE_FLOAT, 3, 3, 0, (3 * sizeof(float)), 0xFFFFFF);
	}
	/* attr1 carries 4 components (r,g,b,a) when smooth instead of 2 (s,t).
	 * A combined draw declares attr1 as a real 4-component record (s,t,r,g)
	 * plus a SEPARATE attr2 record of 2 components (b,a), never one
	 * 6-component record: the hardware's vec_size field is only 2 bits, so
	 * 4 is the genuine maximum, and asking for 6 is undefined behaviour that
	 * corrupts the 3rd real component. See texbuf's own claim-site comment
	 * for the layout this produces. */
	/*
	 * THE LIT RECORD SHAPES. A lit draw carries NO colour record at all -- GL
	 * fixed-function lighting ignores the per-vertex colour -- and that is what
	 * pays for the normal without a fourth record:
	 *
	 *   lit untextured : posbuf(3) + normbuf(3)              = 2 records
	 *   lit textured   : posbuf(3) + texbuf(2 s,t) + normbuf(3) = 3 records
	 *
	 * Per-vertex attribute bytes go DOWN by 4 against the unlit equivalents.
	 *
	 * The normal rides the texbuf/texbuf2 parameters rather than one of its
	 * own: untextured it is texbuf, textured it is texbuf2. That keeps the
	 * `nwords > 17` test further down correct exactly as written.
	 *
	 * novrbcs is 0 for the normal, as it is for every non-position record: the
	 * binning pass runs the coordinate shader, which reads position only.
	 */
	if (lit && !textured)
	{
		/* texbuf carries the NORMAL here, 3 components, not a texcoord. */
		glShaderStateAttributeRecord(backend, texbuf, FALSE, FALSE, FALSE, v3d_VEC_3,
		                              v3d_ATTRIBUTE_FLOAT, 3, 0, 0, (3 * sizeof(float)), 0xFFFFFF);
	}
	else if (lit && multitextured)
	{
		/* FOUR components, both texcoord pairs, and the normal follows in
		 * texbuf2 exactly as it does for the lit textured arm below. */
		glShaderStateAttributeRecord(backend, texbuf, FALSE, FALSE, FALSE, v3d_VEC_4,
		                              v3d_ATTRIBUTE_FLOAT, 4, 0, 0, (4 * sizeof(float)), 0xFFFFFF);
	}
	else if (lit && textured)
	{
		/* TWO components, s and t, and NOT the `i` below -- a lit textured draw
		 * satisfies `combined`, so `i` would be 4 and declare a 4-component
		 * record over a buffer holding 2 floats per vertex. That does not merely
		 * read two words of rubbish: every attribute record's VPM offset follows
		 * the one before it, so a 4-word record here pushes the normal from words
		 * 5-7 to words 7-9 and the shader reads its normal from whatever sits at
		 * 5-7. The lit colour then tracks nothing recognisable. */
		glShaderStateAttributeRecord(backend, texbuf, FALSE, FALSE, FALSE, v3d_VEC_2,
		                              v3d_ATTRIBUTE_FLOAT, 2, 0, 0, (2 * sizeof(float)), 0xFFFFFF);
	}
	else
	{
		i = combined ? 4 : (smooth ? 4 : (multitextured ? 4 : 2));
		glShaderStateAttributeRecord(backend, texbuf, FALSE, FALSE, FALSE, v3d_VEC_4,
		                              v3d_ATTRIBUTE_FLOAT, i, 0, 0, (i * sizeof(float)), 0xFFFFFF);
	}

	if (lit && textured)
	{
		/* texbuf2 carries the normal, 3 components rather than the 2 a combined
		 * draw's (b,a) tail uses. */
		glShaderStateAttributeRecord(backend, texbuf2, FALSE, FALSE, FALSE, v3d_VEC_3,
		                              v3d_ATTRIBUTE_FLOAT, 3, 0, 0, (3 * sizeof(float)), 0xFFFFFF);
	}
	else if (lit && colormaterial)
	{
		/* Lit UNTEXTURED with colour material: texbuf is the normal and texbuf2
		 * is the COLOUR, four components. This shape leaves texbuf2 free, so it
		 * still has three records and needs no fourth. */
		if (vbocol)
			glShaderStateAttributeRecord(backend, texbuf2, FALSE, TRUE, FALSE, v3d_VEC_4,
			                              v3d_ATTRIBUTE_BYTE, 4, 0, 0, 0, 0xFFFFFF);
		else
			glShaderStateAttributeRecord(backend, texbuf2, FALSE, FALSE, FALSE, v3d_VEC_4,
			                              v3d_ATTRIBUTE_FLOAT, 4, 0, 0, (4 * sizeof(float)), 0xFFFFFF);
	}
	else if (combined || smooth_alphatest)
	{
		glShaderStateAttributeRecord(backend, texbuf2, FALSE, FALSE, FALSE, v3d_VEC_2,
		                              v3d_ATTRIBUTE_FLOAT, 2, 0, 0, (2 * sizeof(float)), 0xFFFFFF);
	}
	else if (mtcolour)
	{
		/* Unlit multitextured with the vertex colour: texbuf2 is r,g,b,a,
		 * after texbuf's s0,t0,s1,t1 -- VPM words 7-10, where
		 * g_vertex_shader_multitexture_colour_assembly reads them. */
		glShaderStateAttributeRecord(backend, texbuf2, FALSE, FALSE, FALSE, v3d_VEC_4,
		                              v3d_ATTRIBUTE_FLOAT, 4, 0, 0, (4 * sizeof(float)), 0xFFFFFF);
	}

	/* THE FOURTH RECORD, and the only shape that has one: lit, textured and
	 * tracking the vertex colour. It goes LAST so the position, texcoord and
	 * normal inputs keep their three-record indices. */
	if (lit && textured && colormaterial)
	{
		if (vbocol)
			glShaderStateAttributeRecord(backend, colbuf, FALSE, TRUE, FALSE, v3d_VEC_4,
			                              v3d_ATTRIBUTE_BYTE, 4, 0, 0, 0, 0xFFFFFF);
		else
			glShaderStateAttributeRecord(backend, colbuf, FALSE, FALSE, FALSE, v3d_VEC_4,
			                              v3d_ATTRIBUTE_FLOAT, 4, 0, 0, (4 * sizeof(float)), 0xFFFFFF);
	}

	backend->current_buf = saved_buf;
}

/* Driver-private memo records, laid out normally (see the texture cache). */
#pragma pack(push, 4)

/* The shader state record template: d_BuildShaderRecord's output for one
 * shape with every per-draw address 0. The per-draw words are whole LE32
 * words that no other field and no swivel touches (record words 2, 4, 6 and
 * 8, word 0 of each attribute record), so the template with those words
 * patched is the record d_BuildShaderRecord writes for the draw. Keyed on
 * the builder's inputs; the generation and state_buf block are in the key
 * too, though the template itself names no state_buf address. */
typedef struct
{
	v3d_u8* sb_start;
	void*   code_base;
	v3d_u32 gen;
	ULONG   frag_code_offset, vex_code_offset, shape;
	int     valid;
} d_srec_key;

/* The default-attribute block: its contents never change
 * (g_default_values_buff is only read), so one block serves a whole
 * control-list generation and state_buf block. */
typedef struct
{
	v3d_u8* sb_start;
	v3d_u32 gen;
	ULONG   addr;
	int     valid;
} d_defattr_memo;

/* The vertex and coordinate uniform blocks. Their 80 bytes are a function of
 * CombinedMatrix (tracked by g_mglv3d_combined_serial: m_CombineMatrices is
 * its only writer and bumps it), use_clip_space, sx, sy, sz, az and FPCR
 * (sx*2.0f rounds only on overflow, but it is an FPU result).
 *
 * A LIT draw appends a uniform tail, so the key carries three more terms:
 * `lit_key` (lit, lit_n and lit_spot in one word, so one compare: the block
 * sizes and the tail's layout differ), `light_serial` (bumped by every lighting call --
 * without it a second lit draw in one frame reuses the first's block, every other
 * term still matching) and `light_mask` SEPARATELY, because the tail is compacted
 * so which light lands in it depends on the mask. No new matrix term:
 * g_mglv3d_combined_serial already covers the modelview and its inverse.
 *
 * ONE slot, not two. A scene that alternates lit and unlit draws therefore
 * rewrites the block every draw -- 20 to 36 swap_float32_into calls -- which is
 * a throughput question, never a correctness one. Two slots indexed by `lit` would
 * fix it if it ever measures. */
typedef struct
{
	v3d_u8* sb_start;
	v3d_u32 gen;
	ULONG   serial, fpcr, sx, sy, sz, az;
	ULONG   vu, cu;
	ULONG   light_serial, light_mask;
	int     clip, lit_key, valid;
} d_vu_memo;

/* The ClipWindow rectangle and the viewport UWORDs: pure functions of these
 * inputs, the float-to-integer conversions rounding under FPCR. */
typedef struct
{
	v3d_u8* sb_start;
	v3d_u32 gen;
	ULONG   fpcr, sx, sy, ax, ay;
	v3d_u16 width, height, sc_x, sc_y, sc_w, sc_h;
	UWORD   cw_l, cw_b, cw_w, cw_h;
	UWORD   vp_sx, vp_sy, vp_ax, vp_ay;
	v3d_u8  sc_en, valid;
} d_rect_memo;

/* The four fixed-colour uniform words, byte-swapped: a function of
 * fixed_color and FPCR (the divides round under it). */
typedef struct
{
	v3d_u8* sb_start;
	v3d_u32 gen;
	ULONG   fpcr, fixed_color;
	ULONG   words[4];
	int     valid;
} d_color_memo;

/* The eight fog uniform words, byte-swapped: a function of the fog mode,
 * start, end, density, colour and FPCR. */
typedef struct
{
	v3d_u8* sb_start;
	v3d_u32 gen;
	ULONG   fpcr, start, end, density;
	ULONG   words[8];
	v3d_u8  mode, r, g, b;
	int     valid;
} d_fog_memo;

#pragma pack(pop)

/* Transform-feedback dedup (gl_EmitPrimitiveV3DExOne), at file scope so
 * mglv3d_ContextSwitch can force a re-emit. */
static v3d_u32 s_tf_gen  = 0xFFFFFFFFUL;
static int     s_tf_prim = -1;

static d_srec_key     s_srec;
static ULONG          s_srec_tpl[D_SR_MAXWORDS];
static d_defattr_memo s_defattr;
static d_vu_memo      s_vum;
static d_rect_memo    s_rectm;
static d_color_memo   s_colm;
static d_fog_memo     s_fogm;

/* Copies the memoized fixed-colour words to dst when the key matches. */
static inline int d_ColorMemoCopy(ULONG* dst, const V3DContext* backend, const v3d_u8* sb_start, ULONG fpcr)
{
	if (s_colm.valid && s_colm.gen == g_v3d_cl_generation && s_colm.sb_start == sb_start &&
	    s_colm.fpcr == fpcr && s_colm.fixed_color == backend->fixed_color)
	{
		dst[0] = s_colm.words[0];
		dst[1] = s_colm.words[1];
		dst[2] = s_colm.words[2];
		dst[3] = s_colm.words[3];
		return 1;
	}
	return 0;
}

/* Memoizes the four words just computed at src. */
static inline void d_ColorMemoStore(const ULONG* src, const V3DContext* backend, v3d_u8* sb_start, ULONG fpcr)
{
	s_colm.words[0]    = src[0];
	s_colm.words[1]    = src[1];
	s_colm.words[2]    = src[2];
	s_colm.words[3]    = src[3];
	s_colm.fixed_color = backend->fixed_color;
	s_colm.fpcr        = fpcr;
	s_colm.gen         = g_v3d_cl_generation;
	s_colm.sb_start    = sb_start;
	s_colm.valid       = 1;
}

/* Copies the memoized fog words to dst when the key matches. */
static inline int d_FogMemoCopy(ULONG* dst, const V3DContext* backend, const v3d_u8* sb_start, ULONG fpcr)
{
	int k;

	if (s_fogm.valid && s_fogm.gen == g_v3d_cl_generation && s_fogm.sb_start == sb_start && s_fogm.fpcr == fpcr &&
	    s_fogm.start == d_Bits(&backend->fog_start) && s_fogm.end == d_Bits(&backend->fog_end) &&
	    s_fogm.density == d_Bits(&backend->fog_density) && s_fogm.mode == backend->fog_mode &&
	    s_fogm.r == backend->fog_r && s_fogm.g == backend->fog_g && s_fogm.b == backend->fog_b)
	{
		for (k = 0; k < 8; k++)
			dst[k] = s_fogm.words[k];
		return 1;
	}
	return 0;
}

/* Memoizes the eight words just computed at src. */
static inline void d_FogMemoStore(const ULONG* src, const V3DContext* backend, v3d_u8* sb_start, ULONG fpcr)
{
	int k;

	for (k = 0; k < 8; k++)
		s_fogm.words[k] = src[k];
	s_fogm.start    = d_Bits(&backend->fog_start);
	s_fogm.end      = d_Bits(&backend->fog_end);
	s_fogm.density  = d_Bits(&backend->fog_density);
	s_fogm.mode     = backend->fog_mode;
	s_fogm.r        = backend->fog_r;
	s_fogm.g        = backend->fog_g;
	s_fogm.b        = backend->fog_b;
	s_fogm.fpcr     = fpcr;
	s_fogm.gen      = g_v3d_cl_generation;
	s_fogm.sb_start = sb_start;
	s_fogm.valid    = 1;
}

/* The ClipWindow rectangle (out[0..3] = left, top, width, height) and the
 * viewport packet UWORDs (out[4..7] = sx, sy, ax, ay doubled). Out of line so
 * its float temporaries do not cost gl_EmitPrimitiveV3DEx a saved FP register
 * on every draw; gl_EmitPrimitiveV3DEx memoizes the result (s_rectm). */
static __attribute__((noinline)) void d_ClipRectCompute(GLcontext context, UWORD* out)
{
	V3DContext* backend = &context->backend;
	LONG cw_l, cw_b, cw_r, cw_t;
	LONG vp_l, vp_r, vp_t, vp_b;
	float hx = context->sx < 0.0f ? -context->sx : context->sx;
	float hy = context->sy < 0.0f ? -context->sy : context->sy;

	/* NAMING TRAP, read before editing: cw_b is named for ClipWindow's
	 * "bottom pixel coordinate" field, but that field is top-origin here
	 * (see below), so cw_b holds the rectangle's TOP edge and cw_t holds
	 * its BOTTOM edge. The vp_/sc_ locals use t=top, b=bottom the normal
	 * way round. Hence the deliberate-looking cw_b = max(sc_t, vp_t)
	 * pairings: they are correct, not transposed. */

	vp_l = (LONG)(context->ax - hx);
	vp_r = (LONG)(context->ax + hx);
	vp_t = (LONG)(context->ay - hy);
	vp_b = (LONG)(context->ay + hy);

	if (backend->scissor_enable)
	{
		/* ClipWindow's y is TOP-origin on this hardware, despite the
		 * packet field being named "bottom pixel coordinate". Feeding it
		 * a bottom-origin y flips the rectangle about the drawable.
		 *
		 * GLScissor already stores the rect top-origin (it computes
		 * height - y - h from GL's bottom-origin y), so pass it
		 * straight through rather than converting back. */
		LONG sc_l = (LONG)backend->scissor_x;
		LONG sc_t = (LONG)backend->scissor_y;
		LONG sc_r = sc_l + (LONG)backend->scissor_w;
		LONG sc_b = sc_t + (LONG)backend->scissor_h;

		cw_l = (sc_l > vp_l) ? sc_l : vp_l;
		cw_b = (sc_t > vp_t) ? sc_t : vp_t;
		cw_r = (sc_r < vp_r) ? sc_r : vp_r;
		cw_t = (sc_b < vp_b) ? sc_b : vp_b;
	}
	else
	{
		cw_l = vp_l;
		cw_b = vp_t;
		cw_r = vp_r;
		cw_t = vp_b;
	}

	/* Clamp to the drawable last, so neither the viewport nor the scissor
	 * can push the binner's rectangle off the render target. */
	if (cw_l < 0) cw_l = 0;
	if (cw_b < 0) cw_b = 0;
	if (cw_r > (LONG)context->DrawWidth)  cw_r = (LONG)context->DrawWidth;
	if (cw_t > (LONG)context->DrawHeight) cw_t = (LONG)context->DrawHeight;

	out[0] = (UWORD)cw_l;
	out[1] = (UWORD)cw_b;
	out[2] = (UWORD)((cw_r > cw_l) ? (cw_r - cw_l) : 0);
	out[3] = (UWORD)((cw_t > cw_b) ? (cw_t - cw_b) : 0);

	/* gl_EmitCullBlendState's viewport packet values (viewport.c's centre and
	 * half-extents, doubled). */
	out[4] = (UWORD)(context->sx * 2.0f);
	out[5] = (UWORD)(context->sy * 2.0f);
	out[6] = (UWORD)(context->ax * 2.0f);
	out[7] = (UWORD)(context->ay * 2.0f);
}


#include "drawvbo.h"
static d_vbo_draw *s_vbo = NULL;

/*
 * THE MULTI-LIGHT TIER of a lit draw: 0 keeps the one-light shaders, 2, 4 or 8
 * takes the multi-light shader that holds every enabled light (the unused
 * slots are padded, see the tail writer). *spot says which of the two sets:
 * set when any enabled light is a spot (cutoff other than 180), so the draw
 * takes the spot twins, whose light block also works out GL's spot factor;
 * clear, the plain multi-light shaders.
 * *local is set under GL_LIGHT_MODEL_LOCAL_VIEWER, with any light on: the
 * local-viewer twins, the only shaders that work out the view direction per
 * vertex; they read the spot twins' words, so *spot is set with it.
 *
 * 0 when at most one light is on, it is not a spot, it has no distance
 * attenuation -- a directional light never has any, GL ignores the factors at
 * w = 0 -- and the viewer is at infinity: the one-light shader, which lights
 * the first enabled light only. With realw set (the real-w shape), a lone
 * point light takes the tier too: the one-light real-w shader takes the light
 * vector from the position before the divide by w.
 */
static int d_LitTier(GLcontext context, int* spot, int* local, int realw)
{
	const MGLLight* one = NULL;
	int n = 0;
	int k;

	*spot = 0;
	*local = 0;
	for (k = 0; k < MGL_MAX_LIGHTS; k++)
	{
		if (context->LightMask & (1U << k))
		{
			if (context->Light[k].SpotCutoff != 180.0f)
				*spot = 1;
			one = &context->Light[k];
			n++;
		}
	}
	if (n == 0)
		return 0;
	if (context->LightModelLocalViewer)
	{
		*spot = 1;
		*local = 1;
	}
	else if (n == 1 && !*spot && (one->Position[3] == 0.0f ||
	                              (!realw && one->ConstantAttenuation == 1.0f && one->LinearAttenuation == 0.0f &&
	                               one->QuadraticAttenuation == 0.0f)))
		return 0;
	return (n <= 2) ? 2 : ((n <= 4) ? 4 : 8);
}

/*
 * A light's five spot words for the spot twins (see v3d_assembler.c,
 * g_lit_n_spot_light_assembly), into its 20 at t: the spot axis REVERSED and
 * normalised, D (words 3-5), so that the shader's D . Lhat is GL's cosine
 * between the axis and the direction from the light to the vertex; the
 * exponent (word 9); and the cone word cos(cutoff) x 2^21 - 1 (word 10), which
 * the shader's step turns into 1 at that cosine and above, 0 below it. The
 * axis is in eye space already (light.c, GL_SPOT_DIRECTION).
 *
 * A light that is not a spot (cutoff 180), and NULL for a padding slot, get
 * D = 0, exponent 0 and -2^22: the step is 1 whatever the cosine and the power
 * exp2(0) = 1, so it lights exactly as in the plain shaders. glLightf keeps the
 * exponent in [0,128] and the cutoff in [0,90] or 180 (GL 1.1), which keeps
 * the shader's power finite.
 */
static void d_LitTailSpot(FLOAT* t, const MGLLight* L)
{
	GLfloat dx = 0.0f, dy = 0.0f, dz = 0.0f;
	GLfloat e = 0.0f, cone = -4194304.0f;

	if (L != NULL && L->SpotCutoff != 180.0f)
	{
		GLfloat len2 = L->SpotDirection[0] * L->SpotDirection[0]
		             + L->SpotDirection[1] * L->SpotDirection[1]
		             + L->SpotDirection[2] * L->SpotDirection[2];

		/* A zero axis (GL leaves it undefined) stays zero: the cosine is 0,
		 * so the cone holds the vertex only at a cutoff of 90. In double, as
		 * the directional light below: no sqrtf or cosf in libm881lite. */
		if (len2 > 0.0f)
		{
			double len = sqrt((double)len2);
			GLfloat r = (GLfloat)(-1.0 / len);
			dx = L->SpotDirection[0] * r;
			dy = L->SpotDirection[1] * r;
			dz = L->SpotDirection[2] * r;
		}
		e = L->SpotExponent;
		cone = (GLfloat)(cos((double)L->SpotCutoff * 0.017453292519943295) * 2097152.0 - 1.0);
	}
	swap_float32_into(&t[3], dx); swap_float32_into(&t[4], dy); swap_float32_into(&t[5], dz);
	swap_float32_into(&t[9], e); swap_float32_into(&t[10], cone);
}

/*
 * One light's tail words for the multi-light shaders, in their read order:
 * position, k0 k1 k2, ambient product, diffuse product, specular product (15
 * words); with spot set, for the spot twins, the spot axis after the position
 * and the exponent and cone word after k0 k1 k2 (20 words, d_LitTailSpot). The
 * position is in eye space already (light.c transforms GL_POSITION by the
 * modelview in force at glLightfv). A directional light becomes a far point
 * with k = (1,0,0) -- the shader has no branch, and GL ignores attenuation at
 * w = 0 -- exactly as the one-light shader takes it. NULL: an unused slot,
 * padded with a far point and zero products (never at the origin, which would
 * be rsqrt(0) in the shader).
 */
static void d_LitTailLight(GLcontext context, FLOAT* t, const MGLLight* L, int li, int spot)
{
	const GLfloat K = 100000000.0f;
	GLfloat px = 0.0f, py = 0.0f, pz = K;
	GLfloat k0 = 1.0f, k1 = 0.0f, k2 = 0.0f;
	int ko = spot ? 6 : 3;          /* where k0 k1 k2 go */
	int po = spot ? 11 : 6;         /* where the three products go */
	int c;

	if (L != NULL)
	{
		GLfloat w = L->Position[3];

		px = L->Position[0]; py = L->Position[1]; pz = L->Position[2];
		if (w == 0.0f)
		{
			/* Normalised first, so the far point is 1e8 away whatever the
			 * direction's length: a long one (|dir| above ~1e11) would make
			 * the shader's L.L overflow, and d = d2 * rsqrt(d2) = inf * 0 a
			 * NaN that poisons every light's sum on the vertex. */
			GLfloat len2 = px * px + py * py + pz * pz;

			if (len2 > 0.0f)
			{
				/* In double: (float)sqrt((double)f) becomes sqrtf, which the
				 * library's 68881 maths (libm881lite) does not have. */
				double len = sqrt((double)len2);
				GLfloat r = (GLfloat)((double)K / len);
				px *= r; py *= r; pz *= r;
			}
			else
			{
				px = 0.0f; py = 0.0f; pz = K;
			}
		}
		else
		{
			if (w != 1.0f)
			{
				GLfloat r = 1.0f / w;
				px *= r; py *= r; pz *= r;
			}
			k0 = L->ConstantAttenuation;
			k1 = L->LinearAttenuation;
			k2 = L->QuadraticAttenuation;
			/* glLightf refuses negative factors; all three zero would be a
			 * recip(0) = inf, and inf * 0 (a light that adds nothing here)
			 * a NaN. A tiny k0 keeps it finite: the light saturates, as GL's
			 * infinite factor does, and adds 0 where it should. */
			if (k0 <= 0.0f && k1 <= 0.0f && k2 <= 0.0f)
				k0 = 1e-20f;
		}
	}
	swap_float32_into(&t[0], px); swap_float32_into(&t[1], py); swap_float32_into(&t[2], pz);
	if (spot)
		d_LitTailSpot(t, L);
	swap_float32_into(&t[ko], k0); swap_float32_into(&t[ko + 1], k1); swap_float32_into(&t[ko + 2], k2);
	for (c = 0; c < 3; c++)
	{
		/* GL attenuates a light's ambient term (and the spot factor scales
		 * it too), so it is here per light and not in the base colour (see
		 * the caller). */
		swap_float32_into(&t[po + c],     L ? L->Ambient[c] * context->Material.Ambient[c] : 0.0f);
		swap_float32_into(&t[po + 3 + c], L ? context->LitDiffuse[li][c] : 0.0f);
		swap_float32_into(&t[po + 6 + c], L ? context->LitSpecular[li][c] : 0.0f);
	}
}

/*
 * A skinned draw's vertex uniforms and its palette (v3d_assembler.c, the
 * skinned shaders): scale_p, scale_p_y, the palette's address, the index
 * mask and fill (the bytes of the index word the array has; the current
 * indices in the others, ARB_matrix_palette 2.7-2.8), c, a and b
 * (w_k = a_k w_in_k + b_k (1 - c . w_in): the active units and
 * GL_WEIGHT_SUM_UNITY_ARB), twelve TMU configs, the projection in the M_XY
 * order, z_scale, z_offset. The palette is 64 matrices of three 16-byte rows,
 * 16-byte aligned: the palette's, or under vertex blending alone the four
 * units' (GL_MODELVIEWn_ARB). *mix: the address of the constant indices
 * 0,1,2,3 such a draw reads, 0 when they come from a buffer.
 */
static __attribute__((noinline)) ULONG d_SkinUniforms(GLcontext context, V3DContext *backend,
                                                     v3d_mem *sm, v3d_static_buffer *sb, ULONG *mix)
{
	const Matrix *P = CurrentP;
	GLfloat a[4], b[4], c[4];
	UBYTE *raw;
	ULONG *pal, *u, fill;
	int i, r, k, n = context->ActiveVertexUnits, ws = s_vbo->wsize;
	int count = context->MatrixPalette_State ? MGL_MAX_PALETTE_MATRICES : MGL_MAX_VERTEX_UNITS;

	raw = (UBYTE *)v3d_cl_claim_fast(&context->device, sm, sb,
	                                 MGL_MAX_PALETTE_MATRICES * 48 + 16, &backend->frame);
	pal = (ULONG *)(((ULONG)raw + 15) & ~15UL);
	for (i = 0; i < count; i++)
	{
		const Matrix *M = p_UnitMatrix(context, i, i);

		for (r = 0; r < 3; r++)
			for (k = 0; k < 4; k++)
				swap_float32_into(&pal[i * 12 + r * 4 + k], M->v[k * 4 + r]);
	}

	for (k = 0; k < 4; k++)
	{
		a[k] = (k < n && k < ws) ? 1.0f : 0.0f;
		b[k] = 0.0f;
		c[k] = 0.0f;
	}
	/* GL_WEIGHT_SUM_UNITY_ARB: unit <size> takes 1 minus the array's weights
	 * (ARB_vertex_blend 2.7); a full-size array leaves it no unit. */
	if (context->WeightSumUnity_State && ws < MGL_MAX_VERTEX_UNITS)
	{
		for (k = 0; k < ws; k++)
			c[k] = 1.0f;
		if (ws < n)
			b[ws] = 1.0f;
	}

	u = (ULONG *)v3d_cl_claim_fast(&context->device, sm, sb, 47 * sizeof(ULONG), &backend->frame);
	swap_float32_into(&u[0], context->sx * 2.0f);
	swap_float32_into(&u[1], context->sy * context->DrawYScale);
	u[2] = LE32((ULONG)pal);
	u[3] = LE32(s_vbo->isize >= 4 ? 0xFFFFFFFFUL : (1UL << (8 * s_vbo->isize)) - 1);
	for (fill = 0, k = s_vbo->isize; k < 4; k++)
		fill |= (ULONG)context->CurrentMatrixIndex[k] << (8 * k);
	u[4] = LE32(fill);
	for (k = 0; k < 4; k++)
	{
		swap_float32_into(&u[5 + k], c[k]);
		swap_float32_into(&u[9 + k], a[k]);
		swap_float32_into(&u[13 + k], b[k]);
	}
	for (i = 0; i < 12; i++)
		u[17 + i] = LE32(0xFFFFFFFCUL);
	for (r = 0; r < 4; r++)
		for (k = 0; k < 4; k++)
			swap_float32_into(&u[29 + r * 4 + k], P->v[k * 4 + r]);
	swap_float32_into(&u[45], context->sz);
	swap_float32_into(&u[46], context->az);

	*mix = 0;
	if (!s_vbo->mix)
	{
		UBYTE *m = (UBYTE *)v3d_cl_claim_fast(&context->device, sm, sb, 4, &backend->frame);

		m[0] = 0; m[1] = 1; m[2] = 2; m[3] = 3;
		*mix = (ULONG)m;
	}
	return (ULONG)u;
}

static void gl_EmitPrimitiveV3DExOne(GLcontext context, int* indices, int count, UBYTE primType, GLboolean use_clip_space, int chunk_size, const mglv3d_indexed_draw *ix)
{
	V3DContext* backend = &context->backend;
	UWORD* idxbuf = NULL;
	ULONG idxbytes = 0;
	GLboolean pos_cached = GL_FALSE;
	GLboolean const_color = GL_FALSE;
	GLboolean direct = GL_FALSE;
	GLboolean vbo_rec = GL_FALSE;
	GLboolean direct_rec = GL_FALSE;
	GLboolean vbo_cm = GL_FALSE;
	GLboolean vbo_skin = GL_FALSE;
	ULONG rare_bits = 0;                /* D_SR_VBOCOL, D_SR_SKIN and its weight count, D_SR_SEPSPEC */
	ULONG skin_recs = 0;                /* a skinned draw's two extra attribute records */
	ULONG sep_flat = 0;                 /* separate specular's flat-shade varyings */
	ULONG skin_mix = 0;
	ULONG skin_unif = 0;
	GLboolean beswap = GL_FALSE;

	/* Once any earlier draw this frame has marked it corrupted (a state_buf
	 * grow mid-sequence -- see the check further down in this same
	 * function), every subsequent draw call in the frame is dropped here
	 * immediately: no buffer claims, no binning emission, nothing.
	 * gl_FramePresent refuses to submit this frame regardless, and skipping
	 * the work also keeps a frame that needs more room after the first grow
	 * from triggering more of them. Self-clears next frame --
	 * frame_corrupted only resets in gl_FrameBegin. */
	if (backend->frame_corrupted)
		return;

	/* OFF IN THE RESIDENT LIBRARY. These four are in neither minigl.fd nor any
	 * client header, so nothing linked against minigl.library can read them,
	 * and every game on it would pay four per-draw updates for numbers no
	 * client of it can see. build_lib_gcc_nolog.sh -- the archive that library
	 * links -- passes the flag; every other build keeps the census, which the
	 * demos link gl/src directly to read. */
#ifndef MGLV3D_NO_FRAME_CENSUS
	g_mglv3d_frame_prim_calls++;
	g_mglv3d_frame_prim_verts += count;
	if (count > g_mglv3d_frame_prim_maxcount) g_mglv3d_frame_prim_maxcount = count;
	if (primType < 8) g_mglv3d_frame_prim_types_seen |= (1 << primType);
#endif
	ULONG default_attr_values_address;
	FLOAT* posbuf;
	/* Lit draws only: the object-space normal, fused onto the end of the posbuf
	 * claim. It is then handed to d_BuildShaderRecord through the texbuf or
	 * texbuf2 parameter depending on whether the draw is textured -- see the
	 * claim site and d_BuildShaderRecord's own lit record comment. */
	FLOAT* normbuf = NULL;
	FLOAT* colbuf  = NULL;   /* GL_COLOR_MATERIAL only; fused behind normbuf */
	FLOAT* texbuf;
	FLOAT* texbuf2; /* combined and smooth_alphatest only: b,a split out of
	                 * texbuf -- see texbuf's own claim site for why. */
	ULONG unif_vex_address, unif_coord_address, unif_frag_address;
	int unif_frag_pre_capacity;
	v3d_my_uniforms* vu;
	v3d_my_uniforms* cu;
	FLOAT* col;
	float scale_p;
	float scale_p_y;
	ULONG staterecordAddress;
	v3d_gl_shader_state_record* shader;
	ULONG* swivel;
	int i;
	GLboolean textured;
	V3DTexture* bound_tex;
	ULONG textureShaderStateAddress = 0, textureSamplerStateAddress = 0;
	GLboolean smooth;
	GLboolean combined;
	GLboolean fog;
	GLboolean alphatest;
	GLboolean smooth_alphatest;
	GLboolean smooth_untex_alphatest;
	GLboolean lit_alphatest;
	/* Which alphatest shader slot the current alpha_func selects, for each
	 * of the shapes that carry an alpha test. Only meaningful when the
	 * matching umbrella predicate is GL_TRUE, and only evaluated then. */
	ULONG alphatest_code_offset = 0;
	ULONG smooth_alphatest_code_offset = 0;
	ULONG fog_alphatest_code_offset = 0;
	ULONG smooth_fog_alphatest_code_offset = 0;
	/* These two fold in the fog arm, because their families are contiguous and
	 * laid out plain-then-fogged, so one switch covers both. */
	ULONG smooth_untex_alphatest_code_offset = 0;
	ULONG lit_alphatest_code_offset = 0;
	GLboolean multitextured;
	V3DTexture* bound_tex2;
	ULONG textureShaderStateAddress2 = 0, textureSamplerStateAddress2 = 0;
	ULONG vex_code_offset, frag_code_offset;
	GLboolean replace_white;
	int replace_kind;
	GLboolean env_add;
	GLboolean env_blend;
	GLboolean env_decal;
	GLboolean clipspace_combined;
	GLboolean clipspace_multitextured;
	GLboolean lit;
	int lit_n;
	int lit_spot;
	int lit_local;
	int lit_ofs;
	int lit_key;
	GLboolean colormaterial;
	GLboolean sepspec;          /* the SEPSPEC pair: see where it is decided */
	GLboolean mt_colour;
	GLboolean mt_alphatest;
	ULONG     mt_bits;          /* D_SR_MTCOLOUR | D_SR_MTALPHATEST, from the two above */
	GLboolean needs_real_w;
	GLboolean draw_has_real_w;
	GLboolean real_w_combined;
	int multitex_env;
	GLboolean smooth_point;
	/* GL_TEXTURE -- see v_TexMatrixActive for why the texture matrix is
	 * applied on the way into the attribute buffer and nowhere earlier.
	 * `texmat_on` is resolved once, below. */
	volatile v_TexMatrix texmat;
	int texmat_on;
	/* This draw's state_buf/state_mem slot, loaded once: nothing this function
	 * calls writes build_slot, and GCC cannot know that, so it would recompute
	 * both addresses for every claim. */
	v3d_static_buffer* sb;
	v3d_mem* sm;
	MGLVertex* vb;
	int seq;   /* indices is the identity list s_seq */
	ULONG fpcr;
	d_texcache_entry* tex0_entry = NULL;

	/* gl_EnsureShaders returns 0 at once when shaders_ready is set; the flag
	 * is tested here so a ready context makes no call. */
	if (!backend->shaders_ready && gl_EnsureShaders(context) != 0)
	{
		D(("gl_EmitPrimitiveV3D: gl_EnsureShaders failed, dropping\n"));
		return;
	}

	/* Every cache below keys on g_v3d_cl_generation, NOT build_slot.
	 * build_slot is a 2-slot toggle, and a cache only ever sees the slot
	 * values that a DRAW observes. An intermediate render pass (context.c's
	 * doing_intermediate_pass path) flips the slot mid-frame; if no draw
	 * follows it in that frame, the end-of-frame flip returns the slot to the
	 * value already cached, and the next frame would reuse addresses into a
	 * state_buf that has since been reset. g_v3d_cl_generation is monotonic
	 * and bumped at every CL reset and at both flip sites, so no sequence of
	 * flips can return a value a cache has already seen. It is also
	 * process-global and never reset, so it survives a context being torn
	 * down and reopened. The state_buf block's start is in every key too. */
	fpcr = d_ReadFPCR();


	sb = &backend->state_buf[backend->build_slot];
	sm = &backend->state_mem[backend->build_slot];
	backend->current_buf = sb;

	/*
	 * `textured` gates every texture-specific piece below (attr1 content,
	 * fragment uniforms, varying count, which fragment shader code address is
	 * used) -- matching PrepTexCoords' own original gating condition
	 * (Texture2D_State[0] + a non-NULL bound texture object), minus the
	 * Warp3D-specific texel-space conversion that condition also gates in the
	 * original (see PrepTexCoords' own comment on why that is not ported). The
	 * texture's shader/sampler state records come from the texture
	 * state-record cache (s_texcache) when this generation already holds
	 * them, and from v3d_texture_emit_state otherwise.
	 */
	bound_tex = (context->Texture2D_State[0] == GL_TRUE)
	            ? context->textureObjects[context->CurrentBinding] : NULL;
	/* INCOMPLETE TEXTURES DO NOT TEXTURE. glBindTexture creates the object on
	 * first bind (GL 1.1 3.8.8), so an object can exist with no level 0 yet --
	 * width 0, no GPU allocation. GL disables texturing for such a unit, and
	 * sampling it here would emit state for memory that was never allocated. */
	if (bound_tex != NULL && bound_tex->width == 0)
		bound_tex = NULL;
	textured = (bound_tex != NULL) ? GL_TRUE : GL_FALSE;

	if (textured)
	{
		d_texcache_entry* e = d_TexCacheSlot(bound_tex);
		short bias = d_LodBias(context, 0);

		if (d_TexCacheHit(e, bound_tex, sb->start, fpcr, bias))
		{
			textureShaderStateAddress = e->ts_addr;
			textureSamplerStateAddress = e->ss_addr;
		}
		else
		{
			v3d_texture_emit_state(&context->device, backend, bound_tex,
			                        &textureShaderStateAddress, &textureSamplerStateAddress, bias);
			d_TexCacheFill(e, bound_tex, sb, fpcr, textureShaderStateAddress, textureSamplerStateAddress, bias);
		}
		tex0_entry = e;
	}

	/* Multitexture -- unit 1's own bound texture, same gating shape as unit
	 * 0's `bound_tex`/`textured` above (Texture2D_State[1] + a non-NULL bound
	 * object at VirtualBinding, texture.c's own name for unit 1's binding,
	 * matching GLBindTexture's ActiveTexture==1 branch). `multitextured`
	 * requires BOTH units bound -- one unit alone just uses the plain
	 * single-texture path. */
	bound_tex2 = (context->Texture2D_State[1] == GL_TRUE)
	             ? context->textureObjects[context->VirtualBinding] : NULL;
	/* Incomplete on unit 1 too -- see the bound_tex test above. */
	if (bound_tex2 != NULL && bound_tex2->width == 0)
		bound_tex2 = NULL;
	multitextured = (textured && bound_tex2 != NULL) ? GL_TRUE : GL_FALSE;

	if (multitextured)
	{
		d_texcache_entry* e = d_TexCacheSlot(bound_tex2);
		short bias = d_LodBias(context, 1);

		if (d_TexCacheHit(e, bound_tex2, sb->start, fpcr, bias))
		{
			textureShaderStateAddress2 = e->ts_addr;
			textureSamplerStateAddress2 = e->ss_addr;
		}
		else
		{
			v3d_texture_emit_state(&context->device, backend, bound_tex2,
			                        &textureShaderStateAddress2, &textureSamplerStateAddress2, bias);
			d_TexCacheFill(e, bound_tex2, sb, fpcr, textureShaderStateAddress2, textureSamplerStateAddress2, bias);
		}
	}

	/* Combine-mode dispatch for multitexture. multitex_env reads UNIT 1's
	 * environment -- context->TexEnv[1], which MGLDrawMultitexBuffer sets from
	 * its TexEnv argument and glTexEnvi sets through tex_SetEnv when unit 1 is
	 * the active texture unit (texture.c). Reading the bound texture's own
	 * texenv_mode instead would make the unit's combine change with every
	 * bind, which GL 1.1 3.8.9 forbids.
	 *
	 * A multitextured draw always takes the plain MODULATE/DECAL/REPLACE/ADD
	 * combine shader. There is no software-blend counterpart reading the tile
	 * buffer via `ldtlb` and blending in the shader: the fixed-function
	 * hardware blend (`be`, gl_EmitCullBlendState) is the single source of
	 * truth, and MGLDrawMultitexBuffer already calls GLBlendFunc internally
	 * (texture.c), so blending in the shader as well would blend twice over
	 * the same output. */
	multitex_env = 0;
	if (multitextured)
	{
		/* This draw is the multitextured one MGLDrawMultitexBuffer's state was
		 * meant for, so its pending flag is answered. Inside the existing
		 * multitextured branch, so an ordinary draw adds no term. */
		g_mgl_mtex_flush_pending = 0;

		if (bound_tex2)
		{
			if (context->TexEnv[1] == GL_DECAL)
				multitex_env = 1;
			else if (context->TexEnv[1] == GL_REPLACE)
				multitex_env = 2;
			/* GL_ADD on unit 1: C = C0 + C1. Not under lighting -- the lit
			 * multitexture shaders have no GL_ADD twin, and a lit draw keeps
			 * its lighting (as MODULATE) rather than lose it --
			 * and not for an alpha-only texture, whose white texels would
			 * saturate where GL_MODULATE gives GL's own answer (see
			 * V3DTexture.alpha_only). */
			else if (context->TexEnv[1] == GL_ADD && !context->Lighting_State
			         && !bound_tex2->alpha_only)
				multitex_env = 3;
		}
	}

	/*
	 * GL_SMOOTH (per-vertex colour). `combined` (both textured AND smooth)
	 * has its own shader pair (VERTEX_SMOOTH_TEXTURED/
	 * FRAGMENT_TEXTURED_SMOOTH, GL_MODULATE -- texture sampled, then
	 * multiplied by the per-vertex colour). */
	smooth = (context->ShadeModel == GL_SMOOTH) ? GL_TRUE : GL_FALSE;
	/* `smooth_alphatest` is computed HERE, before `combined` just below,
	 * because `combined` excludes it: a smooth+textured draw with the alpha
	 * test enabled has to reach the alpha-discard fragment shader rather
	 * than the plain smooth-textured one. It mirrors `alphatest`'s own
	 * umbrella/selector relationship exactly: the umbrella predicate says
	 * whether this SHAPE carries an alpha test at all (and so drives every
	 * structural sibling -- varying count, VPM segment size, the second
	 * attribute record, glShaderState's attribute count, `combined`,
	 * real_w_combined, and the fragment uniform stream), while the companion
	 * `smooth_alphatest_code_offset` / `alphatest_code_offset` selects WHICH
	 * compare function's shader to dispatch.
	 *
	 * GL_ALWAYS is excluded here rather than being given its own shader,
	 * because it IS "alpha test disabled" -- and clearing the umbrella
	 * predicate is the only safe way to express that. Every structural
	 * sibling below reads `smooth_alphatest` (the varying count, the VPM
	 * segment size, the second attribute record, glShaderState's attribute
	 * count, `combined`, real_w_combined) and this function's fragment
	 * UNIFORM stream is likewise built from these same predicates, so
	 * clearing it keeps all of them in lockstep automatically. Selecting a
	 * different shader while leaving the predicate set would desynchronise
	 * the uniform stream from frag_code_offset. */
	smooth_alphatest = (textured && smooth && !multitextured &&
	           context->backend.alpha_func != V3D_ALPHAFUNC_ALWAYS &&
	           context->backend.alpha_test_enable == GL_TRUE) ? GL_TRUE : GL_FALSE;
	/* Every compare function has its own textured+smooth shader. GL_ALWAYS
	 * cannot reach here (excluded above); the default arm keeps GEQUAL purely
	 * as a defensive fallback for an out-of-range alpha_func, which
	 * GLAlphaFunc's own GL_INVALID_ENUM check should already have rejected.
	 * Read only when smooth_alphatest, so evaluated only then; likewise the
	 * three switches below under their own predicates. */
	if (smooth_alphatest)
	switch (context->backend.alpha_func)
	{
		case V3D_ALPHAFUNC_NEVER:    smooth_alphatest_code_offset = 25; break;
		case V3D_ALPHAFUNC_LESS:     smooth_alphatest_code_offset = 28; break;
		case V3D_ALPHAFUNC_EQUAL:    smooth_alphatest_code_offset = 31; break;
		case V3D_ALPHAFUNC_LEQUAL:   smooth_alphatest_code_offset = 34; break;
		case V3D_ALPHAFUNC_GREATER:  smooth_alphatest_code_offset = 21; break;
		case V3D_ALPHAFUNC_NOTEQUAL: smooth_alphatest_code_offset = 37; break;
		case V3D_ALPHAFUNC_GEQUAL:   smooth_alphatest_code_offset = 22; break;
		default:                     smooth_alphatest_code_offset = 22; break;
	}
	/* `combined` excludes `multitextured` and `smooth_alphatest` by
	 * construction, the same mutually-exclusive-by-construction pattern
	 * `alphatest` uses. Every ternary below checks `combined` before
	 * `multitextured`, so without the exclusion the single-texture combined
	 * shader would win every time and unit 1's texture would never be sampled
	 * by the GPU, however correctly it is bound in GL state. */
	combined = (smooth && textured && !multitextured && !smooth_alphatest) ? GL_TRUE : GL_FALSE;

	/* Clip-space vertices (dh_DrawPoly/dh_DrawLine, use_clip_space==TRUE)
	 * need a REAL per-vertex w (`.bw`) instead of every other variant's
	 * hardcoded w=1.0 -- see this function's own header comment and
	 * v3d_assembler.c's comments on g_coordinate_shader_clipspace_assembly/
	 * g_vertex_shader_smooth_textured_clipspace_assembly for the design.
	 * Only the combined (smooth+textured) shape takes that path here; the
	 * multitextured one has its own flag just below. Any other
	 * use_clip_space case -- flat, smooth-only, and smooth+textured with the
	 * alpha test on -- falls back to the
	 * w=1.0-hardcoded shaders below, which is correct as long as w really is
	 * 1 -- it is, for a purely affine ModelView with no projective
	 * transform. */
	clipspace_combined = (use_clip_space && combined) ? GL_TRUE : GL_FALSE;

	/* The same real-w path, for multitextured clip-space vertices -- see
	 * g_vertex_shader_multitexture_clipspace_assembly's own comment
	 * (v3d_assembler.c). Mutually exclusive with clipspace_combined by
	 * construction, since `combined` excludes `multitextured` above. */
	clipspace_multitextured = (use_clip_space && multitextured) ? GL_TRUE : GL_FALSE;

	/* Real w for ordinary (non-clip-space) combined draws: an app that calls
	 * glVertex4f with a genuine w != 1.0 (GLVertex2f/GLVertex3fv always route
	 * through GLVertex4f with a hardcoded 1.0f, so this is a
	 * zero-false-positive signal -- see vertexbuffer_min.c) gets the same
	 * real-w coordinate/vertex shader pair the clip-space path above uses,
	 * verbatim; it is correct for any CombinedMatrix, not only an identity or
	 * affine one. Recomputed fresh every draw call, with no cached or sticky
	 * flag -- the same "rebuild from real GL state" convention fog_Set uses.
	 * Only `combined` and its `smooth_alphatest` refinement are covered;
	 * every other shape hardcodes w=1.0.
	 *
	 * Real per-pixel q perspective correction: this also triggers on a real
	 * `.q` (glTexCoord4f; GLTexCoord2f always resets `.q` to 1.0f, the same
	 * zero-false-positive discipline as `.v.w`). An application that carries
	 * its perspective factor in q and then calls glVertex3f leaves `.v.w` at
	 * 1.0, so `.q` is that caller's only carrier for it. Both need the exact
	 * same shader and CL layout, so real_w_combined covers both rather than a
	 * second flag family. */
	/* Hoisted for the scan below and the pack loops: under
	 * -fno-strict-aliasing GCC would reload VertexBuffer per vertex,
	 * although no store here can change it. When indices is s_seq, s_seq[i]
	 * == i for every i below count (d_AllocSeq; callers never pass more than
	 * d_SeqCount), so the loops can walk the vertices directly. */
	vb = context->VertexBuffer;
	seq = (indices == s_seq);

	draw_has_real_w = GL_FALSE;
	if ((combined || smooth_alphatest) && !use_clip_space)
	{
		/* One of three answers, and a scan only where a 4-component position
		 * array leaves no other way -- see g_mglv3d_vb_gather above. */
		if (g_mglv3d_vb_gather == 0)
			draw_has_real_w = context->VBRealW;
		else if (g_mglv3d_vb_gather == 2)
			draw_has_real_w = d_HasRealW(vb, indices, count, seq);
	}
	/* `smooth_alphatest` belongs here alongside `combined` because it is a
	 * REFINEMENT of it -- same vertex-side shader and CL layout, different
	 * fragment shader -- not something orthogonal to it. Without
	 * `|| smooth_alphatest`, any smooth+textured draw with GL_ALPHA_TEST
	 * enabled would lose the real-w/q perspective mechanism entirely
	 * (needs_real_w collapses to false) and fall back to affine mapping. */
	real_w_combined = (!use_clip_space && (combined || smooth_alphatest) && draw_has_real_w) ? GL_TRUE : GL_FALSE;

	needs_real_w = (clipspace_combined || clipspace_multitextured || real_w_combined) ? GL_TRUE : GL_FALSE;

	/* GL_FOG and GL_ALPHA_TEST. fog_Set's sync (fog.c) is done fresh here,
	 * the same "rebuild from real GL state every draw call" pattern already
	 * used for smooth/textured above, so context->backend.fog_enable/
	 * fog_start/fog_end reflect glEnable(GL_FOG)/glFogf(GL_FOG_START/END).
	 * alpha_test_enable/alpha_ref need no such sync step -- MGLSetState and
	 * GLAlphaFunc (context.c/others.c) write directly into context->backend;
	 * no separate "commit" function exists for those the way fog_Set exists
	 * for fog. */
	/* fog_Set's three stores, inline. The two double-to-float conversions
	 * are made only for a fogged draw: fog_start/fog_end are read only
	 * under `fog` below, which is exactly fog_enable != 0. */
	backend->fog_enable = context->Fog_State;
	if (backend->fog_enable)
	{
		backend->fog_start = (float)context->FogStart;
		backend->fog_end = (float)context->FogEnd;
	}


	/* The flat shape's alpha test. `!smooth` is what separates it from
	 * `smooth_alphatest` above, which covers the smooth+textured shape, and
	 * from `smooth_untex_alphatest` below, which covers the smooth untextured
	 * one. All three carry `!multitextured`, so a MULTITEXTURED draw still
	 * gets no alpha-test discard whatever the app's GL_ALPHA_TEST state says:
	 * no variant exists for that shape. A dedicated family is the fix there
	 * too, not relaxing this condition.
	 *
	 * GL_ALWAYS is excluded for the same reason as in the smooth shape above:
	 * it is definitionally "alpha test disabled", and clearing this umbrella
	 * predicate is what keeps the fragment uniform stream in lockstep with
	 * frag_code_offset. */
	alphatest = (!smooth && !multitextured &&
	             context->backend.alpha_func != V3D_ALPHAFUNC_ALWAYS &&
	             context->backend.alpha_test_enable) ? GL_TRUE : GL_FALSE;
	/* Every compare function dispatches to its own shader pair, untextured
	 * and textured. GL_ALWAYS cannot reach here (excluded above); the default
	 * arm is a defensive GEQUAL fallback for an out-of-range alpha_func that
	 * GLAlphaFunc should already have rejected. */
	if (alphatest)
	switch (context->backend.alpha_func)
	{
		case V3D_ALPHAFUNC_NEVER:    alphatest_code_offset = textured ? 24 : 23; break;
		case V3D_ALPHAFUNC_LESS:     alphatest_code_offset = textured ? 27 : 26; break;
		case V3D_ALPHAFUNC_EQUAL:    alphatest_code_offset = textured ? 30 : 29; break;
		case V3D_ALPHAFUNC_LEQUAL:   alphatest_code_offset = textured ? 33 : 32; break;
		case V3D_ALPHAFUNC_GREATER:  alphatest_code_offset = textured ? 19 : 18; break;
		case V3D_ALPHAFUNC_NOTEQUAL: alphatest_code_offset = textured ? 36 : 35; break;
		case V3D_ALPHAFUNC_GEQUAL:   alphatest_code_offset = textured ? 10 : 8;  break;
		default:                     alphatest_code_offset = textured ? 10 : 8;  break;
	}
	/* No shape exclusions: every primitive shape this driver can draw has a
	 * fog shader -- flat and smooth, untextured, textured and multitextured,
	 * with and without alpha test -- so fog depends only on whether the app
	 * asked for it. */
	fog = (context->backend.fog_enable) ? GL_TRUE : GL_FALSE;

	/* The smooth UNTEXTURED shape's alpha test -- the shape neither predicate
	 * above reaches, `alphatest` needing !smooth and `smooth_alphatest`
	 * needing textured. It is mutually exclusive with both by construction,
	 * so neither of them changes. Its family is contiguous and laid out plain
	 * (70..76) then fogged (77..83), so one switch covers fog as well. */
	smooth_untex_alphatest = (!textured && smooth && !multitextured &&
	           context->backend.alpha_func != V3D_ALPHAFUNC_ALWAYS &&
	           context->backend.alpha_test_enable == GL_TRUE) ? GL_TRUE : GL_FALSE;
	if (smooth_untex_alphatest)
	switch (context->backend.alpha_func)
	{
		case V3D_ALPHAFUNC_NEVER:    smooth_untex_alphatest_code_offset = fog ? 83 : 76; break;
		case V3D_ALPHAFUNC_LESS:     smooth_untex_alphatest_code_offset = fog ? 79 : 72; break;
		case V3D_ALPHAFUNC_EQUAL:    smooth_untex_alphatest_code_offset = fog ? 80 : 73; break;
		case V3D_ALPHAFUNC_LEQUAL:   smooth_untex_alphatest_code_offset = fog ? 81 : 74; break;
		case V3D_ALPHAFUNC_GREATER:  smooth_untex_alphatest_code_offset = fog ? 78 : 71; break;
		case V3D_ALPHAFUNC_NOTEQUAL: smooth_untex_alphatest_code_offset = fog ? 82 : 75; break;
		case V3D_ALPHAFUNC_GEQUAL:   smooth_untex_alphatest_code_offset = fog ? 77 : 70; break;
		default:                     smooth_untex_alphatest_code_offset = fog ? 77 : 70; break;
	}

	/* Smooth fog + alpha test slot, same shape as the flat fog_alphatest
	 * switch. Textured only -- smooth_alphatest itself requires textured,
	 * so there is no untextured arm to pick. */
	if (fog && smooth_alphatest)
	switch (context->backend.alpha_func)
	{
		case V3D_ALPHAFUNC_NEVER:    smooth_fog_alphatest_code_offset = 60; break;
		case V3D_ALPHAFUNC_LESS:     smooth_fog_alphatest_code_offset = 56; break;
		case V3D_ALPHAFUNC_EQUAL:    smooth_fog_alphatest_code_offset = 57; break;
		case V3D_ALPHAFUNC_LEQUAL:   smooth_fog_alphatest_code_offset = 58; break;
		case V3D_ALPHAFUNC_GREATER:  smooth_fog_alphatest_code_offset = 55; break;
		case V3D_ALPHAFUNC_NOTEQUAL: smooth_fog_alphatest_code_offset = 59; break;
		case V3D_ALPHAFUNC_GEQUAL:   smooth_fog_alphatest_code_offset = 54; break;
		default:                     smooth_fog_alphatest_code_offset = 54; break;
	}

	/* Combined fog + alpha test slot, same shape as the alphatest switch
	 * above. Only consulted when (fog && alphatest); there is no smooth arm
	 * because `alphatest` requires !smooth -- the smooth shape's own slot is
	 * smooth_fog_alphatest_code_offset just above. */
	if (fog && alphatest)
	switch (context->backend.alpha_func)
	{
		case V3D_ALPHAFUNC_NEVER:    fog_alphatest_code_offset = textured ? 51 : 50; break;
		case V3D_ALPHAFUNC_LESS:     fog_alphatest_code_offset = textured ? 43 : 42; break;
		case V3D_ALPHAFUNC_EQUAL:    fog_alphatest_code_offset = textured ? 45 : 44; break;
		case V3D_ALPHAFUNC_LEQUAL:   fog_alphatest_code_offset = textured ? 47 : 46; break;
		case V3D_ALPHAFUNC_GREATER:  fog_alphatest_code_offset = textured ? 41 : 40; break;
		case V3D_ALPHAFUNC_NOTEQUAL: fog_alphatest_code_offset = textured ? 49 : 48; break;
		case V3D_ALPHAFUNC_GEQUAL:   fog_alphatest_code_offset = textured ? 39 : 38; break;
		default:                     fog_alphatest_code_offset = textured ? 39 : 38; break;
	}

	/* GL_POINT_SMOOTH: a points draw in one of the four base shapes takes a
	 * disc shader (slots 110..113, v3d_assembler.c). With fog, an active
	 * alpha test or multitexture it keeps the square shader -- the
	 * alpha test is read from the GL enable itself, so an untextured smooth
	 * point (which has no alpha-test shader) is left square too. Evaluated
	 * left to right: any other primitive stops at the first compare.
	 * Wherever it is TRUE, four things must follow together: the fragment
	 * offset below, the two uniform words after the alphatest block, the
	 * record's implicit point varyings and its Z-write pair. */
	smooth_point = (primType == V3D_PRIM_POINTS && context->PointSmooth_State == GL_TRUE &&
	                !fog && !multitextured &&
	                !(context->backend.alpha_test_enable && context->backend.alpha_func != V3D_ALPHAFUNC_ALWAYS))
	               ? GL_TRUE : GL_FALSE;

	/*
	 * LIT. Two GL conditions and a list of exclusions.
	 *
	 * It has to sit HERE, after fog, alphatest and smooth_point are all settled,
	 * and not up beside needs_real_w where the rest of the shape predicates are
	 * -- those three are assigned further down than they look.
	 *
	 * ONE GL CONDITION, NOT TWO. GL lights nothing with GL_LIGHTING off however
	 * many lights are on, so Lighting_State is the test. A NON-ZERO LightMask is
	 * NOT also required: with GL_LIGHTING on and every light off GL still
	 * applies the material emission and the light-model ambient, so such a draw
	 * is lit and must not be sent down the unlit path.
	 *
	 * An empty uniform tail is no reason to exclude it.
	 * light_Fold ZEROES a disabled light's folded diffuse and specular, and folds
	 * emission plus LightModelAmbient * Material.Ambient into LitBase whatever
	 * the mask. With no light enabled the first-enabled-light scan below leaves
	 * li = 0, so the tail carries LitDiffuse[0] and LitSpecular[0] as zeros and
	 * the shader computes LitBase + N.L*0 + spec*0 == LitBase -- exactly GL's
	 * answer here. The empty tail is the right tail.
	 *
	 * It costs those draws the lit shader where the unlit one would do. That is
	 * the correct trade and it is narrow: no game here enables GL_LIGHTING.
	 *
	 * The remaining exclusions still apply, so a lighting-on-no-lights draw that
	 * also needs multitexture is still drawn unlit and still loses its emission.
	 *
	 * THE EXCLUSIONS EXIST BECAUSE THERE IS ONE LIT VARIANT PAIR, NOT A MATRIX --
	 * for the VERTEX-STAGE ones. A feature that lives in the vertex shader needs
	 * a lit twin of it, and none exists. FOG IS NOT ONE OF THOSE: it is wholly
	 * fragment-side, so the lit vertex shader pairs with the existing smooth-fog
	 * fragment shader and needs no twin. ALPHA TEST IS THE SAME: it is a fragment
	 * discard, so what it needs is the smooth-shape shader family, not a lit
	 * twin -- see lit_alphatest below.
	 */
	/* TWO EXCLUSIONS, both VERTEX-stage. Multitexture has its own vertex
	 * shader AND its fragment shaders take a flat colour from uniforms with no
	 * varying to put a lit one in, so that shape needs work on both stages.
	 * Clip-space positions route to their own vertex shaders too.
	 *
	 * A REAL W IS NOT ONE: real_w_combined requires `combined` or
	 * `smooth_alphatest`, both textured, and this predicate still excludes
	 * multitextured and clip space -- so for a lit draw needs_real_w can only
	 * mean that one shape, and VERTEX_LIT_REALW covers it. Its fragment side
	 * needs nothing, a fragment shader seeing only interpolated varyings.
	 *
	 * FOG, ALPHA TEST and SMOOTH POINTS are not exclusions either, for the
	 * same reason each time: a FRAGMENT-stage feature needs no lit vertex
	 * shader, only the right fragment partner, because the lit tail extends
	 * the VERTEX block alone. Fog's factor is the fragment's own interpolated
	 * w; alpha test is a fragment discard; a smooth point's coordinate is an
	 * IMPLICIT varying the hardware supplies and its size rides the fragment
	 * stream. Each pairs with an existing shader and costs arms in
	 * frag_code_offset, not a new shader. TEXTURED fog is included with the
	 * rest: FRAGMENT_TEXTURED_SMOOTH_FOG reads the two TMU configs then eight
	 * fog words and no colour, which is exactly what a lit textured fogged
	 * draw writes. */
	/* MULTITEXTURE IS ALLOWED FOR GL_MODULATE, UNFOGGED. That shape needs work
	 * on both stages, the multitexture fragment shaders having no colour input
	 * at all -- they compute texel0 x texel1 and read no uniform. GL_DECAL and
	 * the fogged combines would each need their own lit fragment shader and
	 * have none, so those still render unlit and still say so once per run.
	 * GL_REPLACE would need no new shader, texel1 correctly replacing the
	 * primary colour, but it is left out of the gate until decal exists rather
	 * than special-cased. */
	lit = (context->Lighting_State
	       && (!multitextured || (!fog && multitex_env == 0))
	       && !use_clip_space) ? GL_TRUE : GL_FALSE;

	/* GL_COLOR_MATERIAL only means anything on a draw that is actually lit, and
	 * every lit shape has a colour-material twin, so there is no exclusion here
	 * beyond `lit` itself. It costs the colour attribute record and ten more
	 * uniform words, which is why it is a separate shape rather than folded
	 * into the plain lit shaders. */
	colormaterial = (lit && context->ColorMaterial_State) ? GL_TRUE : GL_FALSE;

	/* More than one light, one with distance attenuation, a spot light or a
	 * local viewer takes the multi-light shaders (d_LitTier; with a spot light
	 * among them their spot twins, lit_spot; under a local viewer their
	 * local-viewer twins, lit_local). They exist for the plain untextured and
	 * textured shapes, two-unit multitexture and a real w (the real-w ones
	 * light from the position divided by w). The last two have only spot and
	 * local-viewer twins, so they take the spot twins' words. Colour material
	 * keeps the one-light shaders, which light the first enabled light.
	 * Everything past the three stores is inside the lit test: an unlit draw
	 * pays those and that test, nothing more. lit_key is the uniform cache's
	 * key for all three (s_vum): lit alone for a draw outside the block. */
	lit_spot = 0;
	lit_n = 0;
	lit_key = (int)lit;
	if (lit && !colormaterial)
	{
		lit_n = d_LitTier(context, &lit_spot, &lit_local, needs_real_w && !multitextured);
		if (lit_n && (multitextured || needs_real_w))
			lit_spot = 1;
		lit_ofs = (lit_n == 4) ? 1 : ((lit_n == 8) ? 2 : 0);   /* N2, N4, N8 are consecutive */
		lit_key = 1 | (lit_n << 1) | (lit_spot << 5);
	}

	/* The shapes a direct draw covers: every attribute the shader reads must
	 * come straight from a buffer as the program laid it out -- positions
	 * (3 floats), the normal of a lit draw, the s,t of a textured one. Unit 1's
	 * texcoords, a real w, a texture matrix or a smooth point need the CPU per
	 * vertex. So does a lit GL_FLAT draw: each primitive takes its provoking
	 * vertex's lit colour (d_FlatLit), which the shader's per-vertex lighting
	 * does not give. A colour is covered when d_DirectArrays took it from a
	 * buffer: an unlit smooth draw's in colour mode (the direct path's
	 * records), a colour-material one's as cm (D_SR_VBOCOL). */
	if (s_vbo)
	{
		if (use_clip_space || needs_real_w || ix != NULL || smooth_point || multitextured ||
		    (colormaterial && !s_vbo->cm) || (s_vbo->skin && lit) ||
		    (!lit && smooth && !s_vbo->colour) || (lit && !smooth) ||
		    (textured && !s_vbo->tex) ||
		    (lit && !s_vbo->norm) || v_TexMatrixActive(context, &texmat))
		{
			s_vbo->rejected = 1;
			return;
		}
	}

	/* THE VERTEX COLOUR OF AN UNLIT MULTITEXTURED DRAW. GL 1.1 3.8.9: unit 0
	 * modulates the primary colour and unit 1 the result, so the fragment is
	 * colour x texel0 x texel1. FRAGMENT_MULTITEXTURE computes texel0 x texel1
	 * and its vertex shader passes no colour, so a draw that has one takes
	 * VERTEX_MULTITEXTURE_COLOUR and FRAGMENT_LIT_MULTITEXTURE, which reads it
	 * as four varyings. A draw in white keeps the colourless pair -- white x
	 * t0 x t1 is t0 x t1 -- and whether a colour is there comes from where the
	 * vertices came from, as for d_FlatWanted, never from scanning them.
	 *
	 * AND ITS ALPHA TEST: GL_GREATER, the compare function games use for
	 * cut-outs, has a shader with the colour and one without; the other
	 * compare functions draw untested.
	 *
	 * GL_MODULATE on both units only, no fog, no clip space or real w: the
	 * colour shaders are the modulate combine, and the other shapes have
	 * their own shaders without a colour input. A draw that is not
	 * multitextured stops at the first test, one in another environment at
	 * the second or third. mt_bits carries both as shape bits, which the
	 * shape and the fragment selector read without a test of their own. */
	mt_colour = GL_FALSE;
	mt_alphatest = GL_FALSE;
	mt_bits = 0;
	if (multitextured && context->TexEnv[0] == GL_MODULATE && context->TexEnv[1] == GL_MODULATE
	    && !lit && !fog && !use_clip_space && !needs_real_w)
	{
		mt_alphatest = (context->backend.alpha_test_enable == GL_TRUE &&
		                context->backend.alpha_func == V3D_ALPHAFUNC_GREATER) ? GL_TRUE : GL_FALSE;
		/* An array draw: its colour array. A glBegin or list block: a glColor
		 * inside it (UpdateCurrentColor). Either: the current colour. A
		 * glArrayElement block is drawn through GLDrawElements, an array draw. */
		mt_colour = ((g_mglv3d_vb_gather ? (context->ClientState & GLCS_COLOR) != 0
		                                 : context->UpdateCurrentColor != GL_FALSE) ||
		             context->CurrentColor.r != 1.0f || context->CurrentColor.g != 1.0f ||
		             context->CurrentColor.b != 1.0f || context->CurrentColor.a != 1.0f) ? GL_TRUE : GL_FALSE;
		mt_bits = (mt_colour ? D_SR_MTCOLOUR : 0) | (mt_alphatest ? D_SR_MTALPHATEST : 0);
	}

	if (!s_lit_excl_said && context->Lighting_State && !lit)
	{
		s_lit_excl_said = 1;
		D(("gl_EmitPrimitiveV3DEx: lighting is on but this draw renders UNLIT -- no "
		   "lit variant exists for its shape. multitextured=%ld env=%ld fog=%ld "
		   "clip_space=%ld. Said once per run.\n",
		   (LONG)multitextured, (LONG)multitex_env, (LONG)fog,
		   (LONG)use_clip_space));
	}

	/* THE LIT SHAPE'S ALPHA TEST. A lit draw's fragment stage is smooth
	 * whatever the shade model -- frag_code_offset's lit arm is deliberately
	 * not keyed on `smooth` -- so its alpha test must take a SMOOTH-shape
	 * family, never the flat one `alphatest` selects. Textured takes the
	 * existing textured smooth family; untextured takes the untextured family,
	 * whose plain and fogged halves are contiguous. Decided here because `lit`
	 * is only settled now, and read only by that arm.
	 *
	 * ALL FOUR COMBINATIONS ARE REACHABLE, textured or not and fogged or not,
	 * because lit allows textured fog -- so every arm is a 4-way. The textured
	 * fogged slots are the FRAGMENT_TEXTURED_SMOOTH_FOG_ALPHATEST family, which
	 * reads eight fog words then the threshold and consumes the TLB config with
	 * its tlbu write: the stream a lit textured fogged alpha-test draw writes,
	 * word for word. */
	lit_alphatest = (lit && context->backend.alpha_test_enable == GL_TRUE &&
	                 context->backend.alpha_func != V3D_ALPHAFUNC_ALWAYS) ? GL_TRUE : GL_FALSE;
	/* A lit multitextured draw under the alpha test: its varyings (four
	 * texcoords, the lit colour) and its uniforms (the TMU pairs, alpha_ref,
	 * the TLB word) are what FRAGMENT_MULTITEXTURE_COLOUR_ALPHATEST_GREATER
	 * reads, so GL_GREATER takes that shader. The other compare functions keep
	 * FRAGMENT_LIT_MULTITEXTURE, untested -- and without the depth-write flag:
	 * that shader has no tlbu, and with the flag set it writes no depth. The
	 * GL_GREATER test sits behind lit_alphatest in the shape and inside the
	 * lit multitextured arm of the selector, so other draws pay nothing. */

	/* Unit 0's environment, read from the UNIT and not from the bound texture:
	 * GL 1.1 3.8.9 makes it unit state, so binding a different texture must not
	 * change it. bound_tex is still tested because the environment only applies
	 * when there is a texture to apply it to.
	 *
	 * ONE SWITCH, ONE READ, AND NOTHING ON THE COMMON PATH. GL_MODULATE lands in
	 * `default` and costs a single jump; the shape test that GL_ADD and GL_BLEND
	 * need is computed inside their own arm, where it is the only place it is
	 * read. Per-draw dispatch terms are measurable fps on this renderer, and
	 * every draw in every game arrives here with GL_MODULATE.
	 *
	 * GL_REPLACE needs no shader, nor GL_DECAL with a texture without alpha:
	 * white as the primary colour makes the modulate the textured shaders
	 * already compute into the identity. GL_ADD, GL_BLEND and GL_DECAL with
	 * alpha are different arithmetic and have their own, for the two base
	 * shapes only -- `combined` and the terminal flat-textured case -- and so
	 * has GL_ADD for those two under the alpha test (ENVADD_ALPHATEST). Fog,
	 * any other alpha test, lighting, smooth points and multitexture each
	 * dispatch into a family with none of those, so such a draw renders GL_ADD
	 * and GL_BLEND as GL_MODULATE, saying so once per run, and GL_DECAL as
	 * GL_REPLACE. */
	replace_white = GL_FALSE;
	replace_kind  = D_RK_WHITE;
	env_add       = GL_FALSE;
	env_blend     = GL_FALSE;
	env_decal     = GL_FALSE;
	if (bound_tex)
	{
		GLenum e0 = context->TexEnv[0];

		switch (e0)
		{
			case GL_DECAL:
				/* DECAL is REPLACE only for a texture without alpha. For an
				 * RGBA one it blends the texel over the fragment colour by the
				 * texel's alpha (GL 1.1 table 3.11); REPLACE would put the
				 * texel's colour everywhere, a clear texel included. Its own
				 * shaders (the ENVDECAL pair) for the two base shapes, as
				 * GL_ADD; anything else is drawn as REPLACE. The other bases
				 * (no_alpha non-zero) take the REPLACE path below; GL leaves
				 * DECAL undefined for all but RGB. */
				if (!bound_tex->no_alpha && !fog && !alphatest && !smooth_alphatest
				    && !lit && !smooth_point && !multitextured)
				{
					env_decal = GL_TRUE;
					break;
				}
				replace_white = GL_TRUE;
				break;

			case GL_REPLACE:
				replace_white = GL_TRUE;
				break;

			case GL_ADD:
			case GL_BLEND:
				/* GL_ADD under the alpha test, textured (Zod's hit flash:
				 * GL_FLAT, glColor4ub, GL_ALPHA_TEST GL_GREATER 0): the alpha-
				 * test shader of the same compare function with the GL_ADD
				 * combine (the ENVADD_ALPHATEST variants, flat and smooth).
				 * Same uniform stream as the alpha-test family of the shape
				 * (flat: the four colour words, the threshold, the TLB word;
				 * smooth: the threshold and the TLB word), so only the shader
				 * changes. Not for an alpha-only texture, which stays
				 * GL_MODULATE under GL_ADD (V3DTexture.alpha_only). */
				if (e0 == GL_ADD && !bound_tex->alpha_only && smooth_alphatest && !fog && !lit
				    && !smooth_point && !multitextured)
				{
					switch (smooth_alphatest_code_offset)
					{
						case 21: smooth_alphatest_code_offset = V3D_SLOT(V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_ENVADD_ALPHATEST_GREATER); break;   /* GREATER */
						case 28: smooth_alphatest_code_offset = V3D_SLOT(V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_ENVADD_ALPHATEST_LESS); break;   /* LESS */
						case 31: smooth_alphatest_code_offset = V3D_SLOT(V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_ENVADD_ALPHATEST_EQUAL); break;   /* EQUAL */
						case 34: smooth_alphatest_code_offset = V3D_SLOT(V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_ENVADD_ALPHATEST_LEQUAL); break;   /* LEQUAL */
						case 37: smooth_alphatest_code_offset = V3D_SLOT(V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_ENVADD_ALPHATEST_NOTEQUAL); break;   /* NOTEQUAL */
						case 25: smooth_alphatest_code_offset = V3D_SLOT(V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_ENVADD_ALPHATEST_NEVER); break;   /* NEVER */
						default: smooth_alphatest_code_offset = V3D_SLOT(V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_ENVADD_ALPHATEST); break;   /* GEQUAL */
					}
					break;
				}
				if (e0 == GL_ADD && !bound_tex->alpha_only && alphatest && textured && !fog && !lit
				    && !smooth_point && !multitextured)
				{
					switch (alphatest_code_offset)
					{
						case 19: alphatest_code_offset = V3D_SLOT(V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_ENVADD_ALPHATEST_GREATER); break;   /* GREATER */
						case 27: alphatest_code_offset = V3D_SLOT(V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_ENVADD_ALPHATEST_LESS); break;   /* LESS */
						case 30: alphatest_code_offset = V3D_SLOT(V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_ENVADD_ALPHATEST_EQUAL); break;   /* EQUAL */
						case 33: alphatest_code_offset = V3D_SLOT(V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_ENVADD_ALPHATEST_LEQUAL); break;   /* LEQUAL */
						case 36: alphatest_code_offset = V3D_SLOT(V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_ENVADD_ALPHATEST_NOTEQUAL); break;   /* NOTEQUAL */
						case 24: alphatest_code_offset = V3D_SLOT(V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_ENVADD_ALPHATEST_NEVER); break;   /* NEVER */
						default: alphatest_code_offset = V3D_SLOT(V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_ENVADD_ALPHATEST); break;   /* GEQUAL */
					}
					break;
				}
				if (!fog && !alphatest && !smooth_alphatest && !lit
				    && !smooth_point && !multitextured)
				{
					/* An alpha-only texture stays GL_MODULATE under GL_ADD:
					 * its white texels would saturate, MODULATE gives GL's
					 * C = Cf (V3DTexture.alpha_only). */
					if (e0 == GL_ADD) env_add   = bound_tex->alpha_only ? GL_FALSE : GL_TRUE;
					else              env_blend = GL_TRUE;
				}
				else if (!s_texenv_excl_said)
				{
					s_texenv_excl_said = 1;
					D(("gl_EmitPrimitiveV3DEx: texture environment %s renders as GL_MODULATE -- "
					   "no variant exists for this shape. fog=%ld alphatest=%ld lit=%ld "
					   "point=%ld multitextured=%ld. Said once per run.\n",
					   (e0 == GL_ADD) ? "GL_ADD" : "GL_BLEND",
					   (LONG)fog, (LONG)(alphatest || smooth_alphatest), (LONG)lit,
					   (LONG)smooth_point, (LONG)multitextured));
				}
				break;

			default:
				break;
		}

		/* GL 1.1 table 3.18 by base format (V3DTexture.no_alpha), for the
		 * draws that took the white primary colour above: a texture without
		 * alpha keeps the fragment's alpha (GL_REPLACE and GL_DECAL), an ALPHA
		 * texture under GL_REPLACE keeps the fragment's colour. DECAL of an
		 * ALPHA texture is undefined. Decided from the outcome, after the
		 * switch, so a case of its own for GL_DECAL (the RGBA decal blend)
		 * leaves it right. */
		if (replace_white)
		{
			if (bound_tex->no_alpha == V3D_TEXBASE_NOALPHA ||
			    bound_tex->no_alpha == V3D_TEXBASE_LUMINANCE)
				replace_kind = D_RK_A;
			else if (bound_tex->no_alpha == V3D_TEXBASE_ALPHA && e0 == GL_REPLACE)
				replace_kind = D_RK_RGB;
		}
	}

	/* One test for the whole draw. Nothing below reads texmat unless this is
	 * non-zero, so the coefficients it leaves behind for an identity matrix are
	 * never used. */
	texmat_on = v_TexMatrixActive(context, &texmat);

	/* MUST be settled here, ahead of the claim chain and the pack chain --
	 * both branch on it. Computed after them, the buffers come out FUSED while
	 * the records describe the SPLIT, and the colour record reads past the
	 * colour. */
	/* THE SHAPE WAS DECIDED IN vertexelements.c, by mglv3d_direct_shape, before
	 * the gather it skipped -- so NOTHING MAY BE ADDED HERE. A condition this
	 * side knows and that side does not would decline a draw whose vertices
	 * were never gathered, and the pack would run on whatever the previous draw
	 * left behind. The two terms kept are the ones that side cannot see, and
	 * both are structurally GL_FALSE on this path (see mglv3d_direct_shape). */
	direct = (g_mglv3d_direct != 0) && !needs_real_w && !use_clip_space;
	direct_rec = direct;
	/* A buffer-object draw (s_vbo), behind this one test so a draw without
	 * buffers pays nothing more: in colour mode the direct path's records,
	 * addresses from the buffers' copies (vbo_rec); a lit colour-material
	 * draw's colour record of bytes (vbo_cm); a skinned draw (vbo_skin), its
	 * shape bits and two more records here, its uniforms never memoised. */
	if (s_vbo)
	{
		vbo_rec = (s_vbo->colour != 0) ? GL_TRUE : GL_FALSE;
		direct_rec = direct || vbo_rec;
		vbo_cm = (s_vbo->cm && colormaterial) ? GL_TRUE : GL_FALSE;
		vbo_skin = (s_vbo->skin != 0) ? GL_TRUE : GL_FALSE;
		rare_bits = (vbo_cm ? D_SR_VBOCOL : 0) |
		           (vbo_skin ? (D_SR_SKIN | ((ULONG)(s_vbo->wsize - 1) << D_SR_WSIZE_SHIFT)) : 0);
		if (vbo_skin)
		{
			skin_recs = 2;
			s_vum.valid = 0;
		}
	}
	/* No colour array on a smooth draw: every vertex takes the CURRENT colour
	 * (GL 1.1 2.7), which the colour record delivers from one constant read at
	 * stride 0 rather than from an array that does not exist. A d_vbo_draw
	 * says so itself, by a NULL colour: d_SkinDraw packs each vertex's. */
	const_color = direct_rec && smooth &&
	              (s_vbo ? s_vbo->col == NULL : !(context->ClientState & GLCS_COLOR));

	if (lit_alphatest)
	switch (context->backend.alpha_func)
	{
		case V3D_ALPHAFUNC_NEVER:    lit_alphatest_code_offset = textured ? (fog ? 60 : 25) : (fog ? 83 : 76); break;
		case V3D_ALPHAFUNC_LESS:     lit_alphatest_code_offset = textured ? (fog ? 56 : 28) : (fog ? 79 : 72); break;
		case V3D_ALPHAFUNC_EQUAL:    lit_alphatest_code_offset = textured ? (fog ? 57 : 31) : (fog ? 80 : 73); break;
		case V3D_ALPHAFUNC_LEQUAL:   lit_alphatest_code_offset = textured ? (fog ? 58 : 34) : (fog ? 81 : 74); break;
		case V3D_ALPHAFUNC_GREATER:  lit_alphatest_code_offset = textured ? (fog ? 55 : 21) : (fog ? 78 : 71); break;
		case V3D_ALPHAFUNC_NOTEQUAL: lit_alphatest_code_offset = textured ? (fog ? 59 : 37) : (fog ? 82 : 75); break;
		case V3D_ALPHAFUNC_GEQUAL:   lit_alphatest_code_offset = textured ? (fog ? 54 : 22) : (fog ? 77 : 70); break;
		default:                     lit_alphatest_code_offset = textured ? (fog ? 54 : 22) : (fog ? 77 : 70); break;
	}

	/* Default attribute values, from g_default_values_buff -- unused attribute
	 * slots fall back to these. The block never changes, so one serves the
	 * whole control-list generation and state_buf block (s_defattr). */
	if (s_defattr.valid && s_defattr.gen == g_v3d_cl_generation && s_defattr.sb_start == sb->start)
	{
		default_attr_values_address = s_defattr.addr;
	}
	else
	{
		FLOAT* uscl = (FLOAT*)v3d_cl_claim_fast(&context->device, sm, sb,
		                                         (64 / 4) * V3D_ARRAY_SIZE(g_default_values_buff) * sizeof(float), &backend->frame);
		size_t ii, jj;
		FLOAT* p = uscl;
		/* Address from the CLAIMED pointer, not
		 * CurrentBufferAddress() taken before the claim: if this claim grows
		 * state_buf, the data lands at the start of the NEW block while the
		 * pre-claim address still pointed at the end of the old one, and the
		 * frame is not dropped here. Same value when nothing grows. */
		default_attr_values_address = (ULONG)uscl;
		/* The block never changes (g_default_values_buff is only read), so
		 * it is byte-swapped once into a template and copied from then on:
		 * the same 256 bytes the per-float loop below produces. */
		{
			static ULONG s_default_values_swapped[(64 / 4) * V3D_ARRAY_SIZE(g_default_values_buff)];
			static int s_default_values_ready = 0;

			if (!s_default_values_ready)
			{
				p = (FLOAT*)s_default_values_swapped;
				for (ii = 0; ii < 64 / 4; ii++)
				{
					for (jj = 0; jj < V3D_ARRAY_SIZE(g_default_values_buff); jj++)
						swap_float32_into(&p[jj], g_default_values_buff[jj]);
					p += 4;
				}
				s_default_values_ready = 1;
			}
			memcpy(uscl, s_default_values_swapped, sizeof(s_default_values_swapped));
		}
		/* Keyed on the block the claim returned into. */
		s_defattr.addr     = default_attr_values_address;
		s_defattr.gen      = g_v3d_cl_generation;
		s_defattr.sb_start = sb->start;
		s_defattr.valid    = 1;
	}

	/* Position attribute (attr0) -- raw object-space, from `.v.x/y/z`
	 * (vertexbuffer_min.c's GLVertex4f), NOT `.bx/.by/.bz`, which is
	 * clip-space. use_clip_space flips this to `.bx/.by/.bz` for
	 * dh_DrawPoly/dh_DrawLine's clip-interpolated vertices -- see this
	 * function's own header comment.
	 *
	 * needs_real_w widens posbuf to 4 real components (x,y,z,w) so the
	 * real-w coordinate/vertex shaders can read a genuine w instead of the
	 * hardcoded 1.0 every other variant's path relies on. Its three inputs
	 * are mutually exclusive by construction, so this one check covers all
	 * of them. */
	/* Lock-aware draw: a later draw of the same lock reuses the positions the
	 * first one packed (s_lockpos).
	 *
	 * A LIT DRAW IS EXCLUDED, and not for tidiness. normbuf is fused into the
	 * posbuf claim below, so reusing a cached posbuf would also reuse whatever
	 * normals sat behind it -- and this cache's key has no normal term at all,
	 * while g_mglv3d_lock_epoch is bumped only by lock/unlock, position-array
	 * changes and each gather of a chunked locked draw (vertexelements.c),
	 * never by glNormal3f. A lit object would then be shaded by the
	 * previous draw's normals, which reads as lighting that does not follow the
	 * geometry. */
	if (s_vbo)
	{
		/* Buffer objects: nothing to claim or pack (pos_cached skips both). */
		posbuf = s_vbo->pos;
		normbuf = s_vbo->norm;
		pos_cached = GL_TRUE;
	}
	else if (direct)
	{
		/* The position record reads the app's array, offset so its element 0 is
		 * the packed buffers' element 0. pos_cached suppresses BOTH the pack
		 * below and the s_lockpos write: caching a CLIENT pointer there would
		 * let a later fused draw of the same lock pack the driver's floats over
		 * the application's own vertex data. */
		posbuf = (FLOAT*)(context->ArrayPointer.verts +
		                  (g_mglv3d_direct_base * context->ArrayPointer.vertexstride));
		pos_cached = GL_TRUE;
	}
	else if (ix != NULL && !needs_real_w && !use_clip_space && !lit &&
	    s_lockpos.buf != NULL &&
	    s_lockpos.epoch == g_mglv3d_lock_epoch &&
	    s_lockpos.gen == g_v3d_cl_generation &&
	    s_lockpos.slot == backend->build_slot &&
	    s_lockpos.start == sb->start &&
	    s_lockpos.capacity == sb->capacity &&
	    s_lockpos.nverts == count)
	{
		posbuf = s_lockpos.buf;
		pos_cached = GL_TRUE;
	}
	else
	{
		/*
		 * ONE claim, with normbuf FUSED onto the end of posbuf for a lit draw --
		 * never a second claim.
		 *
		 * A second claim would add another v3d_cl_claim_fast point, and the grow
		 * path "allocates a bigger block and claims from the start of it. Nothing
		 * already claimed is copied" (v3d_clbuf.h). So if the normal's claim were
		 * the one that grew the buffer, posbuf would still point into the
		 * abandoned block while normbuf pointed into the new one, and the draw
		 * would read positions from freed memory. Fusing makes that impossible by
		 * construction rather than by ordering luck. It is the same hazard the
		 * texbuf/texbuf2 pair already documents further down.
		 *
		 * THE NORMAL'S OFFSET FOLLOWS THE POSITION STRIDE, which is 4 components
		 * for a real w and 3 otherwise -- the same expression the claim above
		 * uses. A fixed `count * 3` would land the normals on the last quarter
		 * of the positions for a real-w draw, and nothing would rasterise.
		 */
		posbuf = (FLOAT*)v3d_cl_claim_fast(&context->device, sm, sb,
		                                    count * ((needs_real_w ? 4 : 3) + (lit ? 3 : 0)
		                                             + (colormaterial ? 4 : 0)) * sizeof(float),
		                                    &backend->frame);
		/* The NULL test is not a claim-failure guard -- nothing in this function
		 * guards posbuf or texbuf, because the claim grows rather than fails, and
		 * adding one here alone would be inconsistent. It is there because
		 * NULL + count * 3 is a small NON-null wild pointer, which would write
		 * over low memory instead of trapping. This keeps a failed claim behaving
		 * exactly the way it already does for posbuf. */
		if (lit && posbuf != NULL)
			normbuf = posbuf + (count * (needs_real_w ? 4 : 3));
		/* FUSED behind the normal, for the same reason the normal is fused
		 * behind the position: a separate claim that grew state_buf would leave
		 * both earlier pointers in the abandoned block. A lit draw is already
		 * excluded from the position cache, so no cached block is ever read
		 * with this layout assumed of it. */
		if (colormaterial && posbuf != NULL)
			colbuf = normbuf + (count * 3);
	}

	if (!pos_cached)
	{
	/* Homogeneous scale for the real-w path. At 1.0 the clip-space
	 * coordinates handed to the binner have exactly the magnitude an
	 * ordinary glFrustum application produces. A uniform factor k is free to
	 * choose in exact arithmetic -- the perspective divide and the hardware's
	 * perspective-correct varying interpolation both cancel it -- so this is
	 * kept as a named factor, computed once per draw, and can be re-tuned in
	 * one place. */
	float real_w_scale = 1.0f;

	if (!use_clip_space && !needs_real_w)
	{
		/* The common case in its own loop: object-space x,y,z, exactly what
		 * the loop below writes for it, without its per-vertex clip-space and
		 * real-w tests or the q compare only the real-w path uses. */
		FLOAT* p = posbuf;

		if (seq)
		{
			const MGLVertex* v = vb;

			for (i = 0; i < count; i++, v++, p += 3)
				d_PackPos3(p, v);
		}
		else
		{
			for (i = 0; i < count; i++, p += 3)
				d_PackPos3(p, &vb[indices[i]]);
		}
	}
	else
	{
	for (i = 0; i < count; i++)
	{
		MGLVertex* v = &vb[indices[i]];
		float px, py, pz, pw;
		if (use_clip_space)
		{
			px = v->bx; py = v->by; pz = v->bz; pw = v->bw;
			if (needs_real_w)
			{
				swap_float32_into(&posbuf[i*4+0], v->bx);
				swap_float32_into(&posbuf[i*4+1], v->by);
				swap_float32_into(&posbuf[i*4+2], v->bz);
				swap_float32_into(&posbuf[i*4+3], v->bw);
			}
			else
			{
				swap_float32_into(&posbuf[i*3+0], v->bx);
				swap_float32_into(&posbuf[i*3+1], v->by);
				swap_float32_into(&posbuf[i*3+2], v->bz);
			}
		}
		else
		{
			/* Prefer `.q` (glTexCoord4f) over `.v.w` (glVertex4f) when
			 * `.q` is real -- a caller that sets its perspective factor
			 * with glTexCoord4f and then calls glVertex3f leaves `.v.w`
			 * at 1.0, so `.q` is its only carrier. This is a per-VERTEX
			 * choice, not a per-draw one, so a batch mixing
			 * glVertex4f-real-w vertices with glTexCoord4f-real-q
			 * vertices is handled correctly without a second flag family.
			 *
			 * `.q` is a RECIPROCAL depth (1/w), not w itself, unlike
			 * glVertex4f's w, which IS true w and feeds this mechanism
			 * as-is. Feeding q straight through would make w_s (the
			 * shader's output w) equal q = 1/w, so `recip` = 1/w_s would
			 * come out as w instead of 1/w -- perspective correction with
			 * an inverted depth factor, which overshoots worse than no
			 * correction at all. True w = 1/q is recovered here first. */
			GLboolean w_from_q = (v->q != 1.0f) ? GL_TRUE : GL_FALSE;
			float real_w = w_from_q ? (1.0f / v->q) : v->v.w;
			px = v->v.x; py = v->v.y; pz = v->v.z; pw = real_w;
			if (needs_real_w)
			{
				/* real_w_combined: the app supplied a genuine w via
				 * glVertex4f or a genuine q via glTexCoord4f -- feed it
				 * through, same as the clip-space branch above. See this
				 * function's own comment on draw_has_real_w/
				 * real_w_combined for why this is correct for any
				 * CombinedMatrix.
				 *
				 * A glVertex4f caller has already pre-multiplied x,y,z by
				 * its own real w (that is what a homogeneous coordinate
				 * is), so the `else` arm applies only real_w_scale to
				 * them. A glTexCoord4f caller has NOT: it submits plain
				 * x,y,z via glVertex3f, unrelated to q. Feeding the
				 * recovered w through without also pre-multiplying x,y,z
				 * would leave the matrix multiply's translation term
				 * (glOrtho's non-zero M30, say) scaled by it instead of
				 * held fixed, so screen_x would come out divided by an
				 * extra factor. Multiplying x,y,z by the same w here
				 * reconstructs a genuine homogeneous coordinate: the factor
				 * cancels exactly in the position result, identical to the
				 * w=1 case, while w_s stays proportional to it so recip
				 * still drives texcoord perspective correction.
				 *
				 * real_w_scale multiplies the whole homogeneous coordinate
				 * (x*k, y*k, z*k, w*k), which represents the same point for
				 * any nonzero k -- both the perspective divide (z_s/w_s)
				 * and the hardware's perspective-correct varying
				 * interpolation, which uses the same 1/w_s factor in
				 * numerator and denominator, cancel a uniform k exactly.
				 * Shrinking k therefore shrinks every intermediate term of
				 * the QPU's matrix multiply proportionally without changing
				 * the mathematical result, which matters because float32
				 * precision is relative to magnitude and the subtractions
				 * inherent in a projection matrix's row-sum can leave a
				 * large absolute error behind after cancellation. Applied
				 * to BOTH branches uniformly: a caller's own
				 * pre-multiplication is just as valid a homogeneous
				 * coordinate to rescale further as this branch's. */
				if (w_from_q)
				{
					/* `(x * real_w_scale) / q` is mathematically
					 * `x * (1/q) * real_w_scale`, but it reaches the
					 * same result in two roundings per component instead
					 * of three, by never materialising the separately
					 * rounded reciprocal for this GPU-bound write. */
					swap_float32_into(&posbuf[i*4+0], (v->v.x * real_w_scale) / v->q);
					swap_float32_into(&posbuf[i*4+1], (v->v.y * real_w_scale) / v->q);
					swap_float32_into(&posbuf[i*4+2], (v->v.z * real_w_scale) / v->q);
					swap_float32_into(&posbuf[i*4+3], real_w_scale / v->q);
				}
				else
				{
					swap_float32_into(&posbuf[i*4+0], v->v.x * real_w_scale);
					swap_float32_into(&posbuf[i*4+1], v->v.y * real_w_scale);
					swap_float32_into(&posbuf[i*4+2], v->v.z * real_w_scale);
					swap_float32_into(&posbuf[i*4+3], real_w * real_w_scale);
				}

			}
			else
			{
				swap_float32_into(&posbuf[i*3+0], v->v.x);
				swap_float32_into(&posbuf[i*3+1], v->v.y);
				swap_float32_into(&posbuf[i*3+2], v->v.z);
			}
		}

	}
	}

	}

	/* First indexed draw of a lock: keep what was just packed. Recorded after
	 * the claim, so a grow inside it is already reflected in start/capacity. */
	if (ix != NULL && !pos_cached && !needs_real_w && !use_clip_space)
	{
		s_lockpos.buf      = posbuf;
		s_lockpos.epoch    = g_mglv3d_lock_epoch;
		s_lockpos.gen      = g_v3d_cl_generation;
		s_lockpos.slot     = backend->build_slot;
		s_lockpos.start    = sb->start;
		s_lockpos.capacity = sb->capacity;
		s_lockpos.nverts   = count;
	}

	/* Second attribute (attr1) -- the vertex/coordinate shader mnemonics are
	 * identical across every variant and structurally expect this slot bound
	 * whether or not the fragment shader consumes it (an untextured fragment
	 * shader has 0 varyings, so the values here do not affect its result).
	 * Its content: real per-vertex s/t (from `.v.u0/.v0`, GLTexCoord2f/4f,
	 * vertexbuffer_min.c) when textured; real per-vertex r/g/b/a (from
	 * `.color`, the CPU-working float struct vertexbuffer_min.c's GLVertex4f
	 * populates) when smooth, 4 floats instead of 2; s/t/r/g (4 floats) when
	 * combined, with b/a moved to a SECOND attribute (texbuf2); 4 floats
	 * (u0,v0,u1,v1, MGLVertex_t's own two independent texcoord pairs,
	 * MAX_TEXUNIT==2) when multitextured, matching VERTEX_MULTITEXTURE's own
	 * input layout; dummy zeros (2 floats, the textured/flat layout) when
	 * none of the above.
	 *
	 * A combined draw's six real floats per vertex (s,t,r,g,b,a) must NOT go
	 * into one attribute record: the hardware's attribute-record "vec_size"
	 * field is only 2 BITS wide, so 4 components is the absolute maximum one
	 * record can represent (v3d_packet.xml's "GL Shader State Attribute
	 * Record", "Vec size" field, size=2 bits), and asking for 6 is undefined
	 * behaviour that lands on the 3rd real component in practice. Hence the
	 * split into texbuf (4 real floats: s,t,r,g) and texbuf2 (2 real floats:
	 * b,a). VPM slot numbering is unaffected -- attr1's 4 components still
	 * land on slots 3-6 and attr2's 2 components on slots 7-8, exactly where
	 * the vertex shader expects them; only the attribute-record declarations
	 * differ. */
	i = combined ? 4 : (smooth ? 4 : (multitextured ? 4 : 2));
	/* `smooth_alphatest` shares `combined`'s vertex shader verbatim (both
	 * dispatch VERTEX_SMOOTH_TEXTURED, vex_code_offset 6144 -- see
	 * frag_code_offset/vex_code_offset's own ternary chains below), which
	 * unconditionally reads a 9-word input (pos + s,t + r,g,b,a), so it needs
	 * the SAME 2-attribute-record layout as `combined`, not the 1-record
	 * colour-only layout the generic `smooth && !multitextured` branch below
	 * provides. Without the second record the vertex shader reads colour
	 * where it expects s/t, and reads unallocated memory for 2 of its 4
	 * colour inputs.
	 *
	 * ONE claim covering both records, not two separate ones: v3d_cl_claim_
	 * grow can reallocate and repoint state_buf on overflow (see its own
	 * header comment, v3d_clbuf.c). Between two separate claims, the first
	 * claim's pointer (texbuf) would go stale -- still a valid, writable
	 * pointer, since the old block is not freed until frame end, but into a
	 * block state_buf no longer references, so v3d_context_flush_for_dma's
	 * CachePreDMA, which flushes the CURRENT state_buf.start/.used, would
	 * never make the CPU's writes through it visible to the GPU, while
	 * texbuf2's writes into the new block would be fine. A single claim makes
	 * growth atomic with respect to this attribute pair. */
	/*
	 * THE LIT ARMS FIRST. A lit draw carries no colour, so what the records hold
	 * differs from every unlit shape:
	 *
	 *   lit untextured : texbuf IS normbuf. No claim at all is made here -- the
	 *                    normal was already claimed, fused onto posbuf above.
	 *   lit textured   : texbuf is s,t (2 floats) and texbuf2 IS normbuf, again
	 *                    already claimed.
	 *
	 * So the lit path claims strictly less than the unlit one, and the
	 * single-claim rule the comment above insists on is satisfied trivially:
	 * there is only ever one claim in flight for the normal, the fused one.
	 */
	if (s_vbo)
	{
		/* Buffer objects: the same records as the arms below, from the
		 * buffers. An untextured unlit draw's attr1 is never read by its
		 * fragment shader; one zero pair with stride 0 serves every vertex. */
		texbuf2 = NULL;
		if (vbo_rec)
		{
			/* As the direct arm below: s,t then the colour, or the colour
			 * alone; the current colour is four bytes at stride 0. */
			FLOAT* cols = (FLOAT*)s_vbo->col;

			if (const_color)
			{
				ULONG* k = (ULONG*)v3d_cl_claim_fast(&context->device, sm, sb,
				                                      sizeof(ULONG), &backend->frame);

				if (k != NULL)
					*k = LE32(backend->fixed_color);
				cols = (FLOAT*)k;
			}
			texbuf  = textured ? s_vbo->tex : cols;
			texbuf2 = (textured && smooth) ? cols : NULL;
		}
		else if (lit)
		{
			/* A tracked colour rides texbuf2 when untextured and the fourth
			 * record (colbuf) when textured, as the arms below lay it out. */
			texbuf  = textured ? s_vbo->tex : normbuf;
			texbuf2 = textured ? normbuf : (vbo_cm ? (FLOAT*)s_vbo->col : NULL);
			if (vbo_cm)
				colbuf = (FLOAT*)s_vbo->col;
		}
		else if (textured)
			texbuf = s_vbo->tex;
		else
		{
			texbuf = (FLOAT*)v3d_cl_claim_fast(&context->device, sm, sb,
			                                    2 * sizeof(float), &backend->frame);
			swap_float32_into(&texbuf[0], 0.0f);
			swap_float32_into(&texbuf[1], 0.0f);
		}
		/* A skinned draw's palette and vertex uniforms (d_SkinUniforms), claimed
		 * before the fragment-uniform window below: their 3 KB can grow
		 * state_buf, and a growth inside the window drops the frame. */
		if (vbo_skin)
			skin_unif = d_SkinUniforms(context, backend, sm, sb, &skin_mix);
	}
	else if (direct)
	{
		/* NOTHING IS CLAIMED AND NOTHING IS PACKED. Every record reads the app's
		 * own array, each offset so its element 0 is the index bias's element.
		 * These pointers must never be written through -- they are the
		 * application's memory. mglv3d_direct_arrays has already refused any
		 * format the records cannot describe. */
		const MGLAPointer* ap = &context->ArrayPointer;
		ULONG base = (ULONG)g_mglv3d_direct_base;
		FLOAT* cols;

		if (const_color)
		{
			/* backend.fixed_color is packed A<<24|B<<16|G<<8|R, so LE32 of it
			 * lies in memory as R,G,B,A -- the byte order the colour record
			 * already reads. Four bytes, read by every index at stride 0.
			 *
			 * Claiming here is safe where the single-claim rule warns against
			 * it: on this path posbuf and texbuf are the app's own arrays, so a
			 * grow cannot strand them, and the index buffer's own grow check is
			 * taken after this point. */
			ULONG* k = (ULONG*)v3d_cl_claim_fast(&context->device, sm, sb,
			                                      sizeof(ULONG), &backend->frame);

			if (k != NULL)
				*k = LE32(backend->fixed_color);
			cols = (FLOAT*)k;
		}
		else
			cols = (FLOAT*)(ap->colors + (base * ap->colorstride));

		texbuf  = textured
		        ? (FLOAT*)(ap->texcoords + (base * ap->texcoordstride))
		        : cols;
		texbuf2 = (textured && smooth) ? cols : NULL;
	}
	else if (lit && !textured)
	{
		texbuf  = normbuf;
		/* The colour rides texbuf2 here, which this shape otherwise leaves
		 * free -- the same trick the normal already plays with texbuf. */
		texbuf2 = colormaterial ? colbuf : NULL;
	}
	else if (lit && multitextured)
	{
		/* Both texcoord pairs; the normal is the fused one, as for lit textured. */
		texbuf  = (FLOAT*)v3d_cl_claim_fast(&context->device, sm, sb,
		                                     count * 4 * sizeof(float), &backend->frame);
		texbuf2 = normbuf;
	}
	else if (lit && textured)
	{
		texbuf  = (FLOAT*)v3d_cl_claim_fast(&context->device, sm, sb,
		                                     count * 2 * sizeof(float), &backend->frame);
		texbuf2 = normbuf;
	}
	else if (combined || smooth_alphatest)
	{
		texbuf = (FLOAT*)v3d_cl_claim_fast(&context->device, sm, sb,
		                                    count * (i + 2) * sizeof(float), &backend->frame);
		texbuf2 = texbuf + (count * i);
	}
	else
	{
		/* mt_colour's r,g,b,a follow its two texcoord pairs (i is 4) in the
		 * same claim (the single-claim rule above): added, not tested.
		 * texbuf2 is read only by shapes with a third record, and among the
		 * draws that come here that is mt_colour alone. */
		texbuf = (FLOAT*)v3d_cl_claim_fast(&context->device, sm, sb,
		                                    count * (i + ((ULONG)mt_colour << 2)) * sizeof(float),
		                                    &backend->frame);
		texbuf2 = texbuf + (count * i);
	}

	/* GL_TEXTURE_ENV_MODE for unit 0, set on the texture object by texture.c's
	 * tex_SetEnv. `combined` (smooth+textured, the branch below)
	 * unconditionally multiplies the sampled texel by the per-vertex colour,
	 * which is correct for GL_MODULATE but NOT for GL_REPLACE/GL_DECAL, and
	 * no separate REPLACE fragment shader exists. So white (1,1,1,1) is fed
	 * into the same modulate shader in place of the true vertex colour when
	 * REPLACE or DECAL is requested -- texture * white == texture, i.e. true
	 * replace, with no new shader variant. GL_DECAL takes the same
	 * white-multiply path; it is identical to REPLACE for a texture with no
	 * alpha channel. */
	/* Every predicate below is constant for the draw, so the shape is chosen
	 * once and each shape has its own loop. The per-vertex chain at the end
	 * is kept for texture-matrix draws (their volatile coefficients stay in
	 * that loop), and it is the reference for what each loop writes. */
	if (s_vbo)
	{
		/* Buffer objects: the buffers' GPU copies are the attribute data. */
	}
	else if (direct)
	{
		/* This arm exists to guarantee no LATER arm runs: posbuf, texbuf and
		 * texbuf2 are the application's own arrays here, and `combined` would
		 * write the driver's floats over application memory. */
	}
	/*
	 * THE LIT ARM MUST COME BEFORE EVERY COLOUR ARM, and this is the one place
	 * in the whole lit path where getting the order wrong is silently
	 * destructive rather than merely wrong: for a lit untextured draw texbuf IS
	 * normbuf, so any arm below that packs a colour into texbuf would overwrite
	 * the normals with colours. The geometry would still draw, lit by whatever
	 * the colour bytes happen to mean as a direction.
	 *
	 * texmat_on is honoured here too: a lit draw with a texture matrix active
	 * still needs its s,t transformed, so it falls through to the generic
	 * per-vertex chain at the end -- which is why the lit predicate does NOT
	 * exclude texmat_on, but this fast arm does.
	 */
	else if (!texmat_on && lit)
	{
		FLOAT* n = normbuf;
		FLOAT* t = texbuf;
		FLOAT* c = colbuf;

		if (seq)
		{
			const MGLVertex* v = vb;

			for (i = 0; i < count; i++, v++, n += 3)
			{
				d_PackNormal3(n, v, context);
				if (textured)
				{
					swap_float32_into(&t[0], v->v.u0);
					swap_float32_into(&t[1], v->v.v0);
					/* Unit 1's pair for a lit multitextured draw. The record
					 * declares four components and the vertex shader reads this
					 * pair at inputs 5 and 6. */
					if (multitextured)
					{
						swap_float32_into(&t[2], v->v.u1);
						swap_float32_into(&t[3], v->v.v1);
						t += 4;
					}
					else
						t += 2;
				}
				/* GL_COLOR_MATERIAL's own record, written last because it is
				 * declared last. */
				if (colormaterial)
				{
					swap_float32_into(&c[0], v->color.r);
					swap_float32_into(&c[1], v->color.g);
					swap_float32_into(&c[2], v->color.b);
					swap_float32_into(&c[3], v->color.a);
					c += 4;
				}
			}
		}
		else
		{
			for (i = 0; i < count; i++, n += 3)
			{
				const MGLVertex* v = &vb[indices[i]];

				d_PackNormal3(n, v, context);
				if (textured)
				{
					swap_float32_into(&t[0], v->v.u0);
					swap_float32_into(&t[1], v->v.v0);
					/* Unit 1's pair for a lit multitextured draw. The record
					 * declares four components and the vertex shader reads this
					 * pair at inputs 5 and 6. */
					if (multitextured)
					{
						swap_float32_into(&t[2], v->v.u1);
						swap_float32_into(&t[3], v->v.v1);
						t += 4;
					}
					else
						t += 2;
				}
				/* GL_COLOR_MATERIAL's own record, written last because it is
				 * declared last. */
				if (colormaterial)
				{
					swap_float32_into(&c[0], v->color.r);
					swap_float32_into(&c[1], v->color.g);
					swap_float32_into(&c[2], v->color.b);
					swap_float32_into(&c[3], v->color.a);
					c += 4;
				}
			}
		}
	}
	else if (!texmat_on && (combined || smooth_alphatest))
	{
		FLOAT* t = texbuf;
		FLOAT* t2 = texbuf2;

		if (seq)
		{
			const MGLVertex* v = vb;

			if (replace_white && replace_kind == D_RK_WHITE)
				for (i = 0; i < count; i++, v++, t += 4, t2 += 2)
					d_PackCombinedWhite(t, t2, v);
			else if (replace_white)
				for (i = 0; i < count; i++, v++, t += 4, t2 += 2)
					d_PackCombinedReplace(t, t2, v, replace_kind);
			else
				for (i = 0; i < count; i++, v++, t += 4, t2 += 2)
					d_PackCombined(t, t2, v);
		}
		else if (replace_white && replace_kind == D_RK_WHITE)
		{
			for (i = 0; i < count; i++, t += 4, t2 += 2)
				d_PackCombinedWhite(t, t2, &vb[indices[i]]);
		}
		else if (replace_white)
		{
			for (i = 0; i < count; i++, t += 4, t2 += 2)
				d_PackCombinedReplace(t, t2, &vb[indices[i]], replace_kind);
		}
		else
		{
			for (i = 0; i < count; i++, t += 4, t2 += 2)
				d_PackCombined(t, t2, &vb[indices[i]]);
		}
	}
	else if (!texmat_on && smooth && !multitextured)
	{
		FLOAT* t = texbuf;

		if (seq)
		{
			const MGLVertex* v = vb;

			for (i = 0; i < count; i++, v++, t += 4)
				d_PackSmooth(t, v);
		}
		else
		{
			for (i = 0; i < count; i++, t += 4)
				d_PackSmooth(t, &vb[indices[i]]);
		}
	}
	else if (!texmat_on && multitextured)
	{
		FLOAT* t = texbuf;

		if (seq)
		{
			const MGLVertex* v = vb;

			for (i = 0; i < count; i++, v++, t += 4)
				d_PackMulti(t, v);
		}
		else
		{
			for (i = 0; i < count; i++, t += 4)
				d_PackMulti(t, &vb[indices[i]]);
		}
		if (mt_colour)
		{
			/* r,g,b,a in order: the vertex shader passes them straight to the
			 * varyings FRAGMENT_LIT_MULTITEXTURE multiplies channel by channel. */
			FLOAT* c = texbuf2;

			for (i = 0; i < count; i++, c += 4)
			{
				const MGLVertex* v = &vb[seq ? i : indices[i]];

				swap_float32_into(&c[0], v->color.r);
				swap_float32_into(&c[1], v->color.g);
				swap_float32_into(&c[2], v->color.b);
				swap_float32_into(&c[3], v->color.a);
			}
		}
	}
	else if (!texmat_on && textured)
	{
		FLOAT* t = texbuf;

		if (seq)
		{
			const MGLVertex* v = vb;

			for (i = 0; i < count; i++, v++, t += 2)
				d_PackTextured(t, v);
		}
		else
		{
			for (i = 0; i < count; i++, t += 2)
				d_PackTextured(t, &vb[indices[i]]);
		}
	}
	else if (!texmat_on)
	{
		/* Untextured flat: two zero words per vertex, as the chain's last arm. */
		FLOAT* t = texbuf;

		for (i = 0; i < count; i++, t += 2)
		{
			swap_float32_into(&t[0], 0.0f);
			swap_float32_into(&t[1], 0.0f);
		}
	}
	else
	{
	for (i = 0; i < count; i++)
	{
		MGLVertex* v = &vb[indices[i]];

		if (combined || smooth_alphatest)
		{
			/* `combined` and `smooth_alphatest` share
			 * VERTEX_SMOOTH_TEXTURED, so both need the same s,t + r,g,b,a
			 * layout here -- see this function's own texbuf2-allocation
			 * comment above. */
			swap_float32_into(&texbuf[i*4+0], TEXMAT_S(texmat_on, texmat, v));
			swap_float32_into(&texbuf[i*4+1], TEXMAT_T(texmat_on, texmat, v));

			if (replace_white)
			{
				swap_float32_into(&texbuf[i*4+2], (replace_kind == D_RK_RGB) ? v->color.r : 1.0f);
				swap_float32_into(&texbuf[i*4+3], (replace_kind == D_RK_RGB) ? v->color.g : 1.0f);
				swap_float32_into(&texbuf2[i*2+0], (replace_kind == D_RK_RGB) ? v->color.b : 1.0f);
				swap_float32_into(&texbuf2[i*2+1], (replace_kind == D_RK_A) ? v->color.a : 1.0f);
			}
			else
			{
				/* Natural r,g,b,a order into attribute slots 5,6,7,8 --
				 * the same order the vertex shader's own ldvpmv_in
				 * comments use, and the same order the non-combined
				 * branch below writes.
				 *
				 * Both sides of this are straight: the vertex shader is a
				 * pure passthrough (ldvpmv_in 5,6,7,8 -> stvpmv 6,7,8,9,
				 * no reordering), and the fragment shaders that consume
				 * these varyings modulate rf7 x rf20 and rf9 x rf22, so
				 * each reads the channel it names. Writing b,g,r,a here
				 * while crossing the modulate operands in the shader
				 * emits the same colour -- the two transpositions cancel
				 * -- but changing ONE side alone inverts red and blue
				 * across every textured+smooth fragment shader this
				 * branch's guard can select. */
				swap_float32_into(&texbuf[i*4+2], v->color.r);
				swap_float32_into(&texbuf[i*4+3], v->color.g);
				swap_float32_into(&texbuf2[i*2+0], v->color.b);
				swap_float32_into(&texbuf2[i*2+1], v->color.a);
			}
		}
		/* `!multitextured` is what keeps this branch from winning over the
		 * `multitextured` branch below when both are true, which would write
		 * the per-vertex COLOUR into texbuf instead of unit 1's real
		 * texcoords (u1,v1) -- the same mutually-exclusive-by-construction
		 * rule `combined` above follows. */
		else if (smooth && !multitextured)
		{
			/* This branch is exclusively the plain untextured-smooth case,
			 * which dispatches VERTEX_SMOOTH + FRAGMENT_UNTEXTURED_SMOOTH.
			 * Both read and write colour as plain sequential r,g,b,a (see
			 * v3d_assembler.c's g_vertex_shader_smooth_assembly: ldvpmv_in
			 * rf11-15 labelled r,g,b,a in order;
			 * g_fragment_shader_untextured_smooth_assembly: 4 sequential
			 * ldvary calls straight to rf7-10, no crossing), so this pairing
			 * needs no swap. */
			swap_float32_into(&texbuf[i*4+0], v->color.r);
			swap_float32_into(&texbuf[i*4+1], v->color.g);
			swap_float32_into(&texbuf[i*4+2], v->color.b);
			swap_float32_into(&texbuf[i*4+3], v->color.a);
		}
		else if (multitextured)
		{
			/* Unit 0 only -- see v_TexMatrixActive's own comment on why there
			 * is one texture matrix and it is unit 0's. */
			swap_float32_into(&texbuf[i*4+0], TEXMAT_S(texmat_on, texmat, v));
			swap_float32_into(&texbuf[i*4+1], TEXMAT_T(texmat_on, texmat, v));
			swap_float32_into(&texbuf[i*4+2], v->v.u1);
			swap_float32_into(&texbuf[i*4+3], v->v.v1);
			if (mt_colour)
			{
				swap_float32_into(&texbuf2[i*4+0], v->color.r);
				swap_float32_into(&texbuf2[i*4+1], v->color.g);
				swap_float32_into(&texbuf2[i*4+2], v->color.b);
				swap_float32_into(&texbuf2[i*4+3], v->color.a);
			}
		}
		else if (textured)
		{
			swap_float32_into(&texbuf[i*2+0], TEXMAT_S(texmat_on, texmat, v));
			swap_float32_into(&texbuf[i*2+1], TEXMAT_T(texmat_on, texmat, v));
		}
		else
		{
			swap_float32_into(&texbuf[i*2+0], 0.0f);
			swap_float32_into(&texbuf[i*2+1], 0.0f);
		}
	}
	}


	/* Lock-aware draw: the caller's indices, rebased to the locked range and
	 * byte-swapped for the GPU, padded to a 4-byte boundary. A grow inside
	 * this claim would leave posbuf/texbuf in the abandoned block, so it drops
	 * the frame the way the uniform sequence below does. */
	if (ix != NULL)
	{
		int k;
		int cap_before = sb->capacity;
		/* In locals, else GCC reloads both from *ix per index. */
		const int nidx = ix->nidx;
		const int first = ix->first;

		idxbytes = ((ULONG)nidx * 2 + 3) & ~3UL;
		idxbuf = (UWORD*)v3d_cl_claim_fast(&context->device, sm, sb,
		                                   idxbytes, &backend->frame);
		if (sb->capacity != cap_before)
		{
			E_FEW(("gl_EmitPrimitiveV3D: state_buf grew while claiming the index buffer -- marking frame corrupted, dropping\n"));
			backend->frame_corrupted = TRUE;
			return;
		}

		switch (ix->type)
		{
			case GL_UNSIGNED_BYTE:
			{
				const GLubyte *p = (const GLubyte *)ix->indices;
				for (k = 0; k < nidx; k++)
					idxbuf[k] = LE16((UWORD)((int)p[k] - first));
				break;
			}
			case GL_UNSIGNED_SHORT:
			{
				const GLushort *p = (const GLushort *)ix->indices;
				for (k = 0; k < nidx; k++)
					idxbuf[k] = LE16((UWORD)((int)p[k] - first));
				break;
			}
			default:
			{
				const GLuint *p = (const GLuint *)ix->indices;
				for (k = 0; k < nidx; k++)
					idxbuf[k] = LE16((UWORD)(p[k] - (GLuint)first));
				break;
			}
		}

		if (idxbytes > (ULONG)nidx * 2)
			idxbuf[nidx] = 0;

	}

	/* Fragment uniforms -- a TMU config parameter pair (texture-state +
	 * sampler-state addresses, from v3d_texture_emit_state above) when
	 * textured; otherwise the flat fixed_color (context->backend.fixed_color,
	 * synced by vertexbuffer_min.c's GLColor3f/4f), unpacked to float. */
	unif_frag_address = d_CurrentBufferAddress(backend);
	/* Snapshot state_buf's capacity right here, before the multi-claim
	 * sequence below (TMU config pairs, colour, fog, alphatest, point size)
	 * that all append to the SAME uniform stream this address points at. If
	 * any of those claims triggers a grow, state_buf's buf->start moves to a
	 * new block -- this captured address still points at the old one, which
	 * the deferred-free keeps alive but which no longer receives the LATER
	 * writes in this same sequence: they land in the new block instead.
	 * Checked right before this draw's own commit point, below. */
	unif_frag_pre_capacity = sb->capacity;
	if (textured)
	{
		/* A combined, unfogged, non-point draw's whole fragment-uniform stream
		 * is this pair, and the pair is a function of the two record
		 * addresses alone. So one written for these records in this
		 * generation and state_buf block is reused (texture cache fragpair). */
		/* NOT for envblend: that shape's stream is this pair PLUS three
		 * environment-colour words, so a cached address describing the pair
		 * alone does not describe it. envadd reads no uniform of its own and
		 * stays cacheable. */
		d_texcache_entry* pe = (combined && !fog && !smooth_point && !env_blend &&
		                        tex0_entry != NULL &&
		                        tex0_entry->tex == bound_tex && tex0_entry->sb_start == sb->start &&
		                        tex0_entry->ts_addr == textureShaderStateAddress &&
		                        tex0_entry->ss_addr == textureSamplerStateAddress) ? tex0_entry : NULL;

		if (pe != NULL && pe->fragpair != 0)
		{
			unif_frag_address = pe->fragpair;
		}
		else
		{
		v3d_tmu_config_parameter_0* p0 = (v3d_tmu_config_parameter_0*)v3d_cl_claim_fast(
			&context->device, sm, sb, sizeof(v3d_tmu_config_parameter_0), &backend->frame);
		v3d_tmu_config_parameter_1* p1;

		p0->return_words_of_texture_data = 3;
		p0->texture_state_address_rshift_4 = textureShaderStateAddress >> 4;
		swivel = (ULONG*)p0;
		swivel[0] = LE32(swivel[0]);

		p1 = (v3d_tmu_config_parameter_1*)v3d_cl_claim_fast(
			&context->device, sm, sb, sizeof(v3d_tmu_config_parameter_1), &backend->frame);
		/* per_pixel_mask_enable/unnormalized_coordinates/output_type_32_bit
		 * MUST be assigned explicitly: v3d_cl_claim_grow's memory is not
		 * zeroed per allocation (only a one-time pool memset at context
		 * init), so an unassigned bit reads back whatever was previously in
		 * that CL buffer region. If leftover content set
		 * unnormalized_coordinates=1, every texture fetch would sample raw
		 * pixel addresses instead of this driver's normalized 0-1 UV
		 * convention -- black textures, or outright crashes from wildly
		 * out-of-range TMU fetch addresses. Same uninitialized
		 * packed-struct-bitfield class as the texture-state and
		 * shader-state records, in a struct populated on EVERY
		 * textured/multitextured draw call. */
		p1->per_pixel_mask_enable = FALSE;
		p1->unnormalized_coordinates = FALSE;
		p1->output_type_32_bit = FALSE;
		p1->sampler_state_address_rshift_3 = textureSamplerStateAddress >> 3;
		swivel = (ULONG*)p1;
		swivel[0] = LE32(swivel[0]);

		/* Without growth the pair is the 8 bytes at unif_frag_address. */
		if (pe != NULL && sb->capacity == unif_frag_pre_capacity)
		{
			pe->fragpair = unif_frag_address;
		}
		}

		D(("gl_EmitPrimitiveV3D: textured, texShaderState=%08lx texSamplerState=%08lx\n",
		   (ULONG)textureShaderStateAddress, (ULONG)textureSamplerStateAddress));

		/* Unit 1's TMU config pair, appended immediately after unit 0's --
		 * matching g_fragment_shader_multitexture_assembly's own read order
		 * (unit 0's 2 wrtmuc calls consume the first 2 uniform words, unit
		 * 1's 2 wrtmuc calls consume these next 2). */
		if (multitextured)
		{
			v3d_tmu_config_parameter_0* p0b = (v3d_tmu_config_parameter_0*)v3d_cl_claim_fast(
				&context->device, sm, sb, sizeof(v3d_tmu_config_parameter_0), &backend->frame);
			v3d_tmu_config_parameter_1* p1b;

			p0b->return_words_of_texture_data = 3;
			p0b->texture_state_address_rshift_4 = textureShaderStateAddress2 >> 4;
			swivel = (ULONG*)p0b;
			swivel[0] = LE32(swivel[0]);

			p1b = (v3d_tmu_config_parameter_1*)v3d_cl_claim_fast(
				&context->device, sm, sb, sizeof(v3d_tmu_config_parameter_1), &backend->frame);
			/* Same explicit-assignment rule as unit 0's p1 above -- see that
			 * comment. */
			p1b->per_pixel_mask_enable = FALSE;
			p1b->unnormalized_coordinates = FALSE;
			p1b->output_type_32_bit = FALSE;
			p1b->sampler_state_address_rshift_3 = textureSamplerStateAddress2 >> 3;
			swivel = (ULONG*)p1b;
			swivel[0] = LE32(swivel[0]);

			D(("gl_EmitPrimitiveV3D: multitextured, texShaderState2=%08lx texSamplerState2=%08lx\n",
			   (ULONG)textureShaderStateAddress2, (ULONG)textureSamplerStateAddress2));

			/* The combine shaders stop at four. The unlit GL_GREATER pair
			 * (mt_alphatest) reads alpha_ref and the TLB word next, as the
			 * alpha-test block further down writes them for every other
			 * shape. Nothing between here and that block is written for this
			 * draw (no colour words, no fog), so the stream is the same, and
			 * a draw that is not multitextured pays no test for it. */
			if (mt_alphatest)
			{
				ULONG* au = (ULONG*)v3d_cl_claim_fast(&context->device, sm, sb, 2 * sizeof(ULONG), &backend->frame);
				swap_float32_into(&au[0], backend->alpha_ref);
				au[1] = LE32(0xffffff84u);
			}
		}
		/* The plain textured+flat case dispatches to
		 * FRAGMENT_TEXTURED_COLORMOD (see frag_code_offset's terminal
		 * fallback), which reads 4 uniforms in the order blue/green/red/alpha
		 * (rf7/rf8/rf9/rf10, see v3d_assembler.c). fixed_color's RED bits
		 * multiply rf7 and its BLUE bits rf9, matching the texture sample's
		 * own hardware channel layout rather than fixed_color's logical
		 * order.
		 *
		 * This condition must match EXACTLY the cases that reach the shaders
		 * which read these words: a uniform written for a shader that does
		 * not read it desynchronises the CL stream for the draw. The flat
		 * textured alpha-test family and the flat textured fog family both
		 * modulate by these same four words (v3d_assembler.c), ahead of their
		 * own, so neither `alphatest` nor `fog` is excluded here. The stream
		 * for a flat textured fogged draw is
		 *   [TMU][TMU][r][g][b][a][eye U0,U1,U2][fog x5][fog colour x3](+[alpha_ref][TLB cfg])
		 * and the shaders read it in exactly that order.
		 *
		 * What is excluded, and must stay excluded: `multitextured` feeds its
		 * own colour, and `combined` and every smooth shape read colour from
		 * a per-vertex varying. The untextured shapes take the else branch
		 * below, which always writes these four words.
		 *
		 * `lit` is excluded for the same reason as the smooth shapes -- a lit
		 * draw's colour arrives as a varying -- and it has to be, because a
		 * lit textured draw can carry an alpha test: under GL_FLAT neither
		 * `combined` nor `smooth` is set, so without this term four unread
		 * colour words would sit between the TMU configs and the threshold
		 * and the shader would read red as its alpha reference. For a lit
		 * textured draw WITHOUT alpha test the shader reads no uniforms past
		 * the TMU pair, so dropping them changes nothing but the stream size. */
		if (!multitextured && !combined && !(smooth && !multitextured) && !lit)
		{
			FLOAT* ca = (FLOAT*)v3d_cl_claim_fast(&context->device, sm, sb, 4 * sizeof(float), &backend->frame);

			/* GL_REPLACE and GL_DECAL: white, so the shader's multiply by this
			 * colour is the identity and the texel passes through. These are
			 * the words the COLORMOD shader and the flat fog and alpha-test
			 * families all modulate by, which is why one substitution covers
			 * every flat shape -- the same trick d_PackCombinedWhite plays per
			 * vertex for a smooth draw.
			 *
			 * NOT memoized: s_colm's key is fixed_color, so white stored under
			 * it would be served to a GL_MODULATE draw of the same colour.
			 * Four constant words need no memo anyway. */
			if (replace_white)
			{
				v3d_u32 fc = backend->fixed_color;

				/* By base format (replace_kind): (r,g,b,1) keeps the
				 * current colour under an ALPHA texture, (1,1,1,a) its alpha
				 * under one without alpha. */
				swap_float32_into(&ca[0], (replace_kind == D_RK_RGB) ? (float)( fc        & 0xFF) / 255.0f : 1.0f);
				swap_float32_into(&ca[1], (replace_kind == D_RK_RGB) ? (float)((fc >>  8) & 0xFF) / 255.0f : 1.0f);
				swap_float32_into(&ca[2], (replace_kind == D_RK_RGB) ? (float)((fc >> 16) & 0xFF) / 255.0f : 1.0f);
				swap_float32_into(&ca[3], (replace_kind == D_RK_A)   ? (float)((fc >> 24) & 0xFF) / 255.0f : 1.0f);
			}
			/* The words are memoized on fixed_color and FPCR (s_colm). */
			else if (d_ColorMemoCopy((ULONG*)ca, backend, sb->start, fpcr))
			{
			}
			else
			{
			swap_float32_into(&ca[0], (float)( backend->fixed_color        & 0xFF) / 255.0f); /* red -> multiplies rf7 */
			swap_float32_into(&ca[1], (float)((backend->fixed_color >>  8) & 0xFF) / 255.0f); /* green -> multiplies rf8 */
			swap_float32_into(&ca[2], (float)((backend->fixed_color >> 16) & 0xFF) / 255.0f); /* blue -> multiplies rf9 */
			swap_float32_into(&ca[3], (float)((backend->fixed_color >> 24) & 0xFF) / 255.0f); /* alpha */
			d_ColorMemoStore((const ULONG*)ca, backend, sb->start, fpcr);
			}
		}

		/* GL_BLEND's environment colour, three words, red/green/blue in the same
		 * order the four colour words above use -- so Cc's red pairs with the
		 * texel half Cp's red does. Written for envblend ONLY: a word written
		 * for a shader that does not read it desynchronises the stream, and
		 * envadd reads none of its own.
		 *
		 * GL_BLEND's alpha is Ap * As, with no environment term, so the fourth
		 * component is not written. */
		if (env_blend)
		{
			FLOAT* ec = (FLOAT*)v3d_cl_claim_fast(&context->device, sm, sb,
			                                       3 * sizeof(float), &backend->frame);

			swap_float32_into(&ec[0], context->TexEnvColor[0][0]);
			swap_float32_into(&ec[1], context->TexEnvColor[0][1]);
			swap_float32_into(&ec[2], context->TexEnvColor[0][2]);
		}
	}
	else
	{
		col = (FLOAT*)v3d_cl_claim_fast(&context->device, sm, sb, 4 * sizeof(float), &backend->frame);

		/* The words are memoized on fixed_color and FPCR (s_colm). */
		if (d_ColorMemoCopy((ULONG*)col, backend, sb->start, fpcr))
		{
		}
		else
		{
		swap_float32_into(&col[0], (float)( backend->fixed_color        & 0xFF) / 255.0f);
		swap_float32_into(&col[1], (float)((backend->fixed_color >>  8) & 0xFF) / 255.0f);
		swap_float32_into(&col[2], (float)((backend->fixed_color >> 16) & 0xFF) / 255.0f);
		swap_float32_into(&col[3], (float)((backend->fixed_color >> 24) & 0xFF) / 255.0f);
		d_ColorMemoStore((const ULONG*)col, backend, sb->start, fpcr);
		}
	}

	/* Fog/alphatest uniforms, appended AFTER whatever base uniforms the
	 * textured/untextured branch above already wrote (the 2 TMU-config
	 * structs, or the 4 flat-colour floats) -- the fog/alphatest fragment
	 * shaders read exactly these via ldunifrf right after their own base
	 * sequence, see v3d_assembler.c's own comments on
	 * g_fragment_shader_textured_fog_assembly/textured_alphatest_assembly. */
	if (fog)
	{
		/* Eight words. The shaders compute
		 *     f = M*(A + B*c) + (1-M) * 2^(C*c + D*c*c)
		 * with c = eye distance, which covers all three GL fog modes from
		 * one instruction sequence -- so a mode change costs no new shader
		 * variant. Everything mode-specific is folded into these
		 * coefficients here, exactly as MESA's st_nir_lower_fog.c folds its
		 * own into gl_MesaFogParamsOptimized.
		 *
		 * LINEAR: f = (end - c)/(end - start), so A = end/(end-start) and
		 *         B = -1/(end-start), with M = 1 selecting this branch. The
		 *         exponential term still evaluates (to 2^0 = 1) and is
		 *         multiplied away by (1-M).
		 * EXP:    f = e^(-d*c) = 2^(-d*log2(e) * c), so C = -d*log2(e).
		 * EXP2:   f = e^(-(d*c)^2) = 2^(-d*d*log2(e) * c*c), so
		 *         D = -d*d*log2(e).
		 * M = 1 for LINEAR, 0 otherwise; the unused coefficients are zeroed
		 * so the other branch contributes nothing rather than garbage. */
		/* AND THREE MORE IN FRONT: the eye distance c is U0*W + U1*Z + U2 in the
		 * shaders (W = clip w, Z = window z, both in the fragment's payload),
		 * from the projection's last row. A perspective projection has
		 * w = P43*z + P44, so c = -z = (P44 - W)/P43: U0 = -1/P43, U2 = P44/P43
		 * -- the usual P43 = -1, P44 = 0 gives c = W. glOrtho has
		 * P43 = 0 and w = P44 (W is the same for every fragment), so c comes
		 * from the window z: Z = z_ndc*sz + az and z_ndc = (P33*z + P34)/P44
		 * give U1 = -P44/(sz*P33), U2 = (P34 + az*P44/sz)/P33. GL takes the
		 * fog distance in eye coordinates, and under glOrtho W carries none of
		 * it: c = W would fog every fragment by the same factor. */
		FLOAT* fu = (FLOAT*)v3d_cl_claim_fast(&context->device, sm, sb, 11 * sizeof(float), &backend->frame);
		{
			const float* pm = context->Projection[context->ProjectionNr].v;
			const float* mv = CurrentMV->v;
			float u0 = 1.0f, u1 = 0.0f, u2 = 0.0f;
			/* The formulas read eye z off W or Z, which holds only when the
			 * modelview is affine (last row 0 0 0 1) and the vertices have
			 * w = 1: a program that loads its perspective into GL_MODELVIEW
			 * under an identity projection, or draws with glVertex4f, keeps
			 * c = W. */
			int plain = (mv[3] == 0.0f && mv[7] == 0.0f && mv[11] == 0.0f && mv[15] == 1.0f &&
			             !(g_mglv3d_vb_gather == 0 ? context->VBRealW : g_mglv3d_vb_gather == 2));

			/* Only for a last row (and, under glOrtho, a third row) without x
			 * and y terms: a camera transform on the projection stack mixes
			 * eye x and y into w and z, and the formulas would scale c by
			 * 1/P43. Such a projection keeps c = W, the clip depth. The
			 * shaders take |c|, so a mirrored projection (P43 > 0) fogs too. */
			if (!plain)
				;
			else if (pm[11] != 0.0f && pm[3] == 0.0f && pm[7] == 0.0f)
			{
				u0 = -1.0f / pm[11];
				u2 = pm[15] / pm[11];
			}
			else if (pm[11] == 0.0f && pm[10] != 0.0f && context->sz != 0.0f &&
			         pm[3] == 0.0f && pm[7] == 0.0f && pm[2] == 0.0f && pm[6] == 0.0f)
			{
				u0 = 0.0f;
				u1 = -pm[15] / (context->sz * pm[10]);
				u2 = (pm[14] + context->az * pm[15] / context->sz) / pm[10];
			}
			swap_float32_into(&fu[0], u0);
			swap_float32_into(&fu[1], u1);
			swap_float32_into(&fu[2], u2);
			fu += 3;
		}

		/* The words are memoized on the fog parameters and FPCR (s_fogm). */
		if (d_FogMemoCopy((ULONG*)fu, backend, sb->start, fpcr))
		{
		}
		else
		{
		float range = backend->fog_end - backend->fog_start;
		float invRange = (range > -0.0001f && range < 0.0001f) ? 0.0f : (1.0f / range);
		float density = backend->fog_density;
		const float LOG2E = 1.442695041f;
		float fA = 0.0f, fB = 0.0f, fC = 0.0f, fD = 0.0f, fM = 0.0f;

		if (backend->fog_mode == V3D_FOG_EXP)
		{
			fC = -density * LOG2E;
		}
		else if (backend->fog_mode == V3D_FOG_EXP2)
		{
			fD = -density * density * LOG2E;
		}
		else /* V3D_FOG_LINEAR, and the defensive default */
		{
			fA = backend->fog_end * invRange;
			fB = -invRange;
			fM = 1.0f;
		}

		swap_float32_into(&fu[0], fA);
		swap_float32_into(&fu[1], fB);
		swap_float32_into(&fu[2], fC);
		swap_float32_into(&fu[3], fD);
		swap_float32_into(&fu[4], fM);
		swap_float32_into(&fu[5], (float)backend->fog_r / 255.0f);
		swap_float32_into(&fu[6], (float)backend->fog_g / 255.0f);
		swap_float32_into(&fu[7], (float)backend->fog_b / 255.0f);
		D(("gl_EmitPrimitiveV3D: fog uniforms fogEnd=%ld invRange=%ld (millis)\n",
		   (LONG)(backend->fog_end * 1000.0f), (LONG)(invRange * 1000.0f)));
		d_FogMemoStore((const ULONG*)fu, backend, sb->start, fpcr);
		}
	}
	/* NOT `else if`: a combined fog+alphatest draw needs BOTH blocks, and in
	 * exactly this order -- the fog words first, then alpha_ref, then the TLB
	 * config word, which is what the combined shaders read. The fog-only and
	 * alphatest-only paths write only their own block, because the other
	 * predicate is false. */
	/* The two smooth-shape sources are here for the same reason: their shaders
	 * read the threshold with ldunifrf and consume the config word with the
	 * same tlbu write. For the untextured smooth shapes the index works out
	 * identically to the flat untextured one -- the smooth family's four
	 * ldunifrf.rf24 reads step over the same four colour words the flat family
	 * reads for real. */
	if (alphatest || smooth_alphatest || smooth_untex_alphatest || lit_alphatest)
	{
		/* Two words: alpha_ref, plus a TLB config word for the passthrough
		 * depth write.
		 *
		 * The `or tlbu, ...` instruction in the alphatest shaders
		 * consumes one word from THIS stream implicitly -- unlike the
		 * explicit ldunifrf reads, it takes whatever the next sequential
		 * uniform is. So the config word has to sit at exactly the index
		 * the shader's tlbu write lands on. For the untextured, unfogged
		 * shape that is index 5: the untextured branch writes 4 colour
		 * words (col[], consumed by ldunifrf rf7/rf8/rf9/rf10) and then
		 * this alpha_ref word (rf15), = 5 words read before the tlbu
		 * executes. Appending here therefore lands it correctly.
		 *
		 * 0xffffff84 = TLB_TYPE_DEPTH (2<<6) | TLB_V42_DEPTH_TYPE_INVARIANT
		 * (0<<3) | TLB_SAMPLE_MODE_PER_PIXEL (1<<2), or'd with 0xffffff00
		 * exactly as MESA does (nir_to_vir.c emit_frag_end). INVARIANT =
		 * take Z from the FEP, i.e. a passthrough. LE32 for the same
		 * reason swap_float32 exists -- V3D reads little-endian, m68k is
		 * big-endian.
		 *
		 * Written for EVERY alphatest draw, not only the variants that
		 * carry the tlbu instruction. A shader that does not consume it
		 * simply leaves it unread, which is harmless -- writing more
		 * uniforms than are read is fine, reading more than written is the
		 * bug class this file's other comments warn about -- and it keeps
		 * the stream layout identical across all alphatest variants. */
		ULONG* au = (ULONG*)v3d_cl_claim_fast(&context->device, sm, sb, 2 * sizeof(ULONG), &backend->frame);
		swap_float32_into(&au[0], backend->alpha_ref);
		au[1] = LE32(0xffffff84u);
		D(("gl_EmitPrimitiveV3D: alphatest uniform ref=%ld (millis) + TLB depth cfg\n", (LONG)(backend->alpha_ref * 1000.0f)));
	}

	/* Smooth points: the point size, then the TLB config word for the disc
	 * shaders' passthrough Z write -- the same word, for the same reason, as
	 * the alphatest block above (which never runs together with this one).
	 * The live glPointSize is the right value because POINT_SIZE is emitted
	 * per draw: the shader and the rasterizer therefore measure against the
	 * same size, which a per-pass latch could not guarantee. */
	if (smooth_point)
	{
		ULONG* pu = (ULONG*)v3d_cl_claim_fast(&context->device, sm, sb, 2 * sizeof(ULONG), &backend->frame);
		swap_float32_into(&pu[0], context->CurrentPointSize);
		pu[1] = LE32(0xffffff84u);
	}

	/* Vertex/coordinate uniforms -- scale_p/scale_p_y are derived from the GL
	 * app's real viewport (context->sx/sy, viewport half-extents in pixels,
	 * GLViewport/viewport.c), not the full backend width/height, the same
	 * quantities the ClipWindow/viewport packets use.
	 *
	 * The two scales are genuinely separate: scale_p = sx*2 (X pixel extent)
	 * and scale_p_y = sy*2 (Y pixel extent), so each axis gets its own true
	 * screen-space scale. One shared scale would map only one axis 1:1 to the
	 * screen on a non-square viewport, and rotating geometry under that
	 * mismatch SHEARS it rather than merely stretching it. Every
	 * vertex/coordinate shader variant reads two scale uniforms (rf10 =
	 * scale_p, a second register for scale_p_y) and uses each in its own
	 * x_p/y_p formula -- see v3d_assembler.c's own comments.
	 *
	 * M_00..M_33 = the GL app's real CombinedMatrix (ModelView * Projection,
	 * matrix.c).
	 *
	 * The row/column mapping onto M_XY is derived from two independent
	 * pieces of code. matrix.c's GLTranslatef (`v(14)=x; v(24)=y; v(34)=z;`,
	 * matching its own "1 0 0 x / 0 1 0 y / 0 0 1 z / 0 0 0 1" comment)
	 * proves context->CombinedMatrix.v[OF_rc] is standard row-r/col-c
	 * indexing with translation in COLUMN 4. v3d_assembler.c's QPU assembly
	 * comments (`x_out = x_in M_00 + y_in M_10 + z_in M_20 + w_in M_30`,
	 * `y_out = x_in M_01 + y_in M_11 + z_in M_21 + w_in M_31`) show the
	 * shader dots the INPUT vector against a fixed OUTPUT-component's uniform
	 * group -- i.e. M_0Y..M_3Y must be ROW Y+1 of the matrix, so that M_30
	 * lands on translation-x, M_31 on translation-y and so on. Hence
	 * M_XY = a(Y+1, X+1): output row Y+1, contributing input column X+1.
	 * Note that an identity CombinedMatrix cannot distinguish this from its
	 * transpose, so it has to be read off the code rather than tested. */
	/* Both blocks are reused while every input is unchanged (s_vum). */
	if (s_vum.valid && s_vum.gen == g_v3d_cl_generation && s_vum.sb_start == sb->start &&
	    s_vum.serial == g_mglv3d_combined_serial && s_vum.fpcr == fpcr &&
	    s_vum.clip == (int)use_clip_space &&
	    s_vum.sx == d_Bits(&context->sx) && s_vum.sy == d_Bits(&context->sy) &&
	    s_vum.sz == d_Bits(&context->sz) && s_vum.az == d_Bits(&context->az) &&
	    s_vum.lit_key == lit_key &&
	    s_vum.light_serial == context->LightSerial &&
	    s_vum.light_mask == context->LightMask)
	{
		unif_vex_address = s_vum.vu;
		unif_coord_address = s_vum.cu;
	}
	/* A skinned draw has a stream of its own, one block for both shaders,
	 * claimed above (d_SkinUniforms) and never memoised: it cleared s_vum.valid
	 * with its flags, so it is tested here, on a miss, and never on a hit. */
	else if (vbo_skin)
	{
		unif_vex_address = skin_unif;
		unif_coord_address = unif_vex_address;
	}
	else
	{
	scale_p = context->sx * 2.0f;
	/* +2 for the window, whose rows the shader flips; -2 undoes the flip for a
	 * framebuffer object (context->DrawYScale). */
	scale_p_y = context->sy * context->DrawYScale;

	/* ONE claim for the block AND the tail: the stream is positional, so they must
	 * be contiguous, and a separate claim that grew state_buf would land in a new
	 * block while unif_vex_address still points at the old. Unlit claims 80. */
	vu = (v3d_my_uniforms*)v3d_cl_claim_fast(&context->device, sm, sb,
	                                          sizeof(v3d_my_uniforms)
	                                            + (lit ? (colormaterial ? D_LIT_CM_TAIL_BYTES
	                                                                    : (lit_n ? (lit_spot ? D_LIT_S_TAIL_BYTES(lit_n)
	                                                                                         : D_LIT_N_TAIL_BYTES(lit_n))
	                                                                             : D_LIT_TAIL_BYTES)) : 0),
	                                          &backend->frame);
	unif_vex_address = (ULONG)vu;   /* from the claimed pointer -- see default_attr_values_address */
	swap_float32_into(&vu->scale_p, scale_p);
	swap_float32_into(&vu->scale_p_y, scale_p_y);
	if (use_clip_space)
	{
		/* Identity -- position is already clip-space (post-transform),
		 * see this function's header comment. */
		swap_float32_into(&vu->M_00, 1.0f); swap_float32_into(&vu->M_10, 0.0f);
		swap_float32_into(&vu->M_20, 0.0f); swap_float32_into(&vu->M_30, 0.0f);
		swap_float32_into(&vu->M_01, 0.0f); swap_float32_into(&vu->M_11, 1.0f);
		swap_float32_into(&vu->M_21, 0.0f); swap_float32_into(&vu->M_31, 0.0f);
		swap_float32_into(&vu->M_02, 0.0f); swap_float32_into(&vu->M_12, 0.0f);
		swap_float32_into(&vu->M_22, 1.0f); swap_float32_into(&vu->M_32, 0.0f);
		swap_float32_into(&vu->M_03, 0.0f); swap_float32_into(&vu->M_13, 0.0f);
		swap_float32_into(&vu->M_23, 0.0f); swap_float32_into(&vu->M_33, 1.0f);
	}
	else
	{
		swap_float32_into(&vu->M_00, context->CombinedMatrix.v[OF_11]); swap_float32_into(&vu->M_10, context->CombinedMatrix.v[OF_12]);
		swap_float32_into(&vu->M_20, context->CombinedMatrix.v[OF_13]); swap_float32_into(&vu->M_30, context->CombinedMatrix.v[OF_14]);
		swap_float32_into(&vu->M_01, context->CombinedMatrix.v[OF_21]); swap_float32_into(&vu->M_11, context->CombinedMatrix.v[OF_22]);
		swap_float32_into(&vu->M_21, context->CombinedMatrix.v[OF_23]); swap_float32_into(&vu->M_31, context->CombinedMatrix.v[OF_24]);
		swap_float32_into(&vu->M_02, context->CombinedMatrix.v[OF_31]); swap_float32_into(&vu->M_12, context->CombinedMatrix.v[OF_32]);
		swap_float32_into(&vu->M_22, context->CombinedMatrix.v[OF_33]); swap_float32_into(&vu->M_32, context->CombinedMatrix.v[OF_34]);
		swap_float32_into(&vu->M_03, context->CombinedMatrix.v[OF_41]); swap_float32_into(&vu->M_13, context->CombinedMatrix.v[OF_42]);
		swap_float32_into(&vu->M_23, context->CombinedMatrix.v[OF_43]); swap_float32_into(&vu->M_33, context->CombinedMatrix.v[OF_44]);
	}

	/* glDepthRange. GLDepthRange (viewport.c) computes sz = (f-n)/2 and
	 * az = (n+f)/2; the six render-pass vertex shaders read the pair from
	 * here. The default range (0,1) gives exactly 0.5/0.5, and
	 * GLDepthRange(0.0, 1.0) runs at context init (context.c), so these are
	 * never the MEMF_CLEAR zeroes.
	 *
	 * The COORDINATE shader deliberately does not read these: per MESA's own
	 * convention its `is_coord` outputs are the RAW clip position for the
	 * binning pass, never a viewport-scaled zs (see v3d_assembler.c). *cu =
	 * *vu below copies them anyway, harmlessly -- the coordinate shader stops
	 * reading after the 16th matrix value. */
	swap_float32_into(&vu->z_scale, context->sz);
	swap_float32_into(&vu->z_offset, context->az);

	/* The lit tail, 35 floats in the order the shader reads them. The two z reads
	 * above must stay the LAST before it or the tail's first word arrives as
	 * z_scale.
	 *
	 * LIGHTING IS IN EYE SPACE. Object space is exact only where the modelview's
	 * 3x3 is orthogonal times a uniform scale: the unnormalised dot is fine
	 * either way, dot((M^-1)^T n, d) being dot(n, M^-1 d), but the divisor is
	 * |n| where GL wants |(M^-1)^T n|, and the half-vector comes out as
	 * normalize(L_obj + V_obj), which is not normalize(L + V) carried backwards.
	 * The divergence runs to 62 grey levels of 255.
	 *
	 * So the shader gets the modelview and the normal matrix and does the work
	 * per vertex. Two 4x4 matrices in the tail fit: the plain lit shaders are
	 * 170 and 175 instructions long. */
	if (lit)
	{
		FLOAT*  tail = (FLOAT*)(vu + 1);
		GLfloat inv[16];
		GLfloat it[9];
		GLfloat lx, ly, lz, lw;
		int     li = 0;
		int     k;

		/* First enabled light. The tail is compacted, so whichever light is on
		 * lands in slot 0 -- the demo uses GL_LIGHT1 and never GL_LIGHT0. */
		for (k = 0; k < MGL_MAX_LIGHTS; k++)
		{
			if (context->LightMask & (1U << k)) { li = k; break; }
		}

		/* The normal matrix: the 3x3 INVERSE-TRANSPOSE, so inv's upper 3x3 read
		 * by COLUMNS. m_Invert4 is needed for this. */
		if (m_Invert4(CurrentMV->v, inv))
		{
			const MGLLight* L = &context->Light[li];

			/* The light is ALREADY in eye space: light.c transforms GL_POSITION by
			 * the modelview in force when it is specified, which is GL's rule, so
			 * it is taken as given. */
			lx = L->Position[0];
			ly = L->Position[1];
			lz = L->Position[2];
			lw = L->Position[3];

			#define b(x) (inv[OF_##x])
			it[0] = b(11); it[1] = b(21); it[2] = b(31);
			it[3] = b(12); it[4] = b(22); it[5] = b(32);
			it[6] = b(13); it[7] = b(23); it[8] = b(33);
			#undef b

			if (lw == 0.0f)
			{
				/* DIRECTIONAL. The shader has no branch -- the text assembler
				 * rejects them -- and it always computes L = L_obj - P_obj, which
				 * is only right for a point light. So a direction is passed as a
				 * point very far along it: L = dir*K - P normalises back to dir,
				 * and the shader needs no extra instruction on a variant that is
				 * already exactly full.
				 *
				 * The error is bounded and below the output precision: the angle
				 * error is |P|/K, so at K = 1e8 a vertex a thousand units from the
				 * origin is off by 1e-5, against the 1/255 that eight bits can
				 * show. |L|^2 reaches 1e16, far inside float range. */
				const GLfloat K = 100000000.0f;
				lx *= K; ly *= K; lz *= K;
			}
			else if (lw != 1.0f)
			{
				GLfloat r = 1.0f / lw;
				lx *= r; ly *= r; lz *= r;
			}
		}
		else
		{
			/* Singular modelview: -z and an identity normal matrix rather than
			 * infinities in the tail. */
			int q;
			lx = 0.0f; ly = 0.0f; lz = 1.0f; lw = 0.0f;
			for (q = 0; q < 9; q++)
				it[q] = (q % 4 == 0) ? 1.0f : 0.0f;
		}

		/* Modelview rows 1..3, for P_eye. The fourth row is not read: the
		 * shader needs only xyz of the eye position. */
		#define a(x) (CurrentMV->v[OF_##x])
		swap_float32_into(&tail[0],  a(11)); swap_float32_into(&tail[1],  a(12));
		swap_float32_into(&tail[2],  a(13)); swap_float32_into(&tail[3],  a(14));
		swap_float32_into(&tail[4],  a(21)); swap_float32_into(&tail[5],  a(22));
		swap_float32_into(&tail[6],  a(23)); swap_float32_into(&tail[7],  a(24));
		swap_float32_into(&tail[8],  a(31)); swap_float32_into(&tail[9],  a(32));
		swap_float32_into(&tail[10], a(33)); swap_float32_into(&tail[11], a(34));
		#undef a
		/* The back pass of a two-sided draw: normals flipped (see
		 * gl_EmitPrimitiveV3DEx). */
		if (context->LitBackPass)
			for (k = 0; k < 9; k++)
				it[k] = -it[k];
		for (k = 0; k < 9; k++)
			swap_float32_into(&tail[12 + k], it[k]);
		if (lit_n)
		{
			/* THE MULTI-LIGHT TAIL, after the same 21 words: shininess, the
			 * base colour (emission + the global ambient on the material; each
			 * light's ambient goes with that light, attenuated) and alpha, then
			 * every enabled light in light order, the remaining slots padded:
			 * 15 words a light, 20 for the spot twins. */
			int slot = 0;
			int per = lit_spot ? 20 : 15;

			swap_float32_into(&tail[21], context->Material.Shininess);
			for (k = 0; k < 3; k++)
				swap_float32_into(&tail[22 + k], context->Material.Emission[k]
				                                 + context->LightModelAmbient[k] * context->Material.Ambient[k]);
			swap_float32_into(&tail[25], context->Material.Diffuse[3]);
			for (k = 0; k < MGL_MAX_LIGHTS && slot < lit_n; k++)
			{
				if (context->LightMask & (1U << k))
					d_LitTailLight(context, &tail[26 + per * slot++], &context->Light[k], k, lit_spot);
			}
			while (slot < lit_n)
				d_LitTailLight(context, &tail[26 + per * slot++], NULL, 0, lit_spot);
		}
		else
		{
		swap_float32_into(&tail[21], lx);
		swap_float32_into(&tail[22], ly);
		swap_float32_into(&tail[23], lz);
		/* Shininess raw, not folded: the shader raises (N.H) to it via
		 * exp2(s * log2(N.H)), so any value in GL's [0,128] works. */
		swap_float32_into(&tail[24], context->Material.Shininess);
		swap_float32_into(&tail[25], context->LitDiffuse[li][0]);
		swap_float32_into(&tail[26], context->LitDiffuse[li][1]);
		swap_float32_into(&tail[27], context->LitDiffuse[li][2]);
		swap_float32_into(&tail[28], context->LitSpecular[li][0]);
		swap_float32_into(&tail[29], context->LitSpecular[li][1]);
		swap_float32_into(&tail[30], context->LitSpecular[li][2]);
		swap_float32_into(&tail[31], context->LitBase[0]);
		swap_float32_into(&tail[32], context->LitBase[1]);
		swap_float32_into(&tail[33], context->LitBase[2]);
		swap_float32_into(&tail[34], context->LitBase[3]);

		/* GL_COLOR_MATERIAL's K1 half. Zero for every term the vertex colour
		 * does not replace, so a shader reading these on a draw whose mode
		 * tracks nothing computes exactly what the plain tail gives. */
		if (colormaterial)
		{
			/* GROUPED BY CHANNEL, three words each -- base, diffuse,
			 * specular -- which is what the shaders read: one scratch
			 * register carries k = base + diffuse*N.L + specular*spec per
			 * channel. Grouped by COMPONENT, BaseC_g would sit where the
			 * shader reads DiffC_r. */
			swap_float32_into(&tail[35], context->LitBaseC[0]);
			swap_float32_into(&tail[36], context->LitDiffuseC[li][0]);
			swap_float32_into(&tail[37], context->LitSpecularC[li][0]);
			swap_float32_into(&tail[38], context->LitBaseC[1]);
			swap_float32_into(&tail[39], context->LitDiffuseC[li][1]);
			swap_float32_into(&tail[40], context->LitSpecularC[li][1]);
			swap_float32_into(&tail[41], context->LitBaseC[2]);
			swap_float32_into(&tail[42], context->LitDiffuseC[li][2]);
			swap_float32_into(&tail[43], context->LitSpecularC[li][2]);
			swap_float32_into(&tail[44], context->LitBaseC[3]);
		}
		}
	}

	cu = (v3d_my_uniforms*)v3d_cl_claim_fast(&context->device, sm, sb, sizeof(v3d_my_uniforms), &backend->frame);
	unif_coord_address = (ULONG)cu;   /* from the claimed pointer -- see default_attr_values_address */
	*cu = *vu;

	/* Kept only when neither claim grew state_buf: a grown sequence drops
	 * the frame below. */
	if (sb->capacity == unif_frag_pre_capacity)
	{
		s_vum.vu       = unif_vex_address;
		s_vum.cu       = unif_coord_address;
		s_vum.serial   = g_mglv3d_combined_serial;
		s_vum.lit_key      = lit_key;
		s_vum.light_serial = context->LightSerial;
		s_vum.light_mask   = context->LightMask;
		s_vum.fpcr     = fpcr;
		s_vum.clip     = (int)use_clip_space;
		s_vum.sx       = d_Bits(&context->sx);
		s_vum.sy       = d_Bits(&context->sy);
		s_vum.sz       = d_Bits(&context->sz);
		s_vum.az       = d_Bits(&context->az);
		s_vum.gen      = g_v3d_cl_generation;
		s_vum.sb_start = sb->start;
		s_vum.valid    = 1;
	}
	}

	/* GL_SEPARATE_SPECULAR_COLOR. Only a textured draw can tell: untextured,
	 * the sum of the two clamped colours is what the single colour gives,
	 * every term being non-negative. One shape has the pair -- lit by the
	 * one-light shader (lit_n 0: several lights, a spot, attenuation or a
	 * local viewer take the multi-light shaders, d_LitTier), textured with GL_MODULATE, no colour material, multitexture,
	 * real w, fog, alpha test or smooth point. Any other lit textured draw
	 * keeps the single colour, the specular modulated by the texel. Decided
	 * inside one lit test, which also gives its shape bit (in rare_bits) and
	 * its flat-shade varyings (sep_flat), so an unlit draw reads neither. */
	sepspec = GL_FALSE;
	if (lit)
	{
		sepspec = (lit_n == 0 && textured && context->LightModelSeparateSpecular &&
		           context->TexEnv[0] == GL_MODULATE && !colormaterial && !multitextured &&
		           !needs_real_w && !fog && !lit_alphatest && !smooth_point &&
		           !env_add && !env_blend && !env_decal) ? GL_TRUE : GL_FALSE;
		if (sepspec)
		{
			rare_bits |= D_SR_SEPSPEC;
			sep_flat = 0x1C0UL;     /* the secondary colour's three varyings */
		}
	}

	/* Which vertex and fragment shader this draw binds. The shapes are
	 * checked combined-first, since `combined` implies both `smooth` and
	 * `textured`; the varying count that goes with each shape is in
	 * d_BuildShaderRecord. The COORDINATE shader code address is untouched by
	 * any of this except needs_real_w -- the coordinate stage is
	 * position-only and generic across every variant, so no smooth/textured/
	 * multitexture variant needs one of its own (see d_BuildShaderRecord's
	 * own comment at coordinate_shader_code_address).
	 *
	 * vertex_shader_input_vpm_segment_size is 2 for `combined` and its
	 * `smooth_alphatest` refinement, 1 for everything else -- see
	 * v3d_assembler.c's own comment on g_vertex_shader_smooth_textured_
	 * assembly: that shader's 9-word input exceeds one 8-word VPM sector, so
	 * the "1" that fits every input of 8 words or fewer is not enough for
	 * it. It is the one field in the whole shader-variant
	 * matrix sized to exactly what the formula requires rather than
	 * comfortably above it.
	 *
	 * alphatest and fog reuse VERTEX_TEXTURED (offset 0) unchanged, the same
	 * as textured/flat -- neither needs a colour varying -- and take their
	 * own fragment slots (8192/9216 = untextured fog/alphatest, 10240/11264 =
	 * textured fog/alphatest). multitextured DOES need its own vertex shader
	 * (4 texcoord varyings, VERTEX_MULTITEXTURE at 12288) and is checked
	 * ahead of alphatest/fog in frag_code_offset (FRAGMENT_MULTITEXTURE at
	 * 13312).
	 *
	 * clipspace_combined/clipspace_multitextured are checked AHEAD of
	 * combined/multitextured (each implies its own non-clipspace counterpart,
	 * the same way combined implies smooth+textured): they route to the
	 * real-w vertex shader, +16384 or +17408, instead of the normal combined
	 * (+6144) or multitexture (+12288) one. frag_code_offset is UNCHANGED in
	 * both cases -- a fragment shader only consumes already-interpolated
	 * varyings and is agnostic to how position was computed upstream.
	 *
	 * Both ternaries below must check `!multitextured` alongside raw
	 * `smooth`, for the same reason `combined` excludes it by construction:
	 * without that term a smooth multitextured draw selects the smooth-only
	 * vertex/fragment pair (4096/5120) instead of the multitexture pair
	 * (12288/13312), feeding multitextured attribute data to a shader
	 * compiled for smooth's completely different varying semantics. */
	/* LIT ARM FIRST. It is safe there precisely because the lit predicate above
	 * excludes every shape the arms below claim -- clip space, real w and
	 * multitexture among them -- so putting it first perturbs no existing arm
	 * while guaranteeing a lit draw cannot be swallowed by one. */
	/* A lit real-w draw is necessarily textured, so this arm needs no
	 * textured test -- see the lit predicate above for why. */
	/* COLOUR MATERIAL FIRST INSIDE THE LIT ARM: it is a twin of each shape
	 * below, not a shape of its own, so it has to be tested before the shape
	 * it twins. 87..90 are the colour-material versions of 64, 65, 84 and 85,
	 * in that order. */
	vex_code_offset = lit ? (colormaterial
	                           ? (multitextured ? 90 :
	                              (needs_real_w ? 89 : (textured ? 88 : 87)))
	                           : (multitextured ? (lit_n ? (lit_local ? V3D_SHADER_VARIANT_VERTEX_LIT_MULTITEXTURE_LOCAL_N2
	                                                                  : V3D_SHADER_VARIANT_VERTEX_LIT_MULTITEXTURE_SPOT_N2) + lit_ofs
	                                                     : 85) :
	                              (needs_real_w ? (lit_n ? (lit_local ? V3D_SHADER_VARIANT_VERTEX_LIT_REALW_LOCAL_N2
	                                                                  : V3D_SHADER_VARIANT_VERTEX_LIT_REALW_SPOT_N2) + lit_ofs
	                                                     : 84) :
	                               (lit_n ? ((lit_local ? (textured ? V3D_SHADER_VARIANT_VERTEX_LIT_TEXTURED_LOCAL_N2 : V3D_SHADER_VARIANT_VERTEX_LIT_LOCAL_N2)
	                                          : lit_spot ? (textured ? V3D_SHADER_VARIANT_VERTEX_LIT_TEXTURED_SPOT_N2 : V3D_SHADER_VARIANT_VERTEX_LIT_SPOT_N2)
	                                                     : (textured ? V3D_SHADER_VARIANT_VERTEX_LIT_TEXTURED_N2 : V3D_SHADER_VARIANT_VERTEX_LIT_N2))
	                                         + lit_ofs)
	                                      : (textured ? (sepspec ? V3D_SLOT(V3D_SHADER_VARIANT_VERTEX_LIT_TEXTURED_SEPSPEC) : 65) : 64))))) :
	                  ((clipspace_combined || real_w_combined) ? 14 :
	                   (clipspace_multitextured ? 15 :
	                   ((combined || smooth_alphatest) ? (vbo_skin ? d_SKIN_SLOT(textured) : 5) :
	                    ((smooth && !multitextured) ? (vbo_skin ? d_SKIN_SLOT(textured) : 3) :
	                    (multitextured ? (mt_colour ? V3D_SLOT(V3D_SHADER_VARIANT_VERTEX_MULTITEXTURE_COLOUR) : 11) : 0)))));
	/* A skinned draw is unlit and smooth, so the chain reaches slot 5 or 3, and
	 * those two arms give it their skinned twins (d_SKIN_SLOT): no other draw
	 * tests vbo_skin here. */
	/* THE BYTESWAP PAIR IS TESTED ON THE CHAIN'S ANSWER, NOT ALONGSIDE IT.
	 * Slot 95 swaps exactly the five inputs slot 0 reads, so it may only
	 * replace slot 0 -- asking the chain first is what guarantees that,
	 * where a predicate of its own would have to restate every term above
	 * and would swallow a shape the moment one of them changed. */
	beswap = direct && (g_mglv3d_beswap != 0) && (vex_code_offset == 0);
	if (beswap)
		vex_code_offset = 95;
	/* multitextured's own frag_code_offset is a 4-way dispatch on multitex_env,
	 * which selects the combine mode (MODULATE, DECAL, REPLACE, ADD). */
	/* SMOOTH FOG ARMS FIRST. smooth_alphatest and combined are the first two
	 * shape arms of the chain below, so a fogged smooth draw would be
	 * swallowed by them and lose its fog. Both of those require textured, so
	 * the third arm safely catches the untextured smooth remainder. */
	/* Smooth points first: their predicate already excludes fog, alpha test
	 * and multitexture, so each maps onto exactly one base shape below --
	 * combined (7168), the smooth untextured arm (5120), the textured
	 * terminal arm (shader 32) or the untextured one (shader 2) -- and takes that
	 * shape's disc shader instead. */
	/* LIT ARM FIRST here too, and it maps onto the EXISTING smooth fragment
	 * shaders rather than needing lit ones: a fragment shader only consumes
	 * already-interpolated varyings and cannot tell how the colour on them was
	 * produced. Textured takes the combined pair's fragment half (shader 6,
	 * GL_MODULATE = texel x lit colour, which is exactly GL's lit-textured
	 * semantics); untextured takes the smooth one (shader 4).
	 *
	 * AND THE SMOOTH-FOG ONE (shader 52) WHEN UNTEXTURED AND FOGGED, which is
	 * the whole of lit+fog: fog is entirely fragment-side -- its factor comes
	 * from rf0, the fragment's own interpolated w, and its uniforms ride the
	 * FRAGMENT stream while the lit tail extends only the vertex block. So the
	 * two compose with no new shader, exactly as the paragraph above says. The
	 * untextured branch writes its four fixed-colour words whatever `lit` is,
	 * which matters because that shader's ldunifrf sequence consumes them
	 * before reaching the fog values.
	 *
	 * NOT keyed on `smooth`, for the same reason the varying count above is not
	 * -- see d_BuildShaderRecord.
	 *
	 * AND ITS ALPHA TEST COMES FIRST WITHIN THE LIT ARM, because the shape
	 * arms below pick flat families off `smooth`, which a lit draw must never
	 * take. lit_alphatest_code_offset has already made the textured/untextured
	 * and fog choices, so there is nothing left to decide here.
	 *
	 * The untextured smooth alphatest arm sits ahead of every fog arm for the
	 * usual reason: its own offset already encodes fog, and the catch-all
	 * fogged-smooth-untextured arm further down would otherwise swallow it and
	 * drop the alpha test. The plain smooth arm below would swallow the
	 * unfogged one the same way. */
	/* SMOOTH POINTS FIRST INSIDE THE LIT ARM, and on the SMOOTH disc shaders
	 * (69/67) whatever the shade model, for the same reason this arm ignores
	 * `smooth` throughout: a lit draw's colour arrives as a varying. Those two
	 * read one uniform, the point size, and consume the TLB config -- the whole
	 * of what the smooth_point block writes. The flat discs 68/66 would read
	 * four colour words that a lit draw does not write. smooth_point's own
	 * predicate excludes fog and alpha test, so this arm competes with
	 * nothing below it. */
	/* MULTITEXTURE FIRST INSIDE THE LIT ARM. A multitextured draw is also
	 * `textured`, and lit_alphatest does not exclude it, so without this the
	 * arms below would hand it a single-texture shader. Under the alpha test
	 * with GL_GREATER it takes the colour alpha-test shader (its varyings and
	 * uniforms are the ones that shader reads); the other compare functions
	 * draw untested, as for an unlit multitextured draw. */
	/* THE ENVIRONMENT ARM, ahead of everything: 93/94 for a combined draw and
	 * 91/92 for the flat one. False for every draw in every game, so the chain
	 * below is reached through a single comparison. */
	frag_code_offset = (env_add || env_blend || env_decal)
	                   ? (combined ? (env_add ? 93 : (env_decal ? V3D_SLOT(V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_ENVDECAL) : 94))
	                               : (env_add ? 91 : (env_decal ? V3D_SLOT(V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_COLORMOD_ENVDECAL) : 92))) :
	                   lit ? (multitextured ? ((lit_alphatest && context->backend.alpha_func == V3D_ALPHAFUNC_GREATER)
	                                           ? V3D_SLOT(V3D_SHADER_VARIANT_FRAGMENT_MULTITEXTURE_COLOUR_ALPHATEST_GREATER) : 86) :
	                          smooth_point ? (textured ? 69 : 67) :
	                          lit_alphatest ? lit_alphatest_code_offset :
	                          (textured ? (fog ? 53 : (sepspec ? V3D_SLOT(V3D_SHADER_VARIANT_FRAGMENT_TEXTURED_SMOOTH_SEPSPEC) : 6)) : (fog ? 52 : 4))) :
	                   smooth_point ? (textured ? (smooth ? 69 : 68) : (smooth ? 67 : 66)) :
	                    smooth_untex_alphatest ? smooth_untex_alphatest_code_offset :
	                    (fog && smooth_alphatest) ? smooth_fog_alphatest_code_offset :
	                    ((fog && combined) ? 53 :
	                    /* LAST of the fog arms, deliberately. This is the catch-all
	                     * for fogged smooth draws, and it shadows anything placed
	                     * below it, so keeping it last is structural rather than
	                     * another exclusion list to forget. */
	                    ((fog && smooth && !multitextured && !textured) ? 52 :
	                    (smooth_alphatest ? smooth_alphatest_code_offset :
	                    (combined ? 6 :
	                    ((smooth && !multitextured) ? 4 :
	                    /* Multitexture fog arm ahead of the plain multitexture
	                     * arm, for the same reason the smooth fog arms lead the
	                     * chain: otherwise the arm below swallows the draw and
	                     * the fog is silently dropped. Only the non-blending env
	                     * modes reach it. */
	                    ((fog && multitextured) ?
	                        (multitex_env == 1 ? 62 : (multitex_env == 2 ? 63 : (multitex_env == 3 ? V3D_SLOT(V3D_SHADER_VARIANT_FRAGMENT_MULTITEXTURE_ADD_FOG) : 61))) :
	                    /* Inside it, an unlit multitextured draw with its
	                     * vertex colour (mt_bits): the lit pair's fragment half
	                     * reads the colour as varyings, and its GL_GREATER twin
	                     * tests the alpha. A draw that is not multitextured
	                     * never reads mt_bits. */
	                    (multitextured ?
	                        (mt_bits ?
	                            ((mt_bits & D_SR_MTALPHATEST)
	                                ? ((mt_bits & D_SR_MTCOLOUR) ? V3D_SLOT(V3D_SHADER_VARIANT_FRAGMENT_MULTITEXTURE_COLOUR_ALPHATEST_GREATER)
	                                                             : V3D_SLOT(V3D_SHADER_VARIANT_FRAGMENT_MULTITEXTURE_ALPHATEST_GREATER))
	                                : 86) :
	                        (multitex_env == 1 ? 16 : (multitex_env == 2 ? 17 : (multitex_env == 3 ? V3D_SLOT(V3D_SHADER_VARIANT_FRAGMENT_MULTITEXTURE_ADD) : 12)))) :
	                    /* Combined arm FIRST: it must be tested ahead of both
	                     * single-feature arms, or the `alphatest` arm below would
	                     * swallow the case and drop the fog. fog_alphatest_code_offset
	                     * is only meaningful when both are set, which is the guard
	                     * here. */
	                    ((fog && alphatest) ? fog_alphatest_code_offset :
	                    (alphatest ? alphatest_code_offset :
	                    (fog ? (textured ? 9 : 7) :
	                    /* The terminal case is "textured, flat-shaded,
	                     * nothing else active". It dispatches to
	                     * FRAGMENT_TEXTURED_COLORMOD, which multiplies the
	                     * texture sample by a per-draw uniform colour rather
	                     * than emitting the texel unmodulated -- see the
	                     * four-word colour feed written for it in the
	                     * textured uniform block above. */
	                    (textured ? 20 : 2)))))))))));


	/* The record and its attribute records in ONE claim: a copy of the
	 * shape's template (s_srec_tpl, rebuilt by d_BuildShaderRecord when the
	 * shape changes) with this draw's addresses patched in. The attribute
	 * records land directly after the record, where their own claims put
	 * them. */
	{
		ULONG shape = (combined         ? D_SR_COMBINED         : 0) |
		              (smooth_alphatest ? D_SR_SMOOTH_ALPHATEST : 0) |
		              (smooth           ? D_SR_SMOOTH           : 0) |
		              (multitextured    ? D_SR_MULTITEXTURED    : 0) |
		              (textured         ? D_SR_TEXTURED         : 0) |
		              (alphatest        ? D_SR_ALPHATEST        : 0) |
		              (smooth_point     ? D_SR_SMOOTH_POINT     : 0) |
		              (needs_real_w     ? D_SR_NEEDS_REAL_W     : 0) |
		              (lit              ? D_SR_LIT              : 0) |
		              (colormaterial    ? D_SR_COLORMATERIAL    : 0) |
		              ((smooth_untex_alphatest || (lit_alphatest && (!multitextured ||
		                 context->backend.alpha_func == V3D_ALPHAFUNC_GREATER))) ?
		                                  D_SR_SMOOTH_SHAPE_ALPHATEST : 0) |
		              (direct_rec       ? D_SR_DIRECT           : 0) |
		              rare_bits |
		              (beswap           ? D_SR_BESWAP           : 0) |
		              mt_bits;
		/* A lit TEXTURED draw is the third three-record shape, alongside combined
		 * and smooth_alphatest: position, s/t, normal. Lit untextured has two,
		 * position and normal, which is the same count as the default arm.
		 *
		 * GL_COLOR_MATERIAL adds one to whichever it is -- a third record for a
		 * lit untextured draw, a FOURTH for a lit textured one, which is the only
		 * shape in the driver that has four. This expression is repeated by the
		 * rec[] patch below and by d_glShaderState's argument, and all three must
		 * agree. mt_colour's third record is added, not tested: it excludes the
		 * other terms (it is unlit and multitextured, combined and
		 * smooth_alphatest are not). */
		ULONG nrec   = direct_rec
		             ? (ULONG)(2 + ((textured && smooth) ? 1 : 0) + skin_recs)
		             : (ULONG)(2
		                + ((combined || smooth_alphatest || (lit && textured)
		                    || (lit && colormaterial)) ? 1 : 0)
		                + (ULONG)mt_colour
		                + ((lit && textured && colormaterial) ? 1 : 0));
		ULONG nwords = (sizeof(v3d_gl_shader_state_record) +
		                nrec * sizeof(v3d_gl_shader_state_attribute_record)) / 4;
		ULONG* rec;
		ULONG w;

#ifndef MGLV3D_NO_FRAME_CENSUS
		/* WHICH shader each game actually runs, not only the one the hot-shader
		 * counters show. One increment a draw. */
		if (frag_code_offset < 128)
			g_mglv3d_frag_shader_draws[frag_code_offset]++;
#endif

		if (!(s_srec.valid && s_srec.gen == g_v3d_cl_generation && s_srec.sb_start == sb->start &&
		      s_srec.code_base == backend->shader_code_mem.hostptr &&
		      s_srec.frag_code_offset == frag_code_offset && s_srec.vex_code_offset == vex_code_offset &&
		      s_srec.shape == shape))
		{
			for (w = 0; w < D_SR_MAXWORDS; w++)
				s_srec_tpl[w] = 0;
			d_BuildShaderRecord(backend, (v3d_u8*)s_srec_tpl, shape, frag_code_offset, vex_code_offset,
			                    0, 0, 0, 0, NULL, NULL, NULL, NULL);
			s_srec.gen              = g_v3d_cl_generation;
			s_srec.sb_start         = sb->start;
			s_srec.code_base        = backend->shader_code_mem.hostptr;
			s_srec.frag_code_offset = frag_code_offset;
			s_srec.vex_code_offset  = vex_code_offset;
			s_srec.shape            = shape;
			s_srec.valid            = 1;
		}

		d_AlignBuffer(backend, 32);
		shader = (v3d_gl_shader_state_record*)v3d_cl_claim_fast(&context->device, sm, sb, nwords * 4, &backend->frame);
		staterecordAddress = (ULONG)shader;   /* from the claimed pointer; a grown block starts 64-aligned, so >>5 still holds */

		rec = (ULONG*)shader;
		for (w = 0; w < nwords; w++)
			rec[w] = s_srec_tpl[w];
		rec[2]  = LE32(default_attr_values_address);
		rec[4]  = LE32(unif_frag_address);
		rec[6]  = LE32(unif_vex_address);
		rec[8]  = LE32(unif_coord_address);
		rec[9]  = LE32((ULONG)posbuf);
		rec[13] = LE32((ULONG)texbuf);
		if (nwords > 17)
			rec[17] = LE32((ULONG)texbuf2);
		/* The fourth record's address. Only lit + textured + colour material
		 * reaches four records; a lit UNTEXTURED colour-material draw carries
		 * the colour in texbuf2 and is patched by the line above. */
		if (nwords > 21)
			rec[21] = LE32((ULONG)colbuf);
		/* Buffer objects: the program's strides. Each attribute record is
		 * four words from rec[9] (address, flags, stride, maximum index). The
		 * third is a lit textured draw's normal or a lit untextured one's
		 * tracked colour; only a lit textured colour-material draw has a
		 * fourth, its colour. (Never a direct draw: that one is
		 * set up by DRAW_DIRECT, this one by d_DrawArraysVBO.) One test for a
		 * draw without buffers. */
		if (s_vbo)
		{
			if (vbo_rec)
			{
				/* The direct records' order: position, s,t or the colour, the
				 * colour of a textured smooth draw. */
				ULONG cstride = const_color ? 0UL : s_vbo->col_stride;

				rec[11] = LE32(s_vbo->pos_stride);
				rec[12] = LE32(s_vbo->max_index);
				rec[15] = LE32(textured ? s_vbo->tex_stride : cstride);
				rec[16] = LE32(s_vbo->max_index);
				if (textured && smooth)
				{
					rec[19] = LE32(cstride);
					rec[20] = LE32(s_vbo->max_index);
				}
			}
			else
			{
				rec[11] = LE32(s_vbo->pos_stride);
				rec[12] = LE32(s_vbo->max_index);
				rec[15] = LE32(textured ? s_vbo->tex_stride : (lit ? s_vbo->norm_stride : 0));
				rec[16] = LE32(s_vbo->max_index);
				if (nwords > 17)
				{
					/* The third record: a lit untextured draw's tracked colour, else
					 * the normal of a lit textured one. */
					rec[19] = LE32((vbo_cm && !textured) ? s_vbo->col_stride : s_vbo->norm_stride);
					rec[20] = LE32(s_vbo->max_index);
				}
				if (nwords > 21)
				{
					rec[23] = LE32(s_vbo->col_stride);
					rec[24] = LE32(s_vbo->max_index);
				}
			}
			/* A skinned draw's weights and palette indices: the two records after
			 * the others (D_SR_SKIN). */
			if (vbo_skin)
			{
				ULONG wr = 9 + 4 * (textured ? 3 : 2);

				rec[wr]     = LE32((ULONG)s_vbo->wgt);
				rec[wr + 2] = LE32(s_vbo->wgt_stride);
				rec[wr + 3] = LE32(s_vbo->max_index);
				rec[wr + 4] = LE32(s_vbo->mix ? (ULONG)s_vbo->mix : skin_mix);
				rec[wr + 6] = LE32(s_vbo->mix ? s_vbo->mix_stride : 0UL);
				rec[wr + 7] = LE32(s_vbo->max_index);
			}
		}
		/* EVERY DIRECT RECORD'S STRIDE, which the template cannot carry: these are
		 * the app's array strides, per draw, while the template is keyed on
		 * shape alone. Word 3 of a record is its stride -- attr0 at rec[11],
		 * attr1 at rec[15], attr2 at rec[19] -- and the addresses went in above
		 * with the rest. */
		if (direct)
		{
			const MGLAPointer* ap = &context->ArrayPointer;

			ULONG cstride = const_color ? 0UL : (ULONG)ap->colorstride;

			rec[11] = LE32((ULONG)ap->vertexstride);
			if (!textured)
				rec[15] = LE32(cstride);
			else
				rec[15] = LE32((ULONG)ap->texcoordstride);
			if (textured && smooth)
				rec[19] = LE32(cstride);
		}

	}

	/* SetBuffer, inline: it is this same store. */
	backend->current_buf = &backend->binning_buf[backend->build_slot];
	/* The per-pass residue (gl_EnsureDrawState) goes out after the first
	 * draw's blend group, below. The viewport group -- the real per-draw
	 * glViewport -- is emitted by gl_EmitCullBlendState. */

	/* glScissor, modelled on MESA's v3dx_emit.c:228-291. The rectangle is
	 * computed for every draw, not only a scissored one, and the ClipWindow
	 * packet is re-emitted whenever it changes.
	 *
	 * MESA intersects viewport with scissor and clamps to the drawable,
	 * because the binner uses this rectangle to decide where to put things --
	 * an out-of-range rect is not merely a wrong picture. It also leaves the
	 * extent at zero for an empty rect rather than letting it go negative.
	 * All three are reproduced here.
	 *
	 * The viewport half is always applied, scissor or no scissor, which is
	 * MESA's own reasoning: "always clip the rendering to the viewport, since
	 * the hardware does guardband clipping, meaning primitives would rasterize
	 * outside of the view volume".
	 *
	 * GLViewport's ax/ay are CENTRES and sx/sy are HALF-extents, and ay is
	 * already top-origin (it computes screenHeight - y - h/2 from GL's
	 * bottom-origin y), so the viewport rect needs no conversion to sit in the
	 * same space as the scissor and as ClipWindow. fabs on the half-extents
	 * mirrors MESA's fabsf(vpscale), which guards a negative/flipped scale. */
	{
		UWORD dl, db, dw, dh;
		UWORD vp_sx, vp_sy, vp_ax, vp_ay;

		/* The rectangle and gl_EmitCullBlendState's viewport UWORDs are
		 * memoized on their raw inputs and FPCR (s_rectm). */
		if (s_rectm.valid && s_rectm.gen == g_v3d_cl_generation && s_rectm.sb_start == sb->start &&
		    s_rectm.fpcr == fpcr &&
		    s_rectm.sx == d_Bits(&context->sx) && s_rectm.sy == d_Bits(&context->sy) &&
		    s_rectm.ax == d_Bits(&context->ax) && s_rectm.ay == d_Bits(&context->ay) &&
		    s_rectm.sc_en == backend->scissor_enable &&
		    s_rectm.sc_x == backend->scissor_x && s_rectm.sc_y == backend->scissor_y &&
		    s_rectm.sc_w == backend->scissor_w && s_rectm.sc_h == backend->scissor_h &&
		    s_rectm.width == context->DrawWidth && s_rectm.height == context->DrawHeight)
		{
			dl = s_rectm.cw_l;
			db = s_rectm.cw_b;
			dw = s_rectm.cw_w;
			dh = s_rectm.cw_h;
			vp_sx = s_rectm.vp_sx;
			vp_sy = s_rectm.vp_sy;
			vp_ax = s_rectm.vp_ax;
			vp_ay = s_rectm.vp_ay;
		}
		else
		{
		UWORD r[8];

		d_ClipRectCompute(context, r);
		dl    = r[0];
		db    = r[1];
		dw    = r[2];
		dh    = r[3];
		vp_sx = r[4];
		vp_sy = r[5];
		vp_ax = r[6];
		vp_ay = r[7];

		s_rectm.cw_l     = dl;
		s_rectm.cw_b     = db;
		s_rectm.cw_w     = dw;
		s_rectm.cw_h     = dh;
		s_rectm.vp_sx    = vp_sx;
		s_rectm.vp_sy    = vp_sy;
		s_rectm.vp_ax    = vp_ax;
		s_rectm.vp_ay    = vp_ay;
		s_rectm.sx       = d_Bits(&context->sx);
		s_rectm.sy       = d_Bits(&context->sy);
		s_rectm.ax       = d_Bits(&context->ax);
		s_rectm.ay       = d_Bits(&context->ay);
		s_rectm.sc_en    = backend->scissor_enable;
		s_rectm.sc_x     = backend->scissor_x;
		s_rectm.sc_y     = backend->scissor_y;
		s_rectm.sc_w     = backend->scissor_w;
		s_rectm.sc_h     = backend->scissor_h;
		s_rectm.width    = (v3d_u16)context->DrawWidth;
		s_rectm.height   = (v3d_u16)context->DrawHeight;
		s_rectm.fpcr     = fpcr;
		s_rectm.gen      = g_v3d_cl_generation;
		s_rectm.sb_start = sb->start;
		s_rectm.valid    = 1;
		}

		/* MESA re-emits CLIP_WINDOW on SCISSOR|VIEWPORT|RASTERIZER_SCISSOR
		 * dirty, i.e. when the rectangle changed (mglv3d_dedup_cache). */
		dd_sync();
		if (!s_dd.cw_valid ||
		    s_dd.cw_l != dl || s_dd.cw_b != db || s_dd.cw_w != dw || s_dd.cw_h != dh)
		{
			ClipWindow(backend, dl, db, dw, dh);
			s_dd.cw_valid = 1;
			s_dd.cw_l = dl; s_dd.cw_b = db; s_dd.cw_w = dw; s_dd.cw_h = dh;
		}

		gl_EmitCullBlendState(context, smooth, multitextured, textured, multitex_env, vp_sx, vp_sy, vp_ax, vp_ay, primType);
	}
	/* `combined`, `smooth_alphatest` and a lit TEXTURED draw write THREE
	 * attribute records (posbuf, texbuf, texbuf2 -- texbuf2 being the normal in
	 * the lit case); every other shape writes exactly two (posbuf + texbuf, the
	 * latter being the normal for a lit untextured draw). d_glShaderState below
	 * must be told the right number, or the hardware never consumes the third
	 * record as part of this draw call's attribute list and the alignment of
	 * whatever follows is corrupted. See texbuf2's own allocation comment for the
	 * layout. This count and `nwords` above must always agree. */

	/* If state_buf grew anywhere between capturing unif_frag_address and
	 * here, that address is stale -- this draw's
	 * fragment_shader_uniforms_address, just embedded into `shader` above,
	 * points at the old, now-incomplete block. It feeds actual TMU
	 * texture-fetch addresses, so a garbage value there can wedge the binner
	 * rather than merely render wrong colours. Same risk class as this
	 * function's own texbuf/texbuf2 pair, which is fixed by a single atomic
	 * claim; a general fix here would need reserving this whole
	 * variable-length sequence's worst-case size upfront across every
	 * conditional branch, which is fiddly and easy to get subtly wrong.
	 * Detecting the stale condition and dropping the whole frame instead
	 * matches gl_FramePresent's own CL-buffer-overflow guard, and a dropped
	 * frame reads as a hitch rather than as broken geometry. This draw's own
	 * commit (glShaderState/VertexArrayPrims below) is skipped too: there is
	 * no reason to reference a state record built with a known-stale uniform
	 * address, even though the frame will not be submitted either way. */
	if (sb->capacity != unif_frag_pre_capacity)
	{
		E_FEW(("gl_EmitPrimitiveV3D: state_buf grew mid-sequence building this draw's fragment uniforms (unif_frag_address now stale) -- marking frame corrupted, dropping\n"));
		backend->frame_corrupted = TRUE;
		return;
	}

	/* The per-pass residue -- BLEND_CONSTANT_COLOR, ZERO_ALL_* flags, TF
	 * specs, OQ, SAMPLE_STATE, POINT_SIZE/LINE_WIDTH, VCM_CACHE_SIZE -- goes
	 * out here on the first draw of the pass, after the blend group and
	 * before GL_SHADER_STATE, which is where MESA's first draw emits it
	 * (v3dx_emit.c:569-703 then v3dx_draw.c:865-882). */
	gl_EnsureDrawState(context);

	/* The colour varyings flat while d_FlatHw draws (d_FlatShadeFlags). AFTER
	 * the per-pass residue: its ZERO_ALL_FLAT_SHADE_FLAGS on a pass's first
	 * draw would undo flags sent before it. */
	if (s_flat_fs)
		d_SyncFlatShade(backend, !(g_mglv3d_flat_hw && smooth) ? 0UL
		                         : multitextured ? (lit ? 0xF0UL : 0UL)
		                         : (textured ? (0x3CUL | sep_flat) : 0x0FUL));

	/* MESA re-emits TRANSFORM_FEEDBACK_SPECS (enable=false, no specs)
	 * whenever the primitive type changes (V3D_DIRTY_PRIM_MODE,
	 * v3dx_emit.c:629-658). The first draw of a pass gets it from
	 * gl_EnsureDrawState. */
	{
		extern v3d_u32 g_v3d_cl_generation;
		if (s_tf_gen != g_v3d_cl_generation)
		{
			s_tf_gen  = g_v3d_cl_generation;
			s_tf_prim = (int)primType;
		}
		else if ((int)primType != s_tf_prim)
		{
			TransformFeedbackSpecs(backend, FALSE, 0);
			s_tf_prim = (int)primType;
		}
	}

	/* MID-FRAME TEXTURE REUSE HAZARD -- stamp the bound textures with the
	 * current bin generation, so a later upload that would overwrite texels
	 * this draw is about to sample can split the pass first. See
	 * V3DTexture.last_draw_frame (v3d_texture.h) for the mechanism and
	 * tex_SyncBeforeModify (texture.c) for the consumer.
	 *
	 * HERE, and deliberately not at the bound_tex/bound_tex2 resolve points
	 * further up or inside v3d_texture_emit_state: this is the single binning
	 * commit -- every draw path reaches it, both units are still in scope and
	 * unmodified, and both of this function's mid-way abort paths are already
	 * behind it, so a draw that bails out never leaves a stamp claiming it
	 * binned something. The emit-state route would miss most draws outright,
	 * because the texture state-record cache (s_texcache) skips it whenever
	 * the records already exist in this generation, which is the common case.
	 *
	 * `multitextured` implies `textured` by construction, so unit 1's pointer
	 * is non-NULL whenever that flag is set. */
	if (textured)
		bound_tex->last_draw_frame = (v3d_u32)g_mglv3d_frame_number;
	if (multitextured)
		bound_tex2->last_draw_frame = (v3d_u32)g_mglv3d_frame_number;

	d_glShaderState(backend, staterecordAddress,
	                direct_rec
	                ? (ULONG)(2 + ((textured && smooth) ? 1 : 0) + skin_recs)
	                : (ULONG)(2
	                 + ((combined || smooth_alphatest || (lit && textured)
	                     || (lit && colormaterial)) ? 1 : 0)
	                 + (ULONG)mt_colour
	                 + ((lit && textured && colormaterial) ? 1 : 0)));

	/*
	 * chunk_size lets one shared attribute buffer and one shader state
	 * record -- both built once above, for the WHOLE batch -- still emit
	 * several independent VertexArrayPrims packets against it. That is what
	 * GL_QUADS/GL_QUAD_STRIP need, where each 4-vertex TRIANGLEFAN is its own
	 * independent quad rather than one bigger connected fan (see d_DrawQuads'
	 * own header comment for why concatenating quads into one
	 * VertexArrayPrims(TRIANGLEFAN, N, 0) call would be wrong, not merely
	 * unbatched). Every other call site passes chunk_size == count, which is
	 * a single call.
	 */
	if (s_vbo && s_vbo->nidx)
	{
		/* Direct indexed: the element buffer's GPU copy, MESA's way -- the
		 * whole buffer in INDEX_BUFFER_SETUP, the program's offset in
		 * INDEXED_PRIM_LIST. */
		d_IndexBufferSetup(backend, s_vbo->idx_base, s_vbo->idx_size);
		d_IndexedPrimList(backend, primType, s_vbo->idx_type, s_vbo->nidx, FALSE, s_vbo->idx_offset);
	}
	else if (ix != NULL)
	{
		/* Lock-aware draw, in MESA's order (v3dx_draw.c): INDEX_BUFFER_SETUP,
		 * then INDEXED_PRIM_LIST with a byte offset into that buffer. */
		d_IndexBufferSetup(backend, (ULONG)idxbuf, idxbytes);
		d_IndexedPrimList(backend, primType, v3d_INDEX_TYPE_16_BIT, (ULONG)ix->nidx, FALSE, 0);
	}
	else
	{
		for (i = 0; i < count; i += chunk_size)
		{
			d_VertexArrayPrims(backend, primType, (ULONG)chunk_size, (ULONG)i);
		}
	}
}

/*
 * GL_LIGHT_MODEL_TWO_SIDE. GL lights a back face with the BACK material and its
 * normal flipped. The lit vertex shaders cannot tell a back face from a front
 * one, so a lit two-sided triangle draw goes out twice, partitioned by culling
 * so that every face is still drawn exactly once:
 *   1. front faces (cull GL_BACK) with the front material;
 *   2. back faces (cull GL_FRONT) with the back material swapped in and
 *      LitBackPass set, which negates the normal matrix in the lit uniform
 *      tail -- the normals flip in the shader, array draws and direct records
 *      included.
 * Culling already on picks the one pass it leaves; GL_FRONT_AND_BACK draws
 * nothing either way. GL_COLOR_MATERIAL follows its face. Points and lines
 * have no facing and keep the front material (GL's rule), clip-space draws are
 * never lit, and an unlit draw loses nothing: the two culled passes together
 * are the whole draw. The cost is a second emit and two folds, for two-sided
 * draws only -- every game without GL_LIGHT_MODEL_TWO_SIDE takes the first
 * test out, and a draw the emitter renders unlit anyway is not split. Order:
 * within this draw, all front faces come before the back faces, or all back
 * faces first under blending (see the loop), which only overlapping faces of
 * one draw can show.
 */
/* The emitter's own `lit` gate, asked before the split: lighting on, and a
 * multitextured draw only without fog and with unit 1 in a modulating combine
 * (gl_EmitPrimitiveV3DExOne renders the others unlit, so two passes would
 * draw the same picture twice). The same texture tests as the emitter's
 * bound_tex/bound_tex2. Clip space is tested by the caller. */
static GLboolean d_DrawIsLit(GLcontext context)
{
	V3DTexture *t0, *t1;

	if (!context->Lighting_State)
		return GL_FALSE;
	t0 = (context->Texture2D_State[0] == GL_TRUE)
	     ? context->textureObjects[context->CurrentBinding] : NULL;
	t1 = (context->Texture2D_State[1] == GL_TRUE)
	     ? context->textureObjects[context->VirtualBinding] : NULL;
	if (t0 == NULL || t0->width == 0 || t1 == NULL || t1->width == 0)
		return GL_TRUE;
	return (!context->backend.fog_enable
	        && context->TexEnv[1] != GL_DECAL && context->TexEnv[1] != GL_REPLACE)
	       ? GL_TRUE : GL_FALSE;
}

/* The extended path (drawext.c). */
extern GLboolean mglv3d_ExtEmit(GLcontext context, int* indices, int count, UBYTE primType,
                                int chunk_size, const mglv3d_indexed_draw *ix, int seq);
extern GLboolean mglv3d_ExtEmitSkin(GLcontext context, const d_vbo_draw *d, UBYTE primType,
                                    int count, int chunk_size);
extern int  mglv3d_ExtSkinUnits(GLcontext context, d_skin_units *su, int imm, int n);
extern void mglv3d_ExtSkinCoords(GLcontext context, const d_skin_units *su, const MGLVertex *v,
                                 int vi, FLOAT *a);
extern void mglv3d_ExtSkinNormal(GLcontext context, const MGLVertex *v, FLOAT *a, int cm);

/*
 * GL_LIGHT_MODEL_TWO_SIDE's two culled passes (see above), out of line: a lit
 * two-sided draw is rare, and gl_EmitPrimitiveV3DEx below stays small enough
 * to be inlined where it is. `ext`: each pass through the extended path
 * (mglv3d_ExtEmit, drawext.c), the variant path where it declines -- which
 * it does for both passes or neither, its reasons being the texture state's.
 * `skin`: a packed blended draw's passes (mglv3d_ExtEmitSkin); 0 when one
 * declined.
 */
static __attribute__((noinline)) int d_EmitTwoSided(GLcontext context, int* indices, int count, UBYTE primType, GLboolean use_clip_space, int chunk_size, const mglv3d_indexed_draw *ix, int ext, const d_vbo_draw *skin)
{
	extern void light_Fold(GLcontext context);
	extern int  light_FaceMask(GLenum face);
	GLboolean cull_on, cm_on;
	GLenum    cull_face;
	int       cm_mask, pass, ok = 1;

	cull_on   = context->CullFace_State;
	cull_face = context->CurrentCullFace;
	if (cull_on && cull_face == GL_FRONT_AND_BACK)
		return 1;
	cm_on   = context->ColorMaterial_State;
	cm_mask = light_FaceMask(context->ColorMaterialFace);

	/* Front faces first, for early depth rejection -- except under blending,
	 * where the back faces go first: for the translucent closed or folded
	 * surfaces two-sided lighting is used for, the far side is the back side,
	 * and drawing it first is what submission order would mostly have given. */
	for (pass = 0; pass < 2; pass++)
	{
		GLboolean back = context->Blend_State ? (pass == 0) : (pass == 1);

		if (!back && (!cull_on || cull_face == GL_BACK))
		{
			GLboolean cm_off = (cm_on && !(cm_mask & 1)) ? GL_TRUE : GL_FALSE;

			context->CullFace_State  = GL_TRUE;
			context->CurrentCullFace = GL_BACK;
			if (cm_off)
			{
				context->ColorMaterial_State = GL_FALSE;
				context->LightSerial++;
				light_Fold(context);
			}
			if (skin)
				ok &= mglv3d_ExtEmitSkin(context, skin, primType, count, chunk_size) ? 1 : 0;
			else if (!ext || !mglv3d_ExtEmit(context, indices, count, primType, chunk_size, ix, indices == s_seq))
				gl_EmitPrimitiveV3DExOne(context, indices, count, primType, use_clip_space, chunk_size, ix);
			if (cm_off)
			{
				context->ColorMaterial_State = cm_on;
				context->LightSerial++;
				light_Fold(context);
			}
		}

		if (back && (!cull_on || cull_face == GL_FRONT))
		{
			MGLMaterial front = context->Material;

			context->CullFace_State      = GL_TRUE;
			context->CurrentCullFace     = GL_FRONT;
			context->Material            = context->BackMaterial;
			context->ColorMaterial_State = (cm_on && (cm_mask & 2)) ? GL_TRUE : GL_FALSE;
			context->LitBackPass         = GL_TRUE;
			context->LightSerial++;
			light_Fold(context);

			if (skin)
				ok &= mglv3d_ExtEmitSkin(context, skin, primType, count, chunk_size) ? 1 : 0;
			else if (!ext || !mglv3d_ExtEmit(context, indices, count, primType, chunk_size, ix, indices == s_seq))
				gl_EmitPrimitiveV3DExOne(context, indices, count, primType, use_clip_space, chunk_size, ix);

			context->LitBackPass         = GL_FALSE;
			context->Material            = front;
			context->ColorMaterial_State = cm_on;
			context->LightSerial++;
			light_Fold(context);
		}
	}

	context->CullFace_State  = cull_on;
	context->CurrentCullFace = cull_face;
	return ok;
}


/*
 * AN EXTENDED DRAW (context->ExtTexDraw: a texture unit above 1, GL_COMBINE on
 * one, or a clip plane), asked first by gl_EmitPrimitiveV3DEx. TRUE: done.
 * FALSE: nothing drawn, the variant path draws it, unclipped -- units 0 and 1,
 * GL_COMBINE as GL_MODULATE -- for a clip-space draw or one mglv3d_ExtEmit
 * declines (nothing to sample and no plane, no program). drawext.c's: in this file
 * it would change how GCC compiles gl_EmitPrimitiveV3DExOne (see there).
 *
 * A buffer-object or display-list GPU-copy draw (s_vbo) is sent back to
 * gather, which the extended path packs from -- unless it is skinned and
 * mglv3d_ExtEmitSkin draws it, skinned and clipped, from the buffers.
 */
static __attribute__((noinline)) GLboolean d_ExtDraw(GLcontext context, int* indices, int count, UBYTE primType, GLboolean use_clip_space, int chunk_size, const mglv3d_indexed_draw *ix)
{
	GLboolean saved[MAX_TEXUNIT];
	int       u, masked = 0;

	if (s_vbo)
	{
		if (!(s_vbo->skin && mglv3d_ExtEmitSkin(context, s_vbo, primType, count, chunk_size)))
			s_vbo->rejected = 1;
		return GL_TRUE;
	}
	if (use_clip_space)
		return GL_FALSE;

	/* A unit with its cube map enabled is no 2D unit (GL 1.3 3.8.15): the
	 * cube map takes precedence, and an incomplete one turns the unit off.
	 * The extended path knows (texcube.c, tex_ExtUnitTexture); the variant
	 * path it falls back to -- no cube map complete anywhere, or no program
	 * -- samples Texture2D_State, which is masked for such a unit while this
	 * draw lasts, as the clear by quad masks it (context.c), and the fall back
	 * is made here, inside the mask. */
	for (u = 0; u < MAX_TEXUNIT; u++)
	{
		saved[u] = context->Texture2D_State[u];
		if (saved[u] && context->TexUnit[u].EnabledCube)
		{
			context->Texture2D_State[u] = GL_FALSE;
			masked = 1;
		}
	}

	if (context->LightModelTwoSide && context->Lighting_State
	    && (primType == V3D_PRIM_TRIANGLES || primType == V3D_PRIM_TRIANGLEFAN
	        || primType == V3D_PRIM_TRIANGLESTRIP))
		d_EmitTwoSided(context, indices, count, primType, use_clip_space, chunk_size, ix, 1, NULL);
	else if (!mglv3d_ExtEmit(context, indices, count, primType, chunk_size, ix, indices == s_seq))
	{
		if (!masked)
			return GL_FALSE;
		gl_EmitPrimitiveV3DExOne(context, indices, count, primType, use_clip_space, chunk_size, ix);
	}

	if (masked)
		for (u = 0; u < MAX_TEXUNIT; u++)
			context->Texture2D_State[u] = saved[u];
	return GL_TRUE;
}

static void gl_EmitPrimitiveV3DEx(GLcontext context, int* indices, int count, UBYTE primType, GLboolean use_clip_space, int chunk_size, const mglv3d_indexed_draw *ix)
{
	/* Units above 1 or GL_COMBINE: the generated shaders (d_ExtDraw). */
	if (context->ExtTexDraw && d_ExtDraw(context, indices, count, primType, use_clip_space, chunk_size, ix))
		return;

	if (!(context->LightModelTwoSide && !use_clip_space
	      && (primType == V3D_PRIM_TRIANGLES || primType == V3D_PRIM_TRIANGLEFAN
	          || primType == V3D_PRIM_TRIANGLESTRIP)
	      && d_DrawIsLit(context)))
	{
		gl_EmitPrimitiveV3DExOne(context, indices, count, primType, use_clip_space, chunk_size, ix);
		return;
	}
	d_EmitTwoSided(context, indices, count, primType, use_clip_space, chunk_size, ix, 0, NULL);
}

static void gl_EmitPrimitiveV3D(GLcontext context, int* indices, int count, UBYTE primType, GLboolean use_clip_space, int chunk_size)
{
	gl_EmitPrimitiveV3DEx(context, indices, count, primType, use_clip_space, chunk_size, NULL);
}

/*
 * Test-only entry point into gl_EmitPrimitiveV3D's use_clip_space=TRUE path
 * (real w preserved, see needs_real_w above). That path is only ever reached
 * internally, via dh_DrawPoly/dh_DrawLine -- there is no public GL call that
 * can request it, since it only happens as a side effect of real near-plane
 * clipping, so a caller driving the public API alone cannot exercise it.
 * Here the caller fills MGLVertex structs directly (bx/by/bz/bw +
 * v.u0/v0/u1/v1 + color.r/g/b/a); this writes them into
 * context->VertexBuffer and calls gl_EmitPrimitiveV3D with
 * use_clip_space=TRUE, including a real, non-1.0 w. Not part of the public
 * GL API; diagnostic use only, matching this project's existing
 * "test-only" precedent (see v3d_debug.h's E()/D() macros' own scope).
 */
void mglv3d_test_emit_clipspace(GLcontext context, MGLVertex* verts, int count, UBYTE primType)
{
	int indices[16];
	int i;

	if (count > 16) count = 16; /* indices[] holds 16 */

	for (i = 0; i < count; i++)
	{
		context->VertexBuffer[i] = verts[i];
		indices[i] = i;
	}

	gl_EmitPrimitiveV3D(context, indices, count, primType, GL_TRUE, count);
}

/*
 * hclip.c's two terminal calls for clipped geometry. Both use
 * gl_EmitPrimitiveV3D's use_clip_space=GL_TRUE path, which reads the
 * clip-space fields: hc_ClipAndDrawPoly/Line's Sutherland-Hodgeman-ish
 * clipping reads and writes .bx/.by/.bz/.bw throughout, both for the
 * vertices it interpolates at a crossing and for the ones it carries
 * through unchanged. poly->verts[] already indexes into
 * context->VertexBuffer exactly like gl_EmitPrimitiveV3D's own `indices`
 * parameter expects -- no copy needed.
 */
void dh_DrawPoly(GLcontext context, MGLPolygon *poly)
{
	D(("dh_DrawPoly: entry, numverts=%ld\n", (LONG)poly->numverts));

	if (poly->numverts < 3)
	{
		D(("dh_DrawPoly: fewer than 3 vertices after clipping, dropping\n"));
		return;
	}

	/* Clipped polygon IS a triangle fan once its vertices are in
	 * perimeter order (Sutherland-Hodgeman clipping preserves perimeter
	 * order) -- same reasoning as the GL_QUADS port, matching the
	 * original's own W3D_DrawTriFanV(vertexcount=poly->numverts) call. */
	gl_FrameBegin(context);
	gl_EmitPrimitiveV3D(context, poly->verts, poly->numverts, V3D_PRIM_TRIANGLEFAN, GL_TRUE, poly->numverts);
}

/* Only poly->verts[0] and poly->verts[1] are read, whatever poly->numverts
 * says -- matching the original's own fixed-arity W3D_DrawLine call. */
void dh_DrawLine(GLcontext context, MGLPolygon *poly)
{
	D(("dh_DrawLine: entry\n"));

	gl_FrameBegin(context);
	gl_EmitPrimitiveV3D(context, poly->verts, 2, V3D_PRIM_LINES, GL_TRUE, 2);
}

/*
 * The draws below batch rather than emitting one gl_EmitPrimitiveV3D call
 * per primitive: VertexArrayPrims' own `length` parameter means "this many
 * vertices, grouped per primType" (v3d_commands.c), so a single
 * V3D_PRIM_TRIANGLES call with length=3*N already renders N independent
 * triangles correctly -- one shader state record and one attribute buffer
 * for the batch. A whole glBegin/glEnd block goes out in one call where its
 * vertices share everything the state record holds; the quad paths below
 * split theirs per flat colour instead, one call per batch.
 */
/*
 * The vertex numbers 0..VertexBufferSize-1, for every draw below whose index
 * list is just the vertices in order. One glBegin/glEnd may carry up to
 * VertexBufferSize vertices, which the application chooses, so this table is
 * allocated with the vertex buffer, at its size (MGLInitContext), regrown
 * with it (mgl_GrowVertexBuffer), and freed with it (MGLDeleteContext).
 */
static int *s_seq = NULL;
static int  s_seq_size = 0;

void d_FreeSeq(void)
{
	if (s_seq)
		free(s_seq);
	s_seq = NULL;
	s_seq_size = 0;
}

/* The new table is made before the old one goes, so a failure (the vertex
 * buffer growing, mgl_GrowVertexBuffer) leaves the old table and its size in
 * place instead of none. */
GLboolean d_AllocSeq(int size)
{
	int  i;
	int *seq;

	/* ONE TABLE FOR EVERY CONTEXT, so it only grows: a second context with a
	 * smaller vertex buffer must not shrink the table under the first, whose
	 * draws number up to its own size (d_SeqCount would clamp them). */
	if (s_seq != NULL && s_seq_size >= size)
		return GL_TRUE;
	seq = malloc(sizeof(int) * size);
	if (!seq)
		return GL_FALSE;
	for (i = 0; i < size; i++)
		seq[i] = i;
	d_FreeSeq();
	s_seq = seq;
	s_seq_size = size;
	return GL_TRUE;
}

/* Vertices in the current block that s_seq can number -- all of them, unless
 * glVertex went past VertexBufferSize (which it does not check). */
static int d_SeqCount(GLcontext context)
{
	return ((int)context->VertexBufferPointer > s_seq_size) ? s_seq_size : (int)context->VertexBufferPointer;
}

/*
 * GL_FLAT: GL draws each triangle in the colour of its PROVOKING vertex -- the
 * last of its three for GL_TRIANGLES, GL_TRIANGLE_STRIP and GL_TRIANGLE_FAN,
 * the FIRST vertex of the whole primitive for GL_POLYGON. The flat shaders
 * read one colour for the whole draw (backend.fixed_color, which
 * SetCurrentColor keeps as the current colour), so a block that changes
 * colour between its triangles would come out in its LAST colour throughout,
 * and a polygon in its last vertex's. d_DrawQuads and d_DrawQuadStrip
 * already split by the provoking vertex's colour; this does the same for the
 * other three.
 *
 * For an unlit draw only; a lit one takes d_FlatLit. Nor for a multitextured
 * draw: its shaders read no colour at all, so it is drawn once.
 * Returns 1 when it has drawn the block: independent triangles in their
 * order, a draw for each run of one provoking colour; 0 when every triangle
 * has the same provoking colour -- *fixed is that colour, and the caller
 * draws the block as one. The common case (one colour) costs a compare a
 * triangle, a GL_POLYGON nothing but its first vertex's colour.
 */
/* A colour array's floats arrive unclamped (vertexarray.c stores them raw):
 * 1.5 would spill into the next byte, a negative one convert to garbage. */
static v3d_u32 d_Byte(GLfloat v)
{
	if (!(v > 0.0f))
		return 0;
	if (v >= 1.0f)
		return 255;
	return (v3d_u32)(v * 255.0f);
}

static v3d_u32 d_PackColour(const MGLColor *c)
{
	return (d_Byte(c->a) << 24) | (d_Byte(c->b) << 16) | (d_Byte(c->g) << 8) | d_Byte(c->r);
}

/* gl_EmitPrimitiveV3DEx's own test: both units enabled with a complete
 * texture. The multitexture shaders read the two units' texcoords and no
 * colour. An extended draw (ExtTexDraw: unit 2 or 3, or GL_COMBINE) is not
 * one of theirs: its program reads the primary colour whatever its units, so
 * the GL_FLAT paths below give it its provoking colours as for one texture.
 * Asked only with both units enabled, so other draws pay nothing for it. */
static int d_Multitextured(GLcontext context)
{
	const V3DTexture *t0, *t1;

	if (context->Texture2D_State[0] != GL_TRUE || context->Texture2D_State[1] != GL_TRUE)
		return 0;
	if (context->ExtTexDraw)
		return 0;
	t0 = context->textureObjects[context->CurrentBinding];
	t1 = context->textureObjects[context->VirtualBinding];
	return t0 != NULL && t0->width != 0 && t1 != NULL && t1->width != 0;
}

/* The vertex-array paths draw GL_QUADS as triangles {0,1,2, 0,2,3} of six
 * gathered vertices a quad (vertexarray.c, vertexelements.c); while they do,
 * this is set, and both halves take the quad's provoking vertex, its fourth. */
int g_mglv3d_flat_quads = 0;

/* The vertex arrays' strips, fans, polygons and quad strips (vertexarray.c,
 * vertexelements.c) come to d_DrawTriangleStrip and d_DrawTriangleFan outside
 * glBegin, where CurrentPrimitive is GL_BASE, and a polygon as a fan, a quad
 * strip as a triangle strip: while they draw, this is the mode they were
 * given. 0: CurrentPrimitive says it. */
int g_mglv3d_flat_mode = 0;

/* Triangle t of a block: its vertices in GL's winding (a strip's odd ones
 * turned, as GL turns them); the provoking vertex is *c, but for the halves
 * of a quad from the vertex arrays, whose provoking vertex d_FlatPv gives. */
static void d_FlatTri(GLenum prim, int t, int *a, int *b, int *c)
{
	if (prim == GL_TRIANGLES)
	{
		*a = 3 * t; *b = 3 * t + 1; *c = 3 * t + 2;
	}
	else if (prim == GL_TRIANGLE_STRIP || prim == GL_QUAD_STRIP)
	{
		if (t & 1) { *a = t + 1; *b = t; }
		else       { *a = t;     *b = t + 1; }
		*c = t + 2;
	}
	else
	{
		*a = 0; *b = t + 1; *c = t + 2;     /* a fan */
	}
}

static int d_FlatPv(GLenum prim, int t, int c)
{
	if (prim == GL_TRIANGLES && g_mglv3d_flat_quads)
		return 6 * (t / 2) + 5;
	if (prim == GL_QUAD_STRIP)
		return 2 * (t / 2) + 3;     /* quad n: (2n, 2n+1, 2n+3, 2n+2), GL's provoking 2n+3 */
	return c;
}

static int d_SameColour(const MGLColor *x, const MGLColor *y)
{
	return x->r == y->r && x->g == y->g && x->b == y->b && x->a == y->a;
}

static int d_Idx(const mglv3d_indexed_draw *ix, int i)
{
	switch (ix->type)
	{
		case GL_UNSIGNED_BYTE:  return (int)((const GLubyte *)ix->indices)[i];
		case GL_UNSIGNED_SHORT: return (int)((const GLushort *)ix->indices)[i];
		default:                return (int)((const GLuint *)ix->indices)[i];
	}
}

static const GLvoid *d_IdxAt(const mglv3d_indexed_draw *ix, int i)
{
	switch (ix->type)
	{
		case GL_UNSIGNED_BYTE:  return (const GLvoid *)((const GLubyte *)ix->indices + i);
		case GL_UNSIGNED_SHORT: return (const GLvoid *)((const GLushort *)ix->indices + i);
		default:                return (const GLvoid *)((const GLuint *)ix->indices + i);
	}
}

/*
 * SEVERAL PROVOKING COLOURS IN THE HARDWARE: the block drawn once, smooth,
 * with its colour varyings flat (g_mglv3d_flat_hw) -- each triangle takes its
 * LAST vertex's colour, GL's provoking vertex for triangles, strips and fans.
 * The vertices as they are, in the order of idx (count entries: s_seq for the
 * vertex buffer in order, or a list that ends each triangle in its provoking
 * vertex), or the locked index list ix (a locked draw keeps its packed
 * positions). The shade model is smooth for that one draw. FALSE, nothing
 * drawn, for an unlit multitextured draw: its shaders read no colour (the
 * callers draw it plainly). A lit one reads the lit colour after s0 t0 s1 t1
 * (the emitter's mask 0xF0).
 */
static GLboolean d_FlatHw(GLcontext context, UBYTE v3dprim, int *idx, int count, const mglv3d_indexed_draw *ix)
{
	GLenum shade = context->ShadeModel;

	if (d_Multitextured(context) && !context->Lighting_State)
		return GL_FALSE;
	context->ShadeModel = GL_SMOOTH;
	g_mglv3d_flat_hw = 1;
	s_flat_fs = 1;
	if (ix != NULL)
		gl_EmitPrimitiveV3DEx(context, idx, count, V3D_PRIM_TRIANGLES, GL_FALSE, count, ix);
	else
		gl_EmitPrimitiveV3D(context, idx, count, v3dprim, GL_FALSE, count);
	g_mglv3d_flat_hw = 0;
	context->ShadeModel = shade;
	return GL_TRUE;
}

/* Quads as triangles that end in each quad's provoking vertex, cut along the
 * other diagonal, in the same winding: the arrays' quads (prim GL_TRIANGLES, six
 * gathered vertices a quad, v0 v1 v2 v0 v2 v3) as (v0 v1 v3) (v1 v2 v3), the
 * glBegin quads (GL_QUADS, four a quad) the same, quad strip quad n (2n 2n+1
 * 2n+3 2n+2) as (2n 2n+1 2n+3) (2n+2 2n 2n+3). The number of indices written to
 * batch, 0 when nquads quads do not fit. */
static int d_FlatQuadList(GLenum prim, int nquads, int *batch)
{
	int n, k, q, v3;

	if (nquads < 1 || 6 * nquads > MGL_MAXVERTS)
		return 0;
	n = 0;
	for (k = 0; k < nquads; k++)
	{
		if (prim == GL_QUAD_STRIP)
		{
			q = 2 * k;
			batch[n++] = q;     batch[n++] = q + 1; batch[n++] = q + 3;
			batch[n++] = q + 2; batch[n++] = q;     batch[n++] = q + 3;
			continue;
		}
		q  = (prim == GL_QUADS) ? 4 * k : 6 * k;
		v3 = (prim == GL_QUADS) ? q + 3 : q + 5;
		batch[n++] = q;     batch[n++] = q + 1; batch[n++] = v3;
		batch[n++] = q + 1; batch[n++] = q + 2; batch[n++] = v3;
	}
	return n;
}

static int d_FlatSplit(GLcontext context, GLenum prim, int count, v3d_u32 *fixed)
{
	static int batch[MGL_MAXVERTS];
	MGLVertex *vb = context->VertexBuffer;
	const MGLColor *first, *cur;
	int ntri, t, n, a, b, c;

	if (prim == GL_POLYGON)
	{
		*fixed = d_PackColour(&vb[0].color);
		return 0;
	}
	ntri = (prim == GL_TRIANGLES) ? count / 3 : count - 2;
	d_FlatTri(prim, 0, &a, &b, &c);
	first = &vb[d_FlatPv(prim, 0, c)].color;
	for (t = 1; t < ntri; t++)
	{
		d_FlatTri(prim, t, &a, &b, &c);
		if (!d_SameColour(&vb[d_FlatPv(prim, t, c)].color, first))
			break;
	}
	if (t >= ntri)
	{
		*fixed = d_PackColour(first);
		return 0;
	}

	/* Several colours: in the hardware (d_FlatHw), whose provoking vertex is
	 * the last of each triangle -- GL's for triangles, strips and fans. A quad
	 * is cut along its other diagonal so that both halves end in its provoking
	 * vertex (d_FlatQuadList). Else independent triangles, in the order given
	 * (GL draws in order: blending and overlaps without a depth test show it),
	 * a draw for each run of one colour. */
	if (prim == GL_TRIANGLE_STRIP && d_FlatHw(context, V3D_PRIM_TRIANGLESTRIP, s_seq, count, NULL))
		return 1;
	if (prim == GL_TRIANGLE_FAN && d_FlatHw(context, V3D_PRIM_TRIANGLEFAN, s_seq, count, NULL))
		return 1;
	if (prim == GL_TRIANGLES && !g_mglv3d_flat_quads
	    && d_FlatHw(context, V3D_PRIM_TRIANGLES, s_seq, ntri * 3, NULL))
		return 1;
	if (((prim == GL_TRIANGLES && g_mglv3d_flat_quads) || prim == GL_QUAD_STRIP)
	    && !d_Multitextured(context))
	{
		n = d_FlatQuadList(prim, ntri / 2, batch);
		if (n > 0 && d_FlatHw(context, V3D_PRIM_TRIANGLES, batch, n, NULL))
			return 1;
	}
	n = 0;
	cur = first;
	for (t = 0; t < ntri; t++)
	{
		const MGLColor *pc;

		d_FlatTri(prim, t, &a, &b, &c);
		pc = &vb[d_FlatPv(prim, t, c)].color;
		if (n > 0 && (!d_SameColour(pc, cur) || n + 3 > MGL_MAXVERTS))
		{
			context->backend.fixed_color = d_PackColour(cur);
			gl_EmitPrimitiveV3D(context, batch, n, V3D_PRIM_TRIANGLES, GL_FALSE, n);
			n = 0;
		}
		cur = pc;
		batch[n++] = a;
		batch[n++] = b;
		batch[n++] = c;
	}
	context->backend.fixed_color = d_PackColour(cur);
	gl_EmitPrimitiveV3D(context, batch, n, V3D_PRIM_TRIANGLES, GL_FALSE, n);
	return 1;
}

/* A LIT block under GL_FLAT: each primitive in its provoking vertex's lit colour
 * (GL 1.1 section 2.13.7), which only the lit vertex shader computes -- so always
 * in the hardware, the colour varyings flat (d_FlatHw; the lit shaders read the
 * smooth ones' varyings, s,t,r,g,b,a or r,g,b,a). Triangles, strips and fans as
 * they come; a polygon as triangles (t+1 t+2 0), each ending in its first vertex,
 * the same winding; quads cut to end in their provoking vertex (d_FlatQuadList).
 * FALSE, nothing drawn, for a block too big to index. */
static GLboolean d_FlatLit(GLcontext context, GLenum prim, int count)
{
	static int batch[MGL_MAXVERTS];
	int ntri, t, n;

	switch (prim)
	{
		case GL_TRIANGLE_STRIP:
			return d_FlatHw(context, V3D_PRIM_TRIANGLESTRIP, s_seq, count, NULL);
		case GL_TRIANGLE_FAN:
			return d_FlatHw(context, V3D_PRIM_TRIANGLEFAN, s_seq, count, NULL);
		case GL_TRIANGLES:
			if (!g_mglv3d_flat_quads)
				return d_FlatHw(context, V3D_PRIM_TRIANGLES, s_seq, (count / 3) * 3, NULL);
			n = d_FlatQuadList(GL_TRIANGLES, count / 6, batch);
			break;
		case GL_QUADS:
			n = d_FlatQuadList(GL_QUADS, count / 4, batch);
			break;
		case GL_QUAD_STRIP:
			n = d_FlatQuadList(GL_QUAD_STRIP, (count - 2) / 2, batch);
			break;
		case GL_POLYGON:
			ntri = count - 2;
			if (ntri < 1 || 3 * ntri > MGL_MAXVERTS)
				return GL_FALSE;
			n = 0;
			for (t = 0; t < ntri; t++)
			{
				batch[n++] = t + 1;
				batch[n++] = t + 2;
				batch[n++] = 0;
			}
			break;
		default:
			return GL_FALSE;
	}
	return (n > 0 && d_FlatHw(context, V3D_PRIM_TRIANGLES, batch, n, NULL)) ? GL_TRUE : GL_FALSE;
}

/* Whether a GL_FLAT draw can need more than the current colour: lit, an array
 * draw with a colour array, or a block with a glColor inside it
 * (UpdateCurrentColor: GLBegin clears it, SetCurrentColor sets it,
 * dl_ReplayBatch sets it for a list batch). Every GL_FLAT call site tests the
 * shade model and this first, so a block in the current colour -- every world
 * surface of GLQuake -- pays those tests and nothing else. */
static inline int d_FlatWanted(GLcontext context)
{
	return context->Lighting_State
	    || (g_mglv3d_vb_gather != 0 ? (context->ClientState & GLCS_COLOR) != 0
	                                : context->UpdateCurrentColor != GL_FALSE);
}

/* A block of prim under GL_FLAT, unlit: drawn with each triangle's provoking
 * colour (d_FlatSplit); lit: d_FlatLit. The current colour's fixed_color is kept: later draws
 * read it. TRUE when it drew the block. Callers test GL_FLAT and d_FlatWanted. */
static GLboolean d_FlatDraw(GLcontext context, GLenum prim, int count, UBYTE v3dprim)
{
	v3d_u32 keep, f;

	if (count < 3)
		return GL_FALSE;
	if (context->Lighting_State)
		return d_FlatLit(context, prim, count);
	/* Still the plain draw, in fixed_color, which SetCurrentColor keeps as the
	 * current colour: a polygon whose first vertex has the current colour (its
	 * provoking vertex); a multitextured draw (no colour read). */
	if (prim == GL_POLYGON && d_SameColour(&context->VertexBuffer[0].color, &context->CurrentColor))
		return GL_FALSE;
	if (d_Multitextured(context))
		return GL_FALSE;
	keep = context->backend.fixed_color;
	if (!d_FlatSplit(context, prim, count, &f))
	{
		context->backend.fixed_color = f;
		gl_EmitPrimitiveV3D(context, s_seq, count, v3dprim, GL_FALSE, count);
	}
	context->backend.fixed_color = keep;
	return GL_TRUE;
}

/* Locked GL_TRIANGLES under GL_FLAT, unlit (d_DrawTrianglesLocked): the
 * gathered vertex buffer holds the lock's vertices one each (slot = index -
 * ix->first), and each triangle takes its third index's colour. One colour --
 * one draw, in that colour; several -- one draw, the colours flat in the
 * hardware (d_FlatHw), else a draw of the index list for each run of one
 * colour, in order (the positions packed once for all of them, s_lockpos).
 * Not for a direct draw: mglv3d_direct_shape sends a flat one with a colour
 * array through the gather, so the colours are in the buffer. */
static GLboolean d_FlatLocked(GLcontext context, int nverts, const mglv3d_indexed_draw *ix)
{
	MGLVertex *vb = context->VertexBuffer;
	mglv3d_indexed_draw sub;
	const MGLColor *cur, *pc;
	v3d_u32 keep;
	int ntri, t, run;

	/* Lit: each triangle in its third index's lit colour, in the hardware
	 * (d_FlatLit's reason). A lit draw never takes the direct path. The caller
	 * tested GL_FLAT, and lighting or a colour array. */
	if (context->Lighting_State)
		return g_mglv3d_direct ? GL_FALSE : d_FlatHw(context, V3D_PRIM_TRIANGLES, s_seq, nverts, ix);
	/* Without a colour array every vertex has the current colour, which the
	 * flat draw takes anyway: nothing to look at (GLQuake's world surfaces are
	 * such draws, thousands of triangles a frame -- scanning them cost 5 %). */
	if (g_mglv3d_direct || !(context->ClientState & GLCS_COLOR) || d_Multitextured(context))
		return GL_FALSE;
	ntri = ix->nidx / 3;
	if (ntri < 1)
		return GL_FALSE;
	keep = context->backend.fixed_color;
	cur = &vb[d_Idx(ix, 2) - ix->first].color;
	for (t = 1; t < ntri; t++)
		if (!d_SameColour(&vb[d_Idx(ix, 3 * t + 2) - ix->first].color, cur))
			break;
	if (t < ntri && d_FlatHw(context, V3D_PRIM_TRIANGLES, s_seq, nverts, ix))
		return GL_TRUE;
	run = 0;
	for (t = 1; t <= ntri; t++)
	{
		pc = (t < ntri) ? &vb[d_Idx(ix, 3 * t + 2) - ix->first].color : NULL;
		if (pc != NULL && d_SameColour(pc, cur))
			continue;
		sub = *ix;
		sub.indices = d_IdxAt(ix, 3 * run);
		sub.nidx    = 3 * (t - run);
		context->backend.fixed_color = d_PackColour(cur);
		gl_EmitPrimitiveV3DEx(context, s_seq, nverts, V3D_PRIM_TRIANGLES, GL_FALSE, nverts, &sub);
		run = t;
		cur = pc;
	}
	context->backend.fixed_color = keep;
	return GL_TRUE;
}

void d_DrawTriangles(GLcontext context)
{
	int count;

	if (WIREFRAME_WANTED(context)) { d_DrawWireframe(context, GL_TRIANGLES); return; }


	D(("d_DrawTriangles: entry, VertexBufferPointer=%ld CullFace_State=%ld\n",
	   (LONG)context->VertexBufferPointer, (LONG)context->CullFace_State));

	if(context->VertexBufferPointer < 3)
	{
		D(("d_DrawTriangles: fewer than 3 vertices, dropping\n"));
		return;
	}

	if(context->CullFace_State == GL_TRUE && context->CurrentCullFace == GL_FRONT_AND_BACK)
	{
		D(("d_DrawTriangles: GL_FRONT_AND_BACK cull, dropping everything\n"));
		return;
	}

	/* There is no CPU-side pre-filter: no per-vertex matrix multiply, no
	 * outcode trivial-reject, no front-face pre-cull. Nothing in this
	 * function reads bx/by/bz/bw at all; V3D does its own visibility
	 * culling as part of tile binning, and CfgBits' effp/erfp/cp fields
	 * configure real hardware face culling from this same GL cull state --
	 * matching MESA's v3d gallium driver, whose draw path carries no
	 * CPU-side frustum/bbox/face-cull pre-filter either. Every triangle
	 * goes straight to the batch; hardware decides visibility and facing.
	 *
	 * v_EnsureTransformState is still required, and does two jobs: it
	 * recomputes context->CombinedMatrix (the ModelView*Projection matrix)
	 * whenever GL matrix state changed since the last draw, and it runs the
	 * GL_TEXTURE_GEN_S/T (GL_SPHERE_MAP) generation when texgen is active
	 * -- see its own comment. gl_EmitPrimitiveV3D reads CombinedMatrix
	 * directly to build the GPU's transform uniform for every
	 * use_clip_space=GL_FALSE draw, which is all of them here, so a scene
	 * whose matrix changed since the last draw would otherwise be
	 * transformed with a stale matrix. The texgen step costs nothing when
	 * texgen is not active, and the matrix refresh runs only when GL matrix
	 * state has changed. */
	v_EnsureTransformState(context);

	d_FrameBegin(context);

	/* Whole triangles only: a trailing one or two vertices draw nothing, as GL
	 * says. */
	count = (d_SeqCount(context) / 3) * 3;
	D(("d_DrawTriangles: emitting batch of %ld triangles (%ld vertices), hardware clip only\n",
	   (LONG)(count/3), (LONG)count));
	if (context->ShadeModel == GL_FLAT && d_FlatWanted(context)
	    && d_FlatDraw(context, GL_TRIANGLES, count, V3D_PRIM_TRIANGLES))
		return;
	gl_EmitPrimitiveV3D(context, s_seq, count, V3D_PRIM_TRIANGLES, GL_FALSE, count);
}

/*
 * Lock-aware GL_TRIANGLES (vertexelements.c, DrawLockedTriangles):
 * VertexBuffer[0..VertexBufferPointer) holds the locked
 * vertices, one each, and the caller's `nidx` indices (already checked to lie
 * in the locked range) say how to connect them. Same entry work as
 * d_DrawTriangles: GL_FRONT_AND_BACK culling draws nothing, the combined
 * matrix and any texgen are brought up to date, and the frame is opened.
 */
void d_DrawTrianglesLocked(GLcontext context, int nidx, GLenum type, const GLvoid *indices, int first)
{
	int nverts = d_SeqCount(context);
	mglv3d_indexed_draw ix;

	if (context->CullFace_State == GL_TRUE && context->CurrentCullFace == GL_FRONT_AND_BACK)
		return;

	if (WIREFRAME_WANTED(context))
	{
		d_DrawWireframeLocked(context, nidx, type, indices, first);
		return;
	}

	v_EnsureTransformState(context);
	d_FrameBegin(context);

	ix.indices = indices;
	ix.type    = type;
	ix.nidx    = nidx;
	ix.first   = first;

	/* d_FlatLocked's two cases: lit, or a colour array. */
	if (context->ShadeModel == GL_FLAT
	    && (context->Lighting_State || (context->ClientState & GLCS_COLOR))
	    && d_FlatLocked(context, nverts, &ix))
		return;
	gl_EmitPrimitiveV3DEx(context, s_seq, nverts, V3D_PRIM_TRIANGLES, GL_FALSE, nverts, &ix);
}

/*
 * Draws straight from buffer objects: the GPU
 * reads the buffers' GPU copies, and no vertex is gathered or packed.
 * d_DrawArraysVBO serves glDrawArrays, d_DrawElementsVBO glDrawElements with
 * its indices in a GL_ELEMENT_ARRAY_BUFFER. Each returns 1 when the draw is
 * done (or GL draws nothing), 0 when the caller must draw it through the
 * gathers -- a client array, a format or state the direct records do not
 * cover (gl_EmitPrimitiveV3DEx's s_vbo test).
 */
extern const GLubyte *vbo_GpuSlot(GLcontext context, int slot);   /* buffer.c */
extern const GLubyte *vbo_GpuRawSlot(GLcontext context, int slot);
extern ULONG vbo_SlotVertices(GLcontext context, int slot, ULONG step, ULONG bytes_per_vertex);
extern const GLubyte *vbo_GpuAt(GLcontext context, GLuint name, GLintptr offset);
extern const GLubyte *vbo_GpuRawAt(GLcontext context, GLuint name, GLintptr offset);
extern ULONG vbo_VerticesAt(GLcontext context, GLuint name, GLintptr offset, ULONG step, ULONG bytes_per_vertex);
extern int vbo_GpuIndices(GLcontext context, GLenum type, GLintptr offset, GLsizei count,
                          ULONG *base, ULONG *size);

static int d_DirectPrim(GLenum mode, GLsizei *count, UBYTE *prim)
{
	switch (mode)
	{
		case GL_TRIANGLES:      *prim = V3D_PRIM_TRIANGLES;     *count -= *count % 3; return 1;
		case GL_TRIANGLE_STRIP: *prim = V3D_PRIM_TRIANGLESTRIP; return 1;
		case GL_TRIANGLE_FAN:
		case GL_POLYGON:        *prim = V3D_PRIM_TRIANGLEFAN;   return 1;
		case GL_LINES:          *prim = V3D_PRIM_LINES;         *count &= ~1; return 1;
		case GL_LINE_STRIP:     *prim = V3D_PRIM_LINESTRIP;     return 1;
		case GL_POINTS:         *prim = V3D_PRIM_POINTS;        return 1;
		default:                return 0;   /* quads, line loops: the gathers */
	}
}

/*
 * The attribute addresses of a direct draw starting at vertex `first`, and
 * the highest vertex index every record can read (d->max_index). 0 when an
 * array the draw reads is not in a buffer in a format the records take.
 */
static int d_DirectArrays(GLcontext context, d_vbo_draw *d, GLint first)
{
	GLboolean lit_wanted = context->Lighting_State;
	GLboolean tex_wanted = (context->Texture2D_State[0] == GL_TRUE &&
	                        context->textureObjects[context->CurrentBinding] != NULL &&
	                        context->textureObjects[context->CurrentBinding]->width != 0);
	const GLubyte *p;
	ULONG n, nmax;
	int colour;

	if (WIREFRAME_WANTED(context) || v_TexGenActive(context))
		return 0;
	/* Positions: 3 floats from a buffer. */
	if (!context->ArrayBufferOf[0] || context->ArrayPointer.vertexsize != 3 ||
	    (context->ArrayPointer.state & AP_FIXPOINT))
		return 0;
	/* An unlit smooth draw takes the direct path's records, for the shapes
	 * mglv3d_direct_shape admits: its colour array must be RGBA bytes in a
	 * buffer. An unlit GL_FLAT draw with a colour array takes the gathers
	 * (d_FlatLocked); a lit draw reads it only under colour material,
	 * below. */
	colour = (!lit_wanted && context->ShadeModel == GL_SMOOTH);
	if (colour)
	{
		if (!mglv3d_direct_shape(context))
			return 0;
		if ((context->ClientState & GLCS_COLOR) &&
		    (!context->ArrayBufferOf[1] || context->ArrayPointer.colormode != MGLA_COLOR_UBYTE_RGBA))
			return 0;
	}
	else if ((context->ClientState & GLCS_COLOR) && !lit_wanted)
		return 0;
	if (context->ClientState & GLCS_TEXTURE1)
		return 0;

	memset(d, 0, sizeof(*d));
	p = vbo_GpuSlot(context, 0);
	if (!p)
		return 0;
	d->pos = (FLOAT *)(p + first * context->ArrayPointer.vertexstride);
	d->pos_stride = context->ArrayPointer.vertexstride;
	nmax = vbo_SlotVertices(context, 0, d->pos_stride, 12);

	d->colour = colour;
	if (colour && (context->ClientState & GLCS_COLOR))
	{
		p = vbo_GpuRawSlot(context, 1);
		if (!p)
			return 0;
		d->col = (UBYTE *)(p + first * context->ArrayPointer.colorstride);
		d->col_stride = context->ArrayPointer.colorstride;
		n = vbo_SlotVertices(context, 1, d->col_stride, 4);
		if (n < nmax)
			nmax = n;
	}

	if (lit_wanted)
	{
		if (!(context->ClientState & GLCS_NORMAL) || !context->ArrayBufferOf[4] ||
		    context->NormalArrayType != GL_FLOAT)
			return 0;
		p = vbo_GpuSlot(context, 4);
		if (!p)
			return 0;
		d->norm = (FLOAT *)(p + first * context->NormalArrayStep);
		d->norm_stride = context->NormalArrayStep;
		n = vbo_SlotVertices(context, 4, d->norm_stride, 12);
		if (n < nmax)
			nmax = n;
		/* GL_COLOR_MATERIAL tracks the vertex colour: RGBA bytes from a buffer,
		 * read from its unswapped copy. */
		if (context->ColorMaterial_State)
		{
			if (!(context->ClientState & GLCS_COLOR) || !context->ArrayBufferOf[1] ||
			    context->ArrayPointer.colormode != MGLA_COLOR_UBYTE_RGBA)
				return 0;
			p = vbo_GpuRawSlot(context, 1);
			if (!p)
				return 0;
			d->col = (UBYTE *)(p + first * context->ArrayPointer.colorstride);
			d->col_stride = context->ArrayPointer.colorstride;
			d->cm = 1;
			n = vbo_SlotVertices(context, 1, d->col_stride, 4);
			if (n < nmax)
				nmax = n;
		}
	}
	if (tex_wanted)
	{
		if (!(context->ClientState & GLCS_TEXTURE) || !context->ArrayBufferOf[2] ||
		    context->ArrayPointer.texcoordsize != 2)
			return 0;
		p = vbo_GpuSlot(context, 2);
		if (!p)
			return 0;
		d->tex = (FLOAT *)(p + first * context->ArrayPointer.texcoordstride);
		d->tex_stride = context->ArrayPointer.texcoordstride;
		n = vbo_SlotVertices(context, 2, d->tex_stride, 8);
		if (n < nmax)
			nmax = n;
	}
	/* GL_VERTEX_BLEND_ARB: the weights as floats from a buffer, and under
	 * GL_MATRIX_PALETTE_ARB the palette indices as bytes from one. Unlit
	 * smooth draws only (colour mode); any other blended draw is refused. */
	if (context->VertexBlend_State)
	{
		GLint ws = context->WeightArraySize;
		ULONG step;

		if (!d->colour || !context->WeightArray_State || !context->WeightBuffer ||
		    context->WeightArrayType != GL_FLOAT)
			return 0;
		p = vbo_GpuAt(context, context->WeightBuffer, (GLintptr)context->WeightArrayPointer);
		if (!p)
			return 0;
		step = context->WeightArrayStride ? (ULONG)context->WeightArrayStride : (ULONG)ws * 4;
		d->wgt = (FLOAT *)(p + first * step);
		d->wgt_stride = step;
		d->wsize = ws;
		d->isize = MGL_MAX_VERTEX_UNITS;
		n = vbo_VerticesAt(context, context->WeightBuffer, (GLintptr)context->WeightArrayPointer,
		                   step, (ULONG)ws * 4);
		if (n < nmax)
			nmax = n;
		if (context->MatrixPalette_State)
		{
			GLint is = context->MatrixIndexArraySize;

			if (!context->MatrixIndexArray_State || !context->MatrixIndexBuffer ||
			    context->MatrixIndexArrayType != GL_UNSIGNED_BYTE || is < 1)
				return 0;
			p = vbo_GpuRawAt(context, context->MatrixIndexBuffer, (GLintptr)context->MatrixIndexArrayPointer);
			if (!p)
				return 0;
			step = context->MatrixIndexArrayStride ? (ULONG)context->MatrixIndexArrayStride : (ULONG)is;
			/* The record reads the indices as one 32-bit word per vertex: an
			 * aligned address and stride, and four bytes in the buffer. */
			if (((ULONG)p | step) & 3)
				return 0;
			d->mix = (UBYTE *)(p + first * step);
			d->mix_stride = step;
			d->isize = is;
			n = vbo_VerticesAt(context, context->MatrixIndexBuffer, (GLintptr)context->MatrixIndexArrayPointer,
			                   step, 4);
			if (n < nmax)
				nmax = n;
		}
		d->skin = 1;
	}
	/* Indices count from the draw's first vertex. */
	if (nmax <= (ULONG)first)
		return 0;
	nmax -= (ULONG)first;
	d->max_index = (nmax > 0x1000000UL ? 0x1000000UL : nmax) - 1;
	return 1;
}

static int d_DirectEmit(GLcontext context, d_vbo_draw *d, UBYTE prim, GLsizei count);

/*
 * A display-list batch straight from its GPU copy (dlist.c): 8 floats a
 * vertex -- position, normal, s,t -- so every shape the
 * direct path takes finds its attributes there. 0 sends the replay through
 * the gathers.
 */
int d_DrawBatchDirect(GLcontext context, GLenum mode, GLuint nverts, const GLubyte *gpu)
{
	d_vbo_draw d;
	UBYTE prim;
	GLsizei count = (GLsizei)nverts;

	if (mode == GL_LINE_LOOP)
		prim = V3D_PRIM_LINELOOP;
	else if (!d_DirectPrim(mode, &count, &prim))
		return 0;
	if (count <= 0 || WIREFRAME_WANTED(context) || v_TexGenActive(context))
		return 0;
	memset(&d, 0, sizeof(d));
	d.pos  = (FLOAT *)gpu;
	d.norm = (FLOAT *)(gpu + 12);
	d.tex  = (FLOAT *)(gpu + 24);
	d.pos_stride = d.norm_stride = d.tex_stride = 32;
	d.max_index = nverts - 1;
	return d_DirectEmit(context, &d, prim, count);
}

static int d_DirectEmit(GLcontext context, d_vbo_draw *d, UBYTE prim, GLsizei count)
{
	if (context->CullFace_State == GL_TRUE && context->CurrentCullFace == GL_FRONT_AND_BACK)
		return 1;

	v_EnsureTransformState(context);   /* the combined matrix; no texgen here */
	d_FrameBegin(context);

	/* g_mglv3d_vb_gather = 1: positions have 3 components, so w is 1 and the
	 * real-w scan (which would read the vertex buffer) is skipped. */
	s_vbo = d;
	g_mglv3d_vb_gather = 1;
	gl_EmitPrimitiveV3DEx(context, s_seq, count, prim, GL_FALSE, count, NULL);
	g_mglv3d_vb_gather = 0;
	s_vbo = NULL;
	return d->rejected ? 0 : 1;
}

int d_DrawArraysVBO(GLcontext context, GLenum mode, GLint first, GLsizei count)
{
	d_vbo_draw d;
	UBYTE prim;

	if (!d_DirectPrim(mode, &count, &prim) || first < 0 || count <= 0)
		return 0;
	if (!d_DirectArrays(context, &d, first))
		return 0;
	/* Every vertex of the range must be in the buffers. */
	if ((ULONG)count - 1 > d.max_index)
		return 0;
	return d_DirectEmit(context, &d, prim, count);
}

/* `indices` is glDrawElements' own argument: an offset into the bound
 * element buffer. Indices outside the buffers' vertices read the last one
 * the attribute records allow (their maximum index), never past the copy. */
int d_DrawElementsVBO(GLcontext context, GLenum mode, GLsizei count, GLenum type, const GLvoid *indices)
{
	d_vbo_draw d;
	UBYTE prim;
	ULONG base, size;

	if (!context->ElementArrayBufferBinding)
		return 0;
	if (!d_DirectPrim(mode, &count, &prim) || count <= 0)
		return 0;
	if (!d_DirectArrays(context, &d, 0))
		return 0;
	if (!vbo_GpuIndices(context, type, (GLintptr)indices, count, &base, &size))
		return 0;
	d.idx_base   = base;
	d.idx_size   = size;
	d.idx_offset = (ULONG)indices;
	d.idx_type   = (type == GL_UNSIGNED_BYTE) ? v3d_INDEX_TYPE_8_BIT
	             : (type == GL_UNSIGNED_SHORT) ? v3d_INDEX_TYPE_16_BIT : v3d_INDEX_TYPE_32_BIT;
	d.nidx       = (ULONG)count;
	return d_DirectEmit(context, &d, prim, count);
}

/*
 * A BLENDED DRAW THE DIRECT PATH DOES NOT TAKE (GL_ARB_vertex_blend,
 * GL_ARB_matrix_palette): immediate mode, display lists, client arrays, any
 * weight or index type, every primitive. Each primitive becomes independent
 * points, lines or triangles in GL's vertex order, packed in the direct path's
 * layout into the frame's state memory, and d_DirectEmit draws them with the
 * skinned shaders. GL_FLAT gives a primitive's vertices its provoking colour.
 */
typedef struct
{
	GLint   at;                                 /* the first vertex the values apply to */
	GLfloat w[MGL_MAX_VERTEX_UNITS];
	GLubyte m[MGL_MAX_VERTEX_UNITS];
} d_skin_log;

typedef struct
{
	int (*fetch)(GLcontext context, int k, int slot, void *u);   /* NULL: VertexBuffer[k] as it is */
	void *u;
	const GLubyte *wbase, *ibase;               /* the weight and index arrays; NULL: not from an array */
	int log;                                    /* values not from an array come from the glBegin log */
} d_skin_src;

extern const GLubyte *vbo_DataAt(GLcontext context, GLuint name, GLintptr offset);   /* buffer.c */

/* palette.c, a weight or index call between glBegin and glEnd under
 * GL_VERTEX_BLEND_ARB: before the change (keeps the values glBegin began
 * with) and after it (the new values, from the next vertex on). */
void d_SkinLog(GLcontext context, int after)
{
	d_skin_log *l;

	if (!after)
	{
		if (context->SkinLogN == 0)
		{
			memcpy(context->SkinStartWeight, context->CurrentWeight, sizeof(context->SkinStartWeight));
			memcpy(context->SkinStartIndex, context->CurrentMatrixIndex, sizeof(context->SkinStartIndex));
		}
		return;
	}
	if (context->SkinLogN >= context->SkinLogCap)
	{
		GLint cap = context->SkinLogCap ? context->SkinLogCap * 2 : 64;
		d_skin_log *n = (d_skin_log *)malloc((size_t)cap * sizeof(d_skin_log));

		if (n == NULL)
			return;
		if (context->SkinLog != NULL)
		{
			memcpy(n, context->SkinLog, (size_t)context->SkinLogN * sizeof(d_skin_log));
			free(context->SkinLog);
		}
		context->SkinLog = n;
		context->SkinLogCap = cap;
	}
	l = (d_skin_log *)context->SkinLog + context->SkinLogN++;
	l->at = (GLint)context->VertexBufferPointer;
	memcpy(l->w, context->CurrentWeight, sizeof(l->w));
	memcpy(l->m, context->CurrentMatrixIndex, sizeof(l->m));
}

/* The context's end (context.c, after tex_FreeTextures). */
void d_SkinFree(GLcontext context)
{
	free(context->SkinLog);
	context->SkinLog = NULL;
	context->SkinLogN = context->SkinLogCap = 0;
}

/* Multi-byte array data honours MGL_ARRAY_TRANSFORMATIONS' little-endian
 * promise, as the gathers do (vertexarray.c, v_LoadU32). */
static ULONG d_SkinU32(const GLubyte *p, int le)
{
	ULONG v = *(const ULONG *)p;

	return le ? LE32(v) : v;
}

static ULONG d_SkinU16(const GLubyte *p, int le)
{
	UWORD v = *(const UWORD *)p;

	return le ? (ULONG)(((v >> 8) | (v << 8)) & 0xFFFF) : (ULONG)v;
}

static GLdouble d_SkinF64(const GLubyte *p, int le)
{
	union { GLubyte b[8]; GLdouble d; } v;
	int i;

	for (i = 0; i < 8; i++)
		v.b[i] = p[le ? 7 - i : i];
	return v.d;
}

/* Element e's weights as floats, with glWeight*vARB's integer conversions. */
static void d_SkinWeightsAt(GLcontext context, const GLubyte *base, int e, GLfloat *w)
{
	const int le = (context->VertexArrayPipeline == GL_FALSE);
	GLenum t = context->WeightArrayType;
	int n = context->WeightArraySize, i;
	int ts = (t == GL_BYTE || t == GL_UNSIGNED_BYTE) ? 1 : (t == GL_SHORT || t == GL_UNSIGNED_SHORT) ? 2
	       : (t == GL_DOUBLE) ? 8 : 4;
	const GLubyte *p = base + (size_t)e * (size_t)(context->WeightArrayStride ? context->WeightArrayStride : n * ts);

	for (i = 0; i < MGL_MAX_VERTEX_UNITS; i++, p += ts)
	{
		union { ULONG u; GLfloat f; } v;

		if (i >= n)
		{
			w[i] = 0.0f;
			continue;
		}
		switch (t)
		{
			case GL_BYTE:           w[i] = (2.0f * (GLfloat)*(const GLbyte *)p + 1.0f) / 255.0f; break;
			case GL_UNSIGNED_BYTE:  w[i] = (GLfloat)*p / 255.0f; break;
			case GL_SHORT:          w[i] = (2.0f * (GLfloat)(GLshort)d_SkinU16(p, le) + 1.0f) / 65535.0f; break;
			case GL_UNSIGNED_SHORT: w[i] = (GLfloat)d_SkinU16(p, le) / 65535.0f; break;
			case GL_INT:            w[i] = (GLfloat)((2.0 * (double)(GLint)d_SkinU32(p, le) + 1.0) / 4294967295.0); break;
			case GL_UNSIGNED_INT:   w[i] = (GLfloat)((double)d_SkinU32(p, le) / 4294967295.0); break;
			case GL_DOUBLE:         w[i] = (GLfloat)d_SkinF64(p, le); break;
			default:                v.u = d_SkinU32(p, le); w[i] = v.f; break;
		}
	}
}

/* Element e's palette indices; one past the palette reads 0, as glMatrixIndex*vARB. */
static void d_SkinIndicesAt(GLcontext context, const GLubyte *base, int e, GLubyte *m)
{
	const int le = (context->VertexArrayPipeline == GL_FALSE);
	GLenum t = context->MatrixIndexArrayType;
	int n = context->MatrixIndexArraySize, i;
	int ts = (t == GL_UNSIGNED_BYTE) ? 1 : (t == GL_UNSIGNED_SHORT) ? 2 : 4;
	const GLubyte *p = base + (size_t)e * (size_t)(context->MatrixIndexArrayStride ? context->MatrixIndexArrayStride : n * ts);

	for (i = 0; i < MGL_MAX_VERTEX_UNITS; i++, p += ts)
	{
		ULONG v;

		if (i >= n)
		{
			m[i] = 0;
			continue;
		}
		v = (t == GL_UNSIGNED_BYTE) ? (ULONG)*p : (t == GL_UNSIGNED_SHORT) ? d_SkinU16(p, le) : d_SkinU32(p, le);
		m[i] = (GLubyte)(v < MGL_MAX_PALETTE_MATRICES ? v : 0);
	}
}

/* Source vertex k, its weights and indices: from the arrays, else the glBegin
 * log (the last call at or before k), else the current values. */
static const MGLVertex *d_SkinVertex(GLcontext context, const d_skin_src *s, int k, int slot,
                                     GLfloat *w, GLubyte *m)
{
	const MGLVertex *v;
	int e = -1;

	if (s->fetch)
	{
		e = s->fetch(context, k, slot, s->u);
		v = &context->VertexBuffer[slot];
	}
	else
		v = &context->VertexBuffer[k];

	if (!s->wbase || !s->ibase)
	{
		const GLfloat *cw = context->CurrentWeight;
		const GLubyte *cm = context->CurrentMatrixIndex;

		if (s->log && context->SkinLogN > 0)
		{
			const d_skin_log *lg = (const d_skin_log *)context->SkinLog;
			int lo = 0, hi = context->SkinLogN - 1, f = -1;

			while (lo <= hi)
			{
				int mid = (lo + hi) >> 1;

				if (lg[mid].at <= k)
				{
					f = mid;
					lo = mid + 1;
				}
				else
					hi = mid - 1;
			}
			cw = (f >= 0) ? lg[f].w : context->SkinStartWeight;
			cm = (f >= 0) ? lg[f].m : context->SkinStartIndex;
		}
		if (!s->wbase)
			memcpy(w, cw, sizeof(GLfloat) * MGL_MAX_VERTEX_UNITS);
		if (!s->ibase)
			memcpy(m, cm, MGL_MAX_VERTEX_UNITS);
	}
	if (s->wbase)
		d_SkinWeightsAt(context, s->wbase, e, w);
	if (s->ibase)
		d_SkinIndicesAt(context, s->ibase, e, m);
	return v;
}

/* Primitive i of `mode` over n vertices, as an independent one: its vertices
 * into k[], its provoking vertex into *pk (GL's flat-shading vertex); returns
 * its vertex count, 0 past the last. Quads split along 0-2, keeping GL's order;
 * `last`: every primitive ending in its provoking vertex, in the same winding
 * (d_FlatLit's cuts), for a lit GL_FLAT draw's flat colour varyings. */
static int d_SkinPrim(GLenum mode, int n, int i, int *k, int *pk, int last)
{
	int q = i >> 1;

	switch (mode)
	{
		case GL_POINTS:
			if (i >= n) return 0;
			k[0] = *pk = i;
			return 1;
		case GL_LINES:
			if (i >= n / 2) return 0;
			k[0] = 2 * i; k[1] = *pk = 2 * i + 1;
			return 2;
		case GL_LINE_STRIP:
			if (i >= n - 1) return 0;
			k[0] = i; k[1] = *pk = i + 1;
			return 2;
		case GL_LINE_LOOP:
			if (n < 2 || i >= n) return 0;
			k[0] = i; k[1] = *pk = (i + 1 < n) ? i + 1 : 0;
			return 2;
		case GL_TRIANGLES:
			if (i >= n / 3) return 0;
			k[0] = 3 * i; k[1] = 3 * i + 1; k[2] = *pk = 3 * i + 2;
			return 3;
		case GL_TRIANGLE_STRIP:
			if (i >= n - 2) return 0;
			k[0] = (i & 1) ? i + 1 : i; k[1] = (i & 1) ? i : i + 1; k[2] = *pk = i + 2;
			return 3;
		case GL_TRIANGLE_FAN:
			if (i >= n - 2) return 0;
			k[0] = 0; k[1] = i + 1; k[2] = *pk = i + 2;
			return 3;
		case GL_POLYGON:
			if (i >= n - 2) return 0;
			k[0] = *pk = 0; k[1] = i + 1; k[2] = i + 2;
			if (last)
			{
				k[0] = i + 1; k[1] = i + 2; k[2] = 0;
			}
			return 3;
		case GL_QUADS:
			if (q >= n / 4) return 0;
			*pk = 4 * q + 3;
			k[0] = 4 * q; k[1] = 4 * q + ((i & 1) ? 2 : 1); k[2] = 4 * q + ((i & 1) ? 3 : 2);
			if (last)
			{
				k[0] = 4 * q + ((i & 1) ? 1 : 0); k[1] = 4 * q + ((i & 1) ? 2 : 1); k[2] = 4 * q + 3;
			}
			return 3;
		case GL_QUAD_STRIP:
			if (q >= (n - 2) / 2) return 0;
			*pk = 2 * q + 3;
			k[0] = 2 * q; k[1] = (i & 1) ? 2 * q + 3 : 2 * q + 1; k[2] = (i & 1) ? 2 * q + 2 : 2 * q + 3;
			if (last && (i & 1))
			{
				k[0] = 2 * q + 2; k[1] = 2 * q; k[2] = 2 * q + 3;
			}
			return 3;
	}
	return 0;
}

/* The colour as RGBA bytes, truncated as backend.fixed_color is (dlist.c). */
static void d_SkinColour(UBYTE *b, const MGLColor *c)
{
	const GLfloat f[4] = { c->r, c->g, c->b, c->a };
	int i;

	for (i = 0; i < 4; i++)
		b[i] = (UBYTE)(f[i] <= 0.0f ? 0 : f[i] >= 1.0f ? 255 : (int)(f[i] * 255.0f));
}

/* GL_FLAT's colours are already per vertex, so the chunk draws smooth. */
static int d_SkinEmit(GLcontext context, d_vbo_draw *d, UBYTE prim, int n)
{
	GLenum shade = context->ShadeModel;
	int ok;

	d->max_index = (ULONG)n - 1;
	context->ShadeModel = GL_SMOOTH;
	ok = d_DirectEmit(context, d, prim, n);
	context->ShadeModel = shade;
	return ok;
}

/* The same for the generated program (mglv3d_ExtEmitSkin), after
 * d_DirectEmit's preamble. Lit: GL_FLAT's colour varyings flat (its
 * primitives end in their provoking vertices), and GL_LIGHT_MODEL_TWO_SIDE's
 * culled passes for triangles (d_EmitTwoSided). */
static int d_SkinEmitExt(GLcontext context, d_vbo_draw *d, UBYTE prim, int n)
{
	GLenum shade = context->ShadeModel;
	int ok;

	if (context->CullFace_State == GL_TRUE && context->CurrentCullFace == GL_FRONT_AND_BACK)
		return 1;
	v_EnsureTransformState(context);
	d->max_index = (ULONG)n - 1;
	context->ShadeModel = GL_SMOOTH;
	g_mglv3d_flat_hw = (context->Lighting_State && shade == GL_FLAT) ? 1 : 0;
	if (context->Lighting_State && context->LightModelTwoSide && prim == V3D_PRIM_TRIANGLES)
		ok = d_EmitTwoSided(context, NULL, n, prim, GL_FALSE, n, NULL, 1, d);
	else
		ok = mglv3d_ExtEmitSkin(context, d, prim, n, n) ? 1 : 0;
	g_mglv3d_flat_hw = 0;
	context->ShadeModel = shade;
	return ok;
}

static int d_SkinWire(GLcontext context, const d_skin_src *s, int ws, int is, GLenum mode, int n,
                      const int **we);

/* One packed chunk out, the hardware's polygon mode (g_mglv3d_wire_hw)
 * set for it alone. */
static int d_SkinFlush(GLcontext context, d_vbo_draw *d, UBYTE prim, int o, int ext, int hwm)
{
	int ok;

	g_mglv3d_wire_hw = hwm;
	ok = ext ? d_SkinEmitExt(context, d, prim, o) : d_SkinEmit(context, d, prim, o);
	g_mglv3d_wire_hw = 0;
	return ok;
}

/* Primitive i of a blended draw: d_SkinPrim's, or for a wireframe (we, wn
 * indices, wper a primitive) its edge or point i, provoking its last vertex
 * as a line's does. */
static int d_SkinNext(GLenum mode, int n, int i, int *k, int *pk, int last, const int *we, int wn, int wper)
{
	int j;

	if (we == NULL)
		return d_SkinPrim(mode, n, i, k, pk, last);
	if ((i + 1) * wper > wn)
		return 0;
	for (j = 0; j < wper; j++)
		k[j] = we[i * wper + j];
	*pk = k[wper - 1];
	return wper;
}

/*
 * 1: drawn (or nothing to draw); 0: a shape the skinned shaders do not draw --
 * a texture q other than 1 -- which the caller draws unblended. Units, cube
 * maps, texture matrices, the env modes the built-in skinned shaders lack,
 * lighting, texgen, a real w (a four-component position array, or VBRealW:
 * the position packed as x,y,z,w) and a smooth point go to the generated
 * program (d_SkinEmitExt). A polygon in GL_LINE or GL_POINT mode is drawn as
 * d_DrawWireframe's edges or points, culled by its blended positions
 * (d_SkinWire); independent triangles in the hardware's polygon mode,
 * culled by the GPU (g_mglv3d_wire_hw).
 * fetch gathers source vertex k into VertexBuffer[slot] and returns its array
 * element; NULL takes VertexBuffer[k] as it is. log: values not from an array
 * come from the glBegin log.
 */
int d_SkinDraw(GLcontext context, GLenum mode, int n, int (*fetch)(GLcontext, int, int, void *), void *u, int log)
{
	V3DContext *backend = &context->backend;
	V3DTexture *t0, *t1;
	d_skin_src s;
	d_vbo_draw d;
	d_skin_units su;
	UBYTE prim, pcol[4];
	int textured, flat, per, cap, total, done = 0, o = 0, c = 0, i, j, nv, pk, k[3], drew = 0, ext, tw, lw, last;
	int lit = context->Lighting_State ? 1 : 0, rw, pw, wire, wn = 0, wper = 0, hwm;
	FLOAT *pos = NULL, *tex = NULL, *nrm = NULL, *wgt = NULL;
	UBYTE *col = NULL, *mix = NULL;
	const int *we = NULL;
	GLenum em;

	if (s_seq == NULL)
		return 0;
	/* A polygon in GL_LINE or GL_POINT mode: its edges as lines, or their
	 * first vertices as points (em, the primitive drawn). Independent
	 * triangles, every edge a boundary edge (d_BuildWireIndices), instead
	 * take the hardware's polygon mode (hwm), culled on the GPU -- but
	 * smooth points, whose disc needs real points. */
	wire = WIREFRAME_WANTED(context) && mode != GL_POINTS && mode != GL_LINES &&
	       mode != GL_LINE_STRIP && mode != GL_LINE_LOOP;
	hwm = (wire && mode == GL_TRIANGLES && !(context->CurPolygonMode == GL_POINT && context->PointSmooth_State))
	      ? ((context->CurPolygonMode == GL_POINT) ? 2 : 1) : 0;
	if (hwm)
		wire = 0;
	em = wire ? ((context->CurPolygonMode == GL_POINT) ? GL_POINTS : GL_LINES) : mode;
	/* VBRealW is w or q other than 1; the gathers store q = 1. */
	rw = fetch ? (context->ArrayPointer.vertexsize == 4) : (context->VBRealW != GL_FALSE);
	for (i = 0; rw && !fetch && i < n; i++)
		if (d_Bits(&context->VertexBuffer[i].q) != 0x3F800000UL)
			return 0;
	pw = rw ? 4 : 3;
	if (fetch && context->VertexBufferSize < 2)
		return 0;
	t0 = (context->Texture2D_State[0] == GL_TRUE) ? context->textureObjects[context->CurrentBinding] : NULL;
	if (t0 != NULL && t0->width == 0)
		t0 = NULL;
	t1 = (context->Texture2D_State[1] == GL_TRUE) ? context->textureObjects[context->VirtualBinding] : NULL;
	textured = (t0 != NULL);
	ext = mglv3d_ExtSkinUnits(context, &su, fetch == NULL && g_mglv3d_vb_gather == 0, n);
	if (lit || rw || (em == GL_POINTS && context->PointSmooth_State) || context->ExtTexDraw ||
	    (t1 != NULL && t1->width != 0) ||
	    (textured && (context->TexEnv[0] == GL_REPLACE || context->TexEnv[0] == GL_DECAL)))
		ext = 1;
	tw = ext ? su.tcw : 2;
	/* Lit, or texgen reading it: the normal a vertex, and lit colour
	 * material's colour. */
	lw = (lit || su.nn) ? 3 + ((lit && context->ColorMaterial_State) ? 4 : 0) : 0;

	memset(&s, 0, sizeof(s));
	s.fetch = fetch;
	s.u = u;
	s.log = log;
	if (fetch && context->WeightArray_State)
		s.wbase = context->WeightBuffer ? vbo_DataAt(context, context->WeightBuffer, (GLintptr)context->WeightArrayPointer)
		                                : (const GLubyte *)context->WeightArrayPointer;
	if (fetch && context->MatrixPalette_State && context->MatrixIndexArray_State)
		s.ibase = context->MatrixIndexBuffer ? vbo_DataAt(context, context->MatrixIndexBuffer, (GLintptr)context->MatrixIndexArrayPointer)
		                                     : (const GLubyte *)context->MatrixIndexArrayPointer;
	if (wire)
	{
		if (context->CullFace_State == GL_TRUE && context->CurrentCullFace == GL_FRONT_AND_BACK)
			return 1;
		wn = d_SkinWire(context, &s, s.wbase ? context->WeightArraySize : MGL_MAX_VERTEX_UNITS,
		                s.ibase ? context->MatrixIndexArraySize : MGL_MAX_VERTEX_UNITS, mode, n, &we);
		if (we == NULL)
			return 0;
		wper = (em == GL_POINTS) ? 1 : 2;
	}

	prim = (em == GL_POINTS) ? V3D_PRIM_POINTS
	     : (em == GL_LINES || em == GL_LINE_STRIP || em == GL_LINE_LOOP) ? V3D_PRIM_LINES : V3D_PRIM_TRIANGLES;
	per = (prim == V3D_PRIM_POINTS) ? 1 : (prim == V3D_PRIM_LINES) ? 2 : 3;
	flat = (context->ShadeModel == GL_FLAT);
	last = flat && lit;
	cap = (s_seq_size / 6) * 6;
	for (total = 0; (nv = d_SkinNext(mode, n, total, k, &pk, last, we, wn, wper)) > 0; total++)
		;
	total *= per;
	if (cap < 6)
		return 0;

	memset(&d, 0, sizeof(d));
	d.colour = 1;
	d.col_stride = 4;
	d.pos_stride = (ULONG)pw * 4;
	d.realw = rw;
	d.tex_stride = 8;
	d.skin = 1;
	d.wgt_stride = 16;
	d.mix_stride = 4;
	d.wsize = s.wbase ? context->WeightArraySize : MGL_MAX_VERTEX_UNITS;
	d.isize = s.ibase ? context->MatrixIndexArraySize : MGL_MAX_VERTEX_UNITS;
	d.ext = ext;
	d.ext_stride = (ULONG)tw * 4;
	d.ext_nrm_stride = (ULONG)lw * 4;
	d.ext_cm = (lw > 3);

	d_FrameBegin(context);
	for (i = 0; (nv = d_SkinNext(mode, n, i, k, &pk, last, we, wn, wper)) > 0; i++)
	{
		if (o + nv > c)
		{
			UBYTE *blk;

			if (o > 0)
			{
				if (!d_SkinFlush(context, &d, prim, o, ext, hwm))
					return drew;
				drew = 1;
				done += o;
			}
			c = (total - done < cap) ? total - done : cap;
			blk = (UBYTE *)v3d_cl_claim_fast(&context->device, &backend->state_mem[backend->build_slot],
			                                 &backend->state_buf[backend->build_slot], (ULONG)c * (ULONG)(24 + 4 * (pw + tw + lw)) + 16,
			                                 &backend->frame);
			if (blk == NULL)
				return drew;
			pos = (FLOAT *)(((ULONG)blk + 15) & ~15UL);
			tex = pos + pw * c;
			nrm = tex + tw * c;
			wgt = nrm + lw * c;
			col = (UBYTE *)(wgt + 4 * c);
			mix = col + 4 * c;
			d.pos = pos;
			d.tex = (textured && !ext) ? tex : NULL;
			d.ext_tex = tex;
			d.ext_nrm = lw ? nrm : NULL;
			d.col = col;
			d.wgt = wgt;
			d.mix = context->MatrixPalette_State ? mix : NULL;
			o = 0;
		}
		if (flat && !lit)
		{
			GLfloat w[MGL_MAX_VERTEX_UNITS];
			GLubyte m[MGL_MAX_VERTEX_UNITS];

			d_SkinColour(pcol, &d_SkinVertex(context, &s, pk, 1, w, m)->color);
		}
		for (j = 0; j < nv; j++, o++)
		{
			GLfloat w[MGL_MAX_VERTEX_UNITS];
			GLubyte m[MGL_MAX_VERTEX_UNITS];
			const MGLVertex *v = d_SkinVertex(context, &s, k[j], 0, w, m);
			int q;

			swap_float32_into(&pos[pw * o + 0], v->v.x);
			swap_float32_into(&pos[pw * o + 1], v->v.y);
			swap_float32_into(&pos[pw * o + 2], v->v.z);
			if (rw)
				swap_float32_into(&pos[pw * o + 3], v->v.w);
			if (ext)
				mglv3d_ExtSkinCoords(context, &su, v, k[j], &tex[tw * o]);
			else if (textured)
			{
				swap_float32_into(&tex[2 * o + 0], v->v.u0);
				swap_float32_into(&tex[2 * o + 1], v->v.v0);
			}
			if (lw)
				mglv3d_ExtSkinNormal(context, v, &nrm[lw * o], lw > 3);
			if (!lit && flat)
				memcpy(&col[4 * o], pcol, 4);
			else if (!lit)
				d_SkinColour(&col[4 * o], &v->color);
			for (q = 0; q < MGL_MAX_VERTEX_UNITS; q++)
			{
				swap_float32_into(&wgt[4 * o + q], w[q]);
				mix[4 * o + q] = m[q];
			}
		}
	}
	if (o > 0)
	{
		if (!d_SkinFlush(context, &d, prim, o, ext, hwm))
			return drew;
		drew = 1;
	}
	return (total == 0) ? 1 : drew;
}

/* GLEnd, under GL_VERTEX_BLEND_ARB: the primitive blended when its shape
 * allows (1), else 0 and GLEnd draws it unblended; the log is done either way. */
int d_SkinEnd(GLcontext context)
{
	int done = d_SkinDraw(context, context->CurrentPrimitive, (int)context->VertexBufferPointer, NULL, NULL, 1);

	context->SkinLogN = 0;
	return done;
}

/*
 * Points and lines under GL_FLAT with per-vertex colours (a vertex colour other
 * than the current colour, or lighting): a point takes its own colour, drawn
 * smooth -- one vertex, nothing to interpolate; a line segment its provoking
 * vertex's, the second of the segment (GL 1.1 table 2.8, the closing segment
 * of a loop vertex 0), which is the hardware's last: d_FlatHw. TRUE when it
 * drew the block. Callers test GL_FLAT and d_FlatWanted.
 */
static GLboolean d_FlatPointsLines(GLcontext context, UBYTE v3dprim, int count)
{
	MGLVertex *vb = context->VertexBuffer;
	GLenum shade;
	int i;

	if (count < 1)
		return GL_FALSE;
	if (!context->Lighting_State)
	{
		for (i = 0; i < count; i++)
			if (!d_SameColour(&vb[i].color, &context->CurrentColor))
				break;
		if (i >= count)
			return GL_FALSE;
	}
	if (v3dprim != V3D_PRIM_POINTS)
		return d_FlatHw(context, v3dprim, s_seq, count, NULL);
	shade = context->ShadeModel;
	context->ShadeModel = GL_SMOOTH;
	gl_EmitPrimitiveV3D(context, s_seq, count, V3D_PRIM_POINTS, GL_FALSE, count);
	context->ShadeModel = shade;
	return GL_TRUE;
}

/*
 * Points use the real V3D primitive (V3D_PRIM_POINTS) -- unlike the
 * original, which drew a degenerate right-triangle to simulate a point (a
 * Warp3D-era technique, not a hardware necessity here).
 */
void d_DrawPoints(GLcontext context)
{
	int count;

	D(("d_DrawPoints: entry, VertexBufferPointer=%ld\n", (LONG)context->VertexBufferPointer));

	if(context->VertexBufferPointer == 0)
		return;

	if(context->CullFace_State == GL_TRUE && context->CurrentCullFace == GL_FRONT_AND_BACK)
		return;

	/* Every point goes straight to hardware; nothing in this function reads
	 * bx/by/bz/bw. See d_DrawTriangles' own comment for what
	 * v_EnsureTransformState covers. */
	v_EnsureTransformState(context);

	d_FrameBegin(context);

	count = d_SeqCount(context);
	D(("d_DrawPoints: emitting batch of %ld points\n", (LONG)count));
	if (context->ShadeModel == GL_FLAT && d_FlatWanted(context)
	    && d_FlatPointsLines(context, V3D_PRIM_POINTS, count))
		return;
	gl_EmitPrimitiveV3D(context, s_seq, count, V3D_PRIM_POINTS, GL_FALSE, count);
}

/*
 * GL_LINES -- the same shape as d_DrawTriangles, per-pair instead of
 * per-triple: each pair is a V3D_PRIM_LINES primitive, and the whole
 * glBegin/glEnd block goes out in one call (see the batching comment above
 * s_seq).
 */
void d_DrawLines(GLcontext context)
{
	int count;

	D(("d_DrawLines: entry, VertexBufferPointer=%ld\n", (LONG)context->VertexBufferPointer));

	if(context->VertexBufferPointer < 2)
		return;

	if(context->CullFace_State == GL_TRUE && context->CurrentCullFace == GL_FRONT_AND_BACK)
		return;

	/* Every line goes straight to hardware; nothing in this function reads
	 * bx/by/bz/bw. See d_DrawTriangles' own comment for what
	 * v_EnsureTransformState covers. */
	v_EnsureTransformState(context);

	d_FrameBegin(context);

	/* Whole pairs only: a trailing single vertex draws nothing, as GL says. */
	count = d_SeqCount(context) & ~1;
	D(("d_DrawLines: emitting batch of %ld unclipped lines (%ld vertices)\n",
	   (LONG)(count/2), (LONG)count));
	if (context->ShadeModel == GL_FLAT && d_FlatWanted(context)
	    && d_FlatPointsLines(context, V3D_PRIM_LINES, count))
		return;
	gl_EmitPrimitiveV3D(context, s_seq, count, V3D_PRIM_LINES, GL_FALSE, count);
}

/*
 * glPolygonMode GL_LINE / GL_POINT, decomposed on the CPU.
 *
 * WHY NOT THE HARDWARE. V3D's CFG_BITS carry
 * direct3d_wireframe_triangles_mode, and MESA drives it straight from
 * glPolygonMode -- but V3D has NO quad or polygon primitive, so a quad or a
 * GL_POLYGON is triangulated before it is rasterized and that bit outlines
 * every TRIANGLE edge. GL draws a polygon's BOUNDARY edges and says the ones a
 * triangulation invented must not appear. With the bit set, a quad, a strip and
 * a fan each show their diagonal. Only GL_TRIANGLES is correct that way. MESA
 * reaches conformance the same way this does, in draw_pipe_unfilled.c:
 * decompose, and emit an edge only where the triangulation marked a boundary.
 *
 * STRUCTURE. Each primitive is walked a TRIANGLE at a time, and each triangle
 * says which of its three edges are real boundary edges -- the equivalent of
 * MESA's DRAW_PIPE_EDGE_FLAG_n, and it belongs to the decomposition, not to the
 * vertex, so it costs no MGLVertex field and breaks no client ABI. Facing is
 * decided per triangle at the same point, because the edges are emitted as
 * V3D_PRIM_LINES and a line carries no winding for the hardware to cull by.
 *
 * glEdgeFlag is still NOT honoured: that one IS per vertex and would need the
 * MGLVertex field. GL's default is GL_TRUE, every edge a boundary, so a program
 * that never sets edge flags sees exactly what GL specifies.
 */
static int *s_wire = NULL;
static int  s_wire_pairs = 0;

/* A blended draw's wireframe (d_SkinWire): while set, the facing test reads
 * each vertex from this source, blended as the skinned shaders blend it,
 * the weight array s_wire_ws wide and the index array s_wire_is. */
static const d_skin_src *s_wire_skin = NULL;
static int s_wire_ws, s_wire_is;

void d_FreeWire(void)
{
	if (s_wire)
		free(s_wire);
	s_wire = NULL;
	s_wire_pairs = 0;
}

/*
 * SEVERAL CONTEXTS: the shell calls this before the first call of a context
 * other than the one whose calls ran last (under its library lock, so no two
 * contexts run in the core at once).
 *
 * The per-draw memos in this file (s_dd, s_texcache, s_srec, s_defattr, s_vum,
 * s_rectm, s_colm, s_fogm, s_lockpos, the transform-feedback dedup) remember
 * what was already written into "the" control list and state buffer. Most are
 * keyed on g_v3d_cl_generation and the state buffer's start, which differ
 * between contexts in practice; this makes a stale hit impossible rather than
 * unlikely. Invalidated, not reset by bumping the generation -- see
 * gl_InvalidateTexStateCache for why a bump would swallow a re-emit. Each memo
 * just recomputes on the next draw, and the dedup re-emits its packets.
 *
 * ONE RENDER IN FLIGHT, AND IT IS THE RUNNING CONTEXT'S. A fullscreen present
 * leaves its render running until that context's next frame; the next
 * context's present would then read the V3D's one render-frame counter while
 * that render is still going, its wait would succeed on the OTHER context's
 * completion, and it would unlock its bitmap and recycle parked textures and
 * spill blocks its own render still reads (and the submit task's interrupt
 * clear could swallow the other job's out-of-memory bit). So the outgoing
 * context's render is collected first -- a busy wait plus a release claimed
 * under Forbid, safe from the calling task. Several contexts lose the
 * CPU/GPU overlap across a switch; one context loses nothing.
 *
 * Values that are per context in meaning but global in storage travel with
 * the context: the frame number textures are stamped with (renaming decides
 * on it), the render-wait bound (scaled to the context's size; set by
 * whichever context was made or resized last), and dlist.c's lists, names
 * and list being compiled. With to == NULL (before a create) the list state
 * is left empty.
 */
/*
 * After an extended draw (drawext.c), which sends its state packets itself:
 * the dedup cache no longer knows what the GPU has, so the next variant draw
 * sends everything -- the reset mglv3d_ContextSwitch makes, for the same
 * reason, without the context's own caches.
 */
void mglv3d_ExtForget(void)
{
	s_dd.gen  = 0xFFFFFFFFUL;
	s_flat_fs = 1;
	s_tf_gen  = g_v3d_cl_generation;
	s_tf_prim = -1;
}

void mglv3d_ContextSwitch(GLcontext from, GLcontext to)
{
	extern void dl_SwapContext(GLcontext from, GLcontext to);   /* dlist.c */
	extern void MGLFlushPendingRender(GLcontext context);        /* context.c */
	extern v3d_u32 g_v3d_cl_generation;
	extern v3d_u32 g_v3d_render_timeout_iterations;              /* v3d_submit_timeout.c */
	int i;

	if (from && from->backend.render_pending)
		MGLFlushPendingRender(from);

	s_dd.gen = 0xFFFFFFFFUL;
	/* The flat-shade flags live in each context's own control list, but
	 * whether a draw must sync them is one global: the incoming context may
	 * still have flags set in its pass while the outgoing one cleared the
	 * global. Its next draw syncs them (s_dd above no longer vouches). */
	s_flat_fs = 1;
	for (i = 0; i < D_TEXCACHE_SIZE; i++)
		s_texcache[i].tex = NULL;
	s_srec.valid    = 0;
	s_defattr.valid = 0;
	s_vum.valid     = 0;
	s_rectm.valid   = 0;
	s_colm.valid    = 0;
	s_fogm.valid    = 0;
	s_lockpos.buf   = NULL;
	s_lockpos.gen   = 0xFFFFFFFFUL;
	s_tf_gen        = g_v3d_cl_generation;   /* "this pass, no primitive yet": */
	s_tf_prim       = -1;                    /* the next draw re-emits the specs */

	if (from)
		from->V3DFrameNumber = g_mglv3d_frame_number;
	if (to)
	{
		g_mglv3d_frame_number = (to->V3DFrameNumber != 0) ? to->V3DFrameNumber : 1;
		g_v3d_render_timeout_iterations =
			((v3d_u32)to->backend.width * (v3d_u32)to->backend.height) >> 2;
	}
	dl_SwapContext(from, to);
}

/* Room for `pairs` edges of two indices each; grown and kept, like s_seq. */
static int *d_WireRoom(int pairs)
{
	if (pairs > s_wire_pairs)
	{
		int *p = (int *)realloc(s_wire, sizeof(int) * 2 * pairs);
		if (!p)
			return NULL;
		s_wire = p;
		s_wire_pairs = pairs;
	}
	return s_wire;
}

/*
 * GL_POINT mode, from the very same decomposition GL_LINE uses. GL 1.1 3.5.4
 * draws a point at each vertex that BEGINS a boundary edge, so the edge list
 * already is the answer -- take the first index of every pair, in place. A
 * closed polygon begins exactly one boundary edge per boundary vertex, so no
 * deduplication is needed, and the facing decision and the suppressed
 * triangulation diagonals both come along from d_BuildWireIndices.
 */
static int d_WireEdgesToPoints(int count)
{
	int i, n = 0;

	for (i = 0; i < count; i += 2)
		s_wire[n++] = s_wire[i];

	return n;
}

/* Source vertex k of a blended wireframe in clip space, as the skinned
 * shaders make it (d_SkinUniforms): w_k = a_k w_in_k + b_k (1 - c . w_in),
 * three rows of each matrix times (x,y,z,w), the eye w the weights' sum
 * times w, then the projection. */
static void d_SkinClip(GLcontext context, int k, float *c)
{
	const Matrix *P = CurrentP;
	GLfloat w[MGL_MAX_VERTEX_UNITS], wk[MGL_MAX_VERTEX_UNITS], s = 0.0f, e[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
	GLubyte m[MGL_MAX_VERTEX_UNITS];
	const MGLVertex *v = d_SkinVertex(context, s_wire_skin, k, 0, w, m);
	int n = context->ActiveVertexUnits, ws = s_wire_ws, j, r;
	int su = (context->WeightSumUnity_State && ws < MGL_MAX_VERTEX_UNITS);

	for (j = 0; su && j < ws; j++)
		s += w[j];
	for (j = 0; j < MGL_MAX_VERTEX_UNITS; j++)
		wk[j] = ((j < n && j < ws) ? w[j] : 0.0f) + ((su && j == ws && ws < n) ? 1.0f - s : 0.0f);
	for (j = 0; j < MGL_MAX_VERTEX_UNITS; j++)
	{
		int i = context->MatrixPalette_State
		      ? ((j < s_wire_is ? m[j] : context->CurrentMatrixIndex[j]) & 63) : j;
		const Matrix *M = p_UnitMatrix(context, i, i);

		for (r = 0; r < 3; r++)
			e[r] += wk[j] * (M->v[r] * v->v.x + M->v[4 + r] * v->v.y + M->v[8 + r] * v->v.z + M->v[12 + r] * v->v.w);
		e[3] += wk[j] * v->v.w;
	}
	for (r = 0; r < 4; r++)
		c[r] = P->v[r] * e[0] + P->v[4 + r] * e[1] + P->v[8 + r] * e[2] + P->v[12 + r] * e[3];
}

/*
 * Is this triangle culled? The hardware normally answers this from the winding
 * of a TRIANGLE primitive, which the line batch below is not, so it is
 * answered here instead -- three vertices through CombinedMatrix (the same
 * ModelView*Projection the vertex shader is handed) and the sign of the
 * projected area. Three transforms per triangle, on wireframe draws only.
 *
 * Conservative: a vertex at or behind the eye plane makes the projected winding
 * meaningless, so the triangle is KEPT rather than culled on a bad sign.
 * A blended draw's vertex (s_wire_skin) is blended first, d_SkinClip.
 */
static GLboolean d_WireCulled(GLcontext context, int ia, int ib, int ic)
{
	const GLfloat *m = context->CombinedMatrix.v;
	const MGLVertex *vb = context->VertexBuffer;
	float px[3], py[3], pw[3];
	float area;
	int k, idx[3];

	if (context->CullFace_State != GL_TRUE)
		return GL_FALSE;
	if (context->CurrentCullFace == GL_FRONT_AND_BACK)
		return GL_TRUE;

	idx[0] = ia; idx[1] = ib; idx[2] = ic;
	for (k = 0; k < 3; k++)
	{
		if (s_wire_skin)
		{
			float c[4];

			d_SkinClip(context, idx[k], c);
			px[k] = c[0];
			py[k] = c[1];
			pw[k] = c[3];
		}
		else
		{
			const MGLVertex *v = &vb[idx[k]];

			px[k] = v->v.x*m[OF_11] + v->v.y*m[OF_12] + v->v.z*m[OF_13] + v->v.w*m[OF_14];
			py[k] = v->v.x*m[OF_21] + v->v.y*m[OF_22] + v->v.z*m[OF_23] + v->v.w*m[OF_24];
			pw[k] = v->v.x*m[OF_41] + v->v.y*m[OF_42] + v->v.z*m[OF_43] + v->v.w*m[OF_44];
		}

		if (pw[k] <= 0.0f)
			return GL_FALSE;
	}

	for (k = 0; k < 3; k++)
	{
		px[k] /= pw[k];
		py[k] /= pw[k];
	}

	area = (px[1] - px[0]) * (py[2] - py[0]) - (px[2] - px[0]) * (py[1] - py[0]);
	if (area == 0.0f)
		return GL_FALSE;

	if ((context->CurrentFrontFace == GL_CCW) ? (area > 0.0f) : (area < 0.0f))
		return (context->CurrentCullFace == GL_FRONT) ? GL_TRUE : GL_FALSE;

	return (context->CurrentCullFace == GL_BACK) ? GL_TRUE : GL_FALSE;
}

#define WIRE_EDGE(a,b) do { e[w*2] = (a); e[w*2+1] = (b); w++; } while (0)

/*
 * One triangle's contribution: its three edges, each emitted only if the
 * decomposition marked it a boundary AND the triangle survives culling.
 */
#define WIRE_TRI(a,b,c,e0,e1,e2)                                   \
	do {                                                           \
		if (!d_WireCulled(context, (a), (b), (c)))                 \
		{                                                          \
			if (e0) WIRE_EDGE((a), (b));                           \
			if (e1) WIRE_EDGE((b), (c));                           \
			if (e2) WIRE_EDGE((c), (a));                           \
		}                                                          \
	} while (0)

/* Returns the index COUNT (pairs * 2). No primitive yields more than one edge
 * per vertex once interior edges are dropped, plus a few for the closing ones.
 * `prim` is passed rather than read from CurrentPrimitive, which
 * GLDrawArrays/GLDrawElements never set. */
static int d_BuildWireIndices(GLcontext context, int prim, int n)
{
	int *e;
	int  i, w = 0;

	e = d_WireRoom(n + 8);
	if (!e)
		return 0;

	switch (prim)
	{
		case GL_TRIANGLES:
			/* Independent: every edge is a boundary edge. */
			for (i = 0; i + 2 < n; i += 3)
				WIRE_TRI(i, i+1, i+2, 1, 1, 1);
			break;

		case GL_QUADS:
			/* Each quad is its own 2-triangle fan; the spoke (i, i+2) is
			 * interior and belongs to neither triangle's boundary. */
			for (i = 0; i + 3 < n; i += 4)
			{
				WIRE_TRI(i,   i+1, i+2, 1, 1, 0);
				WIRE_TRI(i,   i+2, i+3, 0, 1, 1);
			}
			break;

		case GL_TRIANGLE_STRIP:
			/* Triangle k is (k, k+1, k+2). It shares (k+1, k+2) with the
			 * next, so that edge is boundary only on the LAST triangle, and
			 * (k, k+1) only on the first. The rung (k+2, k) always is. */
			for (i = 0; i + 2 < n; i++)
				WIRE_TRI(i, i+1, i+2, (i == 0), (i + 3 >= n), 1);
			break;

		case GL_TRIANGLE_FAN:
		case GL_POLYGON:
			/* Triangle k is (0, k+1, k+2). The spokes (0, k+1) are interior
			 * except the first, and (k+2, 0) except on the last triangle;
			 * the rim (k+1, k+2) always is. For GL_POLYGON that leaves
			 * exactly the polygon's own perimeter. */
			for (i = 0; i + 2 < n; i++)
				WIRE_TRI(0, i+1, i+2, (i == 0), 1, (i + 3 >= n));
			break;

		case GL_QUAD_STRIP:
		{
			/* Quad k is (2k, 2k+1, 2k+3, 2k+2) in perimeter order and shares
			 * the rung (2k+2, 2k+3) with the next, so only the two end rungs
			 * and the sides survive. */
			int m = n & ~1;                 /* whole vertex pairs only */

			for (i = 0; i + 3 < m; i += 2)
			{
				WIRE_TRI(i,   i+1, i+3, (i == 0), 1, 0);
				WIRE_TRI(i,   i+3, i+2, 0, (i + 4 >= m), 1);
			}
			break;
		}

		default:
			return 0;
	}

	return w * 2;
}

/* A blended draw's wireframe (d_SkinDraw): d_DrawWireframe's decomposition
 * of `mode` over n source vertices, each triangle culled by its blended
 * positions; its edges in pairs, or GL_POINT mode's points, in *we.
 * Returns the index count. */
static int d_SkinWire(GLcontext context, const d_skin_src *s, int ws, int is, GLenum mode, int n,
                      const int **we)
{
	int count;

	s_wire_skin = s;
	s_wire_ws = ws;
	s_wire_is = is;
	count = d_BuildWireIndices(context, (int)mode, n);
	s_wire_skin = NULL;
	if (count > 0 && context->CurPolygonMode == GL_POINT)
		count = d_WireEdgesToPoints(count);
	*we = s_wire;
	return count;
}

/*
 * The LOCKED/indexed path's wireframe. glquake draws its world surfaces this
 * way -- glLockArrays plus an index list per texture and lightmap -- so without
 * this, gl_wireframe changes nothing on screen except the few surfaces that
 * take another route.
 *
 * Always GL_TRIANGLES here, so every edge is a boundary edge and there is no
 * triangulation to see through; the work is reading the caller's index array
 * rather than assuming 0..n-1. Facing is still decided per triangle, since
 * these go out as lines too.
 */
static int d_WireIndexAt(GLenum type, const GLvoid *indices, int i)
{
	switch (type)
	{
		case GL_UNSIGNED_BYTE:  return (int)((const GLubyte  *)indices)[i];
		case GL_UNSIGNED_SHORT: return (int)((const GLushort *)indices)[i];
		case GL_UNSIGNED_INT:
		default:                return (int)((const GLuint   *)indices)[i];
	}
}

static void d_DrawWireframeLocked(GLcontext context, int nidx, GLenum type,
                                  const GLvoid *indices, int first)
{
	int *e;
	int  i, w = 0;

	if (nidx < 3)
		return;

	e = d_WireRoom(nidx + 8);
	if (!e)
		return;

	v_EnsureTransformState(context);
	d_FrameBegin(context);

	/* `first` is the VERTEX number gathered into slot 0 (the emitter rebases
	 * every index by it), not a position in the index array: the triangles are
	 * indices[0..nidx), and slot = index - first. Position first + i with the
	 * raw index as a slot is right only for a lock from 0; any other first
	 * reads past the caller's array and joins wrong slots. */
	for (i = 0; i + 2 < nidx; i += 3)
	{
		int a = d_WireIndexAt(type, indices, i) - first;
		int b = d_WireIndexAt(type, indices, i + 1) - first;
		int c = d_WireIndexAt(type, indices, i + 2) - first;

		if (d_WireCulled(context, a, b, c))
			continue;

		WIRE_EDGE(a, b);
		WIRE_EDGE(b, c);
		WIRE_EDGE(c, a);
	}

	if (w == 0)
		return;

	if (context->CurPolygonMode == GL_POINT)
	{
		int np = d_WireEdgesToPoints(w * 2);
		D(("d_DrawWireframeLocked: emitting %ld boundary points\n", (LONG)np));
		gl_EmitPrimitiveV3D(context, s_wire, np, V3D_PRIM_POINTS, GL_FALSE, np);
		return;
	}

	D(("d_DrawWireframeLocked: emitting %ld boundary edges\n", (LONG)w));
	gl_EmitPrimitiveV3D(context, s_wire, w * 2, V3D_PRIM_LINES, GL_FALSE, w * 2);
}

/* WIREFRAME_WANTED for the array paths (vertexarray.c, vertexelements.c),
 * which must keep quads whole when it holds -- see their GL_QUADS branches. */
int d_WireframeWanted(GLcontext context)
{
	return WIREFRAME_WANTED(context) ? 1 : 0;
}

/*
 * Entered from the top of each polygon d_Draw*, which passes its own primitive
 * -- so immediate mode, the array paths and a display-list replay all reach it,
 * and a replayed list picks up the polygon mode in force at REPLAY time, as GL
 * requires, rather than the one captured with it.
 */
void d_DrawWireframe(GLcontext context, int prim)
{
	int count;

	D(("d_DrawWireframe: entry, prim=%ld VertexBufferPointer=%ld\n",
	   (LONG)prim, (LONG)context->VertexBufferPointer));

	if (context->VertexBufferPointer < 2)
		return;

	if (context->CullFace_State == GL_TRUE && context->CurrentCullFace == GL_FRONT_AND_BACK)
		return;

	/* Same preamble as d_DrawLines -- see d_DrawTriangles' comment for what
	 * v_EnsureTransformState covers. */
	v_EnsureTransformState(context);

	d_FrameBegin(context);

	count = d_BuildWireIndices(context, prim, d_SeqCount(context));
	if (count < 2)
		return;

	if (context->CurPolygonMode == GL_POINT)
	{
		count = d_WireEdgesToPoints(count);
		D(("d_DrawWireframe: emitting %ld boundary points\n", (LONG)count));
		gl_EmitPrimitiveV3D(context, s_wire, count, V3D_PRIM_POINTS, GL_FALSE, count);
		return;
	}

	D(("d_DrawWireframe: emitting %ld boundary edges\n", (LONG)(count/2)));
	gl_EmitPrimitiveV3D(context, s_wire, count, V3D_PRIM_LINES, GL_FALSE, count);
}

/*
 * GL_LINE_STRIP / GL_LINE_LOOP -- not a port. d_DrawLineStrip is a true
 * no-op ({} with no body at all) in the ORIGINAL MiniGL (MiniGL/src/draw.c),
 * mapped to BOTH
 * GL_LINE_STRIP and GL_LINE_LOOP's glBegin dispatch and never implemented
 * for either, so there is no reference behaviour to port.
 *
 * V3D_PRIM_LINELOOP/V3D_PRIM_LINESTRIP are both native V3D primitives
 * (v3d_hw.h's own V3D_PRIM_* enum, same file as V3D_PRIM_TRIANGLEFAN/STRIP)
 * -- the same "no CPU-side decomposition needed" situation as triangle
 * fans/strips, and unlike GL_QUADS/GL_QUAD_STRIP, which have no direct V3D
 * equivalent at all. The whole strip or loop is one single native draw
 * call.
 */
void d_DrawLineStrip(GLcontext context)
{
	int count;

	D(("d_DrawLineStrip: entry, VertexBufferPointer=%ld\n", (LONG)context->VertexBufferPointer));

	if (context->VertexBufferPointer < 2)
		return;

	if (context->CullFace_State == GL_TRUE && context->CurrentCullFace == GL_FRONT_AND_BACK)
		return;

	/* There is no per-segment fallback: hardware clips a whole LINESTRIP
	 * primitive correctly, the same native-primitive hardware clipping
	 * TRIANGLEFAN/TRIANGLESTRIP rely on, so the single native call is
	 * unconditional. See d_DrawTriangles' own comment for what
	 * v_EnsureTransformState covers. */
	v_EnsureTransformState(context);

	d_FrameBegin(context);

	count = d_SeqCount(context);
	if (context->ShadeModel == GL_FLAT && d_FlatWanted(context)
	    && d_FlatPointsLines(context, V3D_PRIM_LINESTRIP, count))
		return;
	gl_EmitPrimitiveV3D(context, s_seq, count, V3D_PRIM_LINESTRIP, GL_FALSE, count);
}

/*
 * GL_LINE_LOOP -- same as d_DrawLineStrip above (see its own comment), with
 * one extra closing segment (last vertex back to vertex 0). The hardware
 * primitive itself draws that extra segment: that is the whole difference
 * between V3D_PRIM_LINESTRIP and V3D_PRIM_LINELOOP.
 */
void d_DrawLineLoop(GLcontext context)
{
	int count;

	D(("d_DrawLineLoop: entry, VertexBufferPointer=%ld\n", (LONG)context->VertexBufferPointer));

	if (context->VertexBufferPointer < 2)
		return;

	if (context->CullFace_State == GL_TRUE && context->CurrentCullFace == GL_FRONT_AND_BACK)
		return;

	/* Same as d_DrawLineStrip just above -- hardware clips a whole LINELOOP
	 * primitive correctly, so the single native call is unconditional. */
	v_EnsureTransformState(context);

	d_FrameBegin(context);

	count = d_SeqCount(context);
	if (context->ShadeModel == GL_FLAT && d_FlatWanted(context)
	    && d_FlatPointsLines(context, V3D_PRIM_LINELOOP, count))
		return;
	gl_EmitPrimitiveV3D(context, s_seq, count, V3D_PRIM_LINELOOP, GL_FALSE, count);
}

/*
 * Fans and strips. V3D_PRIM_TRIANGLEFAN/V3D_PRIM_TRIANGLESTRIP are both
 * native V3D primitives (v3d_hw.h's own V3D_PRIM_* enum) -- unlike
 * GL_QUADS/GL_QUAD_STRIP, which have no direct V3D equivalent and need real
 * triangle decomposition. gl_EmitPrimitiveV3D takes a primType, so a fan or
 * strip needs nothing beyond a sequential index array and the right mode:
 * the whole buffer is one draw call, with no CPU-side outcode analysis.
 * Hardware clips and culls a whole TRIANGLEFAN primitive correctly,
 * per-triangle.
 */
void d_DrawTriangleFan(GLcontext context)
{
	static int s_trace_calls = 0;
	int trace = (s_trace_calls < 5);
	int i;
	int count;
	GLenum prim;

	/* GL_POLYGON and MGL_FLATFAN route here too and share the fan case. */
	if (WIREFRAME_WANTED(context)) { d_DrawWireframe(context, GL_TRIANGLE_FAN); return; }


	if (trace) s_trace_calls++;

	D(("d_DrawTriangleFan: entry, VertexBufferPointer=%ld\n", (LONG)context->VertexBufferPointer));
	if (trace) D(("d_DrawTriangleFan: entry, VertexBufferPointer=%ld\n", (LONG)context->VertexBufferPointer));

	if(context->VertexBufferPointer < 3)
	{
		if (trace) D(("d_DrawTriangleFan: too few vertices (%ld < 3) -- discarding\n", (LONG)context->VertexBufferPointer));
		return;
	}

	if(context->CullFace_State == GL_TRUE && context->CurrentCullFace == GL_FRONT_AND_BACK)
	{
		if (trace) D(("d_DrawTriangleFan: CullFace_State GL_FRONT_AND_BACK -- discarding\n"));
		return;
	}

	/* MGL_FLATFAN gets identical treatment to GL_TRIANGLE_FAN/GL_POLYGON
	 * here -- no special-casing, no window-space-pixel bypass, the same
	 * use_clip_space=GL_FALSE emit below. See d_DrawTriangles' own comment
	 * for what v_EnsureTransformState covers. */
	v_EnsureTransformState(context);

	/* GL_CULL_FACE: a whole fan submitted as ONE V3D_PRIM_TRIANGLEFAN call
	 * still gets per-triangle winding tested by the GPU's own primitive
	 * setup engine, using the already-wired CfgBits effp/erfp/cp cull
	 * config -- same real hardware cull this project already relies on
	 * for GL_TRIANGLES/GL_QUADS. A fan has no winding-alternation
	 * convention to worry about (every fan triangle shares the hub and
	 * is wound consistently by construction), so nothing extra is
	 * needed here. */

	d_FrameBegin(context);

	count = d_SeqCount(context);

	if (trace) D(("d_DrawTriangleFan: emitting, count=%ld Texture2D[0]=%ld Texture2D[1]=%ld ActiveTexture=%ld CurrentBinding=%lu\n",
	   (LONG)context->VertexBufferPointer, (LONG)context->Texture2D_State[0], (LONG)context->Texture2D_State[1],
	   (LONG)context->ActiveTexture, (ULONG)context->CurrentBinding));

	/* Per-vertex .bx/.by/.bz/.bw and unit-0 texcoords, bounded by the same
	 * `trace` (first 5 calls) guard already used above, not a per-frame
	 * cost. */
	if (trace)
	{
		for (i = 0; i < context->VertexBufferPointer; i++)
		{
			MGLVertex *vv = &context->VertexBuffer[i];
			D(("d_DrawTriangleFan: vert %ld bx=%ld by=%ld bz=%ld bw=%ld u=%ld v=%ld (x1000)\n",
			   (LONG)i, (LONG)(vv->bx*1000.0f), (LONG)(vv->by*1000.0f),
			   (LONG)(vv->bz*1000.0f), (LONG)(vv->bw*1000.0f),
			   (LONG)(vv->v.u0*1000.0f), (LONG)(vv->v.v0*1000.0f)));
		}
	}

	if (context->ShadeModel == GL_FLAT && d_FlatWanted(context))
	{
		prim = g_mglv3d_flat_mode ? (GLenum)g_mglv3d_flat_mode : context->CurrentPrimitive;
		if ((prim == GL_POLYGON || prim == GL_TRIANGLE_FAN)
		    && d_FlatDraw(context, prim, count, V3D_PRIM_TRIANGLEFAN))
			return;
	}
	gl_EmitPrimitiveV3D(context, s_seq, count, V3D_PRIM_TRIANGLEFAN, GL_FALSE, count);
}

/*
 * The whole strip is one V3D_PRIM_TRIANGLESTRIP draw call, with no CPU-side
 * outcode analysis: hardware clips and culls it correctly per-triangle,
 * including the alternating-winding correction -- see the GL_CULL_FACE
 * comment below.
 */
void d_DrawTriangleStrip(GLcontext context)
{
	int count;
	GLenum prim;

	if (WIREFRAME_WANTED(context)) { d_DrawWireframe(context, GL_TRIANGLE_STRIP); return; }


	D(("d_DrawTriangleStrip: entry, VertexBufferPointer=%ld\n", (LONG)context->VertexBufferPointer));

	if(context->VertexBufferPointer < 3)
		return;

	if(context->CullFace_State == GL_TRUE && context->CurrentCullFace == GL_FRONT_AND_BACK)
		return;

	/* MGL_FLATSTRIP gets identical treatment to GL_TRIANGLE_STRIP here --
	 * no window-space-bypass branch, same as MGL_FLATFAN in
	 * d_DrawTriangleFan. Nothing in this function reads bx/by/bz/bw. See
	 * d_DrawTriangles' own comment for what v_EnsureTransformState covers. */
	v_EnsureTransformState(context);

	/* GL_CULL_FACE: relies on V3D_PRIM_TRIANGLESTRIP's own hardware
	 * primitive-assembly decomposing the strip into triangles with the
	 * standard GL alternating-winding correction already applied (even i:
	 * (i,i+1,i+2); odd i: (i+1,i,i+2)) before the per-triangle cull test
	 * (CfgBits effp/erfp/cp) runs -- i.e. that a native strip primitive
	 * culls as one CONSISTENTLY-wound ribbon, not as independent triangles
	 * whose raw index order alternates in apparent winding every other
	 * triangle. */

	d_FrameBegin(context);

	count = d_SeqCount(context);

	if (context->ShadeModel == GL_FLAT && d_FlatWanted(context))
	{
		prim = g_mglv3d_flat_mode ? (GLenum)g_mglv3d_flat_mode : context->CurrentPrimitive;
		if ((prim == GL_TRIANGLE_STRIP || prim == GL_QUAD_STRIP)
		    && d_FlatDraw(context, prim, count, V3D_PRIM_TRIANGLESTRIP))
			return;
	}
	gl_EmitPrimitiveV3D(context, s_seq, count, V3D_PRIM_TRIANGLESTRIP, GL_FALSE, count);
}

/*
 * GL_QUADS/GL_QUAD_STRIP have no direct V3D primitive -- but the original
 * never decomposed a quad into two independent triangles either: it called
 * W3D_DrawTriFanV with vertexcount=4 (a quad IS a 2-triangle fan once its
 * 4 vertices are in perimeter order). V3D_PRIM_TRIANGLEFAN is a native V3D
 * primitive, so each quad is one 4-vertex TRIANGLEFAN. Unlike a fan or
 * strip, each quad in a GL_QUADS/GL_QUAD_STRIP call is an independent
 * primitive, so the loop below walks the vertex buffer a quad at a time
 * rather than handing the whole buffer over as d_DrawTriangleFan/Strip do.
 *
 * Backface culling here relies entirely on the GPU's own hardware cull
 * (CfgBits, gl_EmitCullBlendState). There is no CPU-side front-face test:
 * a winding test loses reliable precision as a quad's true screen-space
 * area shrinks.
 *
 * Concatenating several quads' indices into ONE VertexArrayPrims(
 * TRIANGLEFAN, N, 0) call would be WRONG, not just unbatched: a fan's
 * vertex count means "how big is this ONE connected shape", not "how many
 * independent shapes", unlike TRIANGLES/LINES/POINTS where more vertices of
 * the same primType naturally means more independent primitives. They are
 * batched anyway, following MESA's own v3d gallium driver (v3dx_draw.c),
 * which binds shader+attribute state once per GL draw call and then emits
 * VertexArrayPrims/INDEXED_PRIM_LIST as its own separate CL packet: state
 * binding and primitive emission are decoupled. gl_EmitPrimitiveV3D takes a
 * `chunk_size` parameter, so every quad's 4 indices accumulate into one
 * shared batch array and ONE gl_EmitPrimitiveV3D call builds ONE shared
 * attribute buffer + shader state record for the whole batch, then
 * internally issues N separate VertexArrayPrims(TRIANGLEFAN, 4, offset)
 * calls against it (one per quad, `offset` stepping by chunk_size=4 each
 * time) -- not one call with a bigger length, which would form one giant
 * fan.
 */
/* d_DrawQuads'/d_DrawQuadStrip's shared multi-color batching -- see
 * d_DrawQuadStrip's own comment for the rationale (GL_FLAT strips/quads that
 * alternate glColor3f between quads need more than one flat-color batch slot
 * or every color change forces its own draw call). File-scope since it
 * sizes static arrays shared by both functions. */
#define MAX_COLOR_BATCHES 4

void d_DrawQuads(GLcontext context)
{
	int i, k;
	/* Vertex count, clamped through d_SeqCount like the other eight d_Draw*
	 * functions, which gives GL_QUADS its clamp against s_seq_size. GLVertex4f
	 * bound-checks too, so this is the second line of defence rather than the
	 * only one, and the count is read once here rather than per iteration. */
	const int d_vcount = d_SeqCount(context);
	/* Same multi-color batching as d_DrawQuadStrip: one shared batch has
	 * room for only ONE flat color, so GL_QUADS blocks that change glColor
	 * between quads need several slots. See d_DrawQuadStrip's own comment. */
	static int color_batch[MAX_COLOR_BATCHES][MGL_MAXVERTS];
	int color_batch_count[MAX_COLOR_BATCHES];
	v3d_u32 color_batch_color[MAX_COLOR_BATCHES];
	int num_active_batches = 0;
	v3d_u32 keep_fixed = context->backend.fixed_color;

	if (WIREFRAME_WANTED(context)) { d_DrawWireframe(context, GL_QUADS); return; }


	for (k = 0; k < MAX_COLOR_BATCHES; k++)
		color_batch_count[k] = 0;

	D(("d_DrawQuads: entry, VertexBufferPointer=%ld\n", (LONG)context->VertexBufferPointer));

	if(context->VertexBufferPointer < 4)
	{
		D(("d_DrawQuads: fewer than 4 vertices, dropping\n"));
		return;
	}

	if(context->CullFace_State == GL_TRUE && context->CurrentCullFace == GL_FRONT_AND_BACK)
	{
		D(("d_DrawQuads: GL_FRONT_AND_BACK cull, dropping everything\n"));
		return;
	}

	/* No MGL_FLATFAN/MGL_FLATSTRIP equivalent reaches this path -- glBegin
	 * maps those to the fan and strip paths only. See d_DrawTriangles' own
	 * comment for what v_EnsureTransformState covers. */
	v_EnsureTransformState(context);

	d_FrameBegin(context);

	/* Lit under GL_FLAT: each quad in its provoking vertex's lit colour, the
	 * block in one draw (d_FlatLit). Only when it fits, so the per-quad loop
	 * below never prepares the texture coordinates a second time. */
	if (context->ShadeModel == GL_FLAT && context->Lighting_State
	    && d_vcount >= 4 && (d_vcount / 4) * 6 <= MGL_MAXVERTS)
	{
		PrepTexCoords(context, 0, (d_vcount / 4) * 4, GL_FALSE);
		if (d_FlatLit(context, GL_QUADS, (d_vcount / 4) * 4))
			return;
	}

	/* Whole quads only: a trailing one, two or three vertices draw
	 * nothing. */
	for (i=0; i+3<d_vcount; i+=4)
	{
		PrepTexCoords(context, i, 4, GL_FALSE);

		{
			/* Every quad goes through this color-batch path
			 * unconditionally; hardware decides visibility and facing.
			 * Each quad stays its own independent 4-vertex window (the
			 * perimeter order every W3D_DrawTriFanV call used), while the
			 * quads sharing one flat color share an attribute buffer and
			 * state record: every gl_EmitPrimitiveV3D call below passes
			 * chunk_size 4, so it emits one
			 * VertexArrayPrims(TRIANGLEFAN, 4, ...) per quad in that batch.
			 *
			 * Flat color read from the PROVOKING vertex (i+3, the last of
			 * this quad's 4 vertices in submission order -- GL_QUADS is
			 * already in perimeter order, no index swap needed here unlike
			 * d_DrawQuadStrip). Same "existing slot or new slot, flush
			 * oldest if full" multi-batch logic as that function -- see
			 * its own comment. */
			MGLVertex* pv = &context->VertexBuffer[i+3];
			v3d_u32 quadColor =
				  ((v3d_u32)(pv->color.a * 255.0f) << 24)
				| ((v3d_u32)(pv->color.b * 255.0f) << 16)
				| ((v3d_u32)(pv->color.g * 255.0f) << 8)
				|  (v3d_u32)(pv->color.r * 255.0f);
			int slot = -1;

			/* SMOOTH: the colour travels per VERTEX (d_PackSmooth /
			 * d_PackCombined) and fixed_color is never read, so splitting on
			 * the provoking vertex costs an attribute buffer and a shader
			 * state record per distinct colour and buys nothing. One batch
			 * takes them all. Quads stay independent primitives either way --
			 * chunk_size is 4 below. */
			if (context->ShadeModel == GL_SMOOTH)
			{
				slot = (num_active_batches > 0) ? 0 : -1;
			}
			else
			{
				for (k = 0; k < num_active_batches; k++)
				{
					if (color_batch_color[k] == quadColor)
					{
						slot = k;
						break;
					}
				}
			}

			if (slot == -1)
			{
				if (num_active_batches < MAX_COLOR_BATCHES)
				{
					slot = num_active_batches++;
				}
				else
				{
					D(("d_DrawQuads: color batch table full, flushing slot 0 (color %08lx, %ld quads) to make room\n",
					   (ULONG)color_batch_color[0], (LONG)(color_batch_count[0]/4)));
					context->backend.fixed_color = color_batch_color[0];
					gl_EmitPrimitiveV3D(context, color_batch[0], color_batch_count[0], V3D_PRIM_TRIANGLEFAN, GL_FALSE, 4);
					slot = 0;
				}
				color_batch_color[slot] = quadColor;
				color_batch_count[slot] = 0;
			}

			/* A slot holds MGL_MAXVERTS indices; send it before the quad
			 * that would overrun it. */
			if (color_batch_count[slot] + 4 > MGL_MAXVERTS)
			{
				context->backend.fixed_color = color_batch_color[slot];
				gl_EmitPrimitiveV3D(context, color_batch[slot], color_batch_count[slot], V3D_PRIM_TRIANGLEFAN, GL_FALSE, 4);
				color_batch_count[slot] = 0;
			}

			color_batch[slot][color_batch_count[slot]+0] = i+0;
			color_batch[slot][color_batch_count[slot]+1] = i+1;
			color_batch[slot][color_batch_count[slot]+2] = i+2;
			color_batch[slot][color_batch_count[slot]+3] = i+3;
			color_batch_count[slot] += 4;
		}
	}

	for (k = 0; k < num_active_batches; k++)
	{
		if (color_batch_count[k] > 0)
		{
			D(("d_DrawQuads: emitting batch of %ld quads (color %08lx)\n",
			   (LONG)(color_batch_count[k]/4), (ULONG)color_batch_color[k]));
			context->backend.fixed_color = color_batch_color[k];
			gl_EmitPrimitiveV3D(context, color_batch[k], color_batch_count[k], V3D_PRIM_TRIANGLEFAN, GL_FALSE, 4);
		}
	}
	/* The batches set their own colours; later draws read the current one
	 * (else a flat triangle after these quads takes the last batch's). */
	context->backend.fixed_color = keep_fixed;
}

void d_DrawQuadStrip(GLcontext context)
{
	int i, k;
	/* Clamped vertex count, same reasoning as d_DrawQuads: the count goes
	 * through d_SeqCount rather than looping on the raw VertexBufferPointer. */
	const int d_vcount = d_SeqCount(context);
	/* Up to MAX_COLOR_BATCHES independently-tracked flat-color batches, not
	 * one: a single batch would have to be flushed on every color change,
	 * turning a strip that alternates color per quad into one draw call per
	 * quad. A strip only ever cycles through a small number of distinct
	 * flat colors in practice, so tracking a handful at once and flushing
	 * only when a genuinely new color shows up keeps the batching. */
	static int color_batch[MAX_COLOR_BATCHES][MGL_MAXVERTS];
	int color_batch_count[MAX_COLOR_BATCHES];
	v3d_u32 color_batch_color[MAX_COLOR_BATCHES];
	int num_active_batches = 0;
	v3d_u32 keep_fixed = context->backend.fixed_color;

	if (WIREFRAME_WANTED(context)) { d_DrawWireframe(context, GL_QUAD_STRIP); return; }


	for (k = 0; k < MAX_COLOR_BATCHES; k++)
		color_batch_count[k] = 0;

	D(("d_DrawQuadStrip: entry, VertexBufferPointer=%ld\n", (LONG)context->VertexBufferPointer));

	if(context->VertexBufferPointer < 4)
	{
		D(("d_DrawQuadStrip: fewer than 4 vertices, dropping\n"));
		return;
	}

	if(context->CullFace_State == GL_TRUE && context->CurrentCullFace == GL_FRONT_AND_BACK)
	{
		D(("d_DrawQuadStrip: GL_FRONT_AND_BACK cull, dropping everything\n"));
		return;
	}

	/* No MGL_FLATFAN/MGL_FLATSTRIP equivalent reaches this path -- glBegin
	 * maps those to the fan and strip paths only. See d_DrawTriangles' own
	 * comment for what v_EnsureTransformState covers. */
	v_EnsureTransformState(context);

	d_FrameBegin(context);

	PrepTexCoords(context, 0, d_vcount, GL_FALSE);

	/* Lit under GL_FLAT: each quad in its provoking vertex's lit colour, the
	 * strip in one draw (d_FlatLit). */
	if (context->ShadeModel == GL_FLAT && context->Lighting_State
	    && d_FlatLit(context, GL_QUAD_STRIP, d_vcount & ~1))
		return;

	/*
	 * SMOOTH: the whole strip is ONE native primitive.
	 *
	 * A GL_QUAD_STRIP already arrives in triangle-strip order -- quad k is
	 * (2k, 2k+1, 2k+3, 2k+2), and submitting 0..n-1 straight through gives
	 * triangles (0,1,2), (1,2,3), (2,3,4)... which tile exactly the same
	 * surface. The per-quad decomposition below exists only because a flat
	 * colour is a per-CALL uniform, so quads of different colours cannot
	 * share one. Under GL_SMOOTH the colour travels per VERTEX instead
	 * (d_PackSmooth/d_PackCombined) and fixed_color is never read, so there
	 * is nothing to split on: one state record and one VertexArrayPrims for
	 * the entire strip, instead of one of each per quad.
	 *
	 * glPolygonMode GL_LINE is unaffected. The hardware draws every TRIANGLE
	 * edge, strip and fan alike, so the triangulation shows either way.
	 */
	if (context->ShadeModel == GL_SMOOTH)
	{
		int count = d_vcount & ~1;          /* whole vertex pairs only */

		if (count >= 4)
		{
			D(("d_DrawQuadStrip: smooth, one TRIANGLESTRIP of %ld vertices\n", (LONG)count));
			gl_EmitPrimitiveV3D(context, s_seq, count, V3D_PRIM_TRIANGLESTRIP, GL_FALSE, count);
		}
		return;
	}

	/* Whole quads only: an odd trailing vertex draws nothing. */
	for (i=0; i+3<d_vcount; i+=2)
	{
		{
			/* Every quad goes through this color-batch path
			 * unconditionally; hardware decides visibility and facing.
			 *
			 * Per-quad flat color, read from the PROVOKING vertex (i+3,
			 * the last of this quad's 4 vertices in original submission
			 * order -- standard GL "last vertex" flat-shading convention)
			 * via the .color field GLVertex4f stamps for every vertex
			 * regardless of shading mode (see that function's own
			 * comment). Packed the same way the glColor* family packs
			 * context->backend.fixed_color, so the two are directly
			 * comparable.
			 *
			 * Looks for an EXISTING batch slot already tracking this
			 * exact color and appends to it; only starts a NEW slot (or,
			 * once all MAX_COLOR_BATCHES slots are in use, flushes the
			 * oldest one to make room) when a genuinely new color shows
			 * up. gl_EmitPrimitiveV3D reads backend->fixed_color ONCE per
			 * call as a single uniform for the whole batch, so quads with
			 * different flat colors can never share one call -- but quads
			 * that RECUR the same color can and should share one, rather
			 * than flushing on every single alternation. */
			MGLVertex* pv = &context->VertexBuffer[i+3];
			v3d_u32 quadColor =
				  ((v3d_u32)(pv->color.a * 255.0f) << 24)
				| ((v3d_u32)(pv->color.b * 255.0f) << 16)
				| ((v3d_u32)(pv->color.g * 255.0f) << 8)
				|  (v3d_u32)(pv->color.r * 255.0f);
			int slot = -1;

			for (k = 0; k < num_active_batches; k++)
			{
				if (color_batch_color[k] == quadColor)
				{
					slot = k;
					break;
				}
			}

			if (slot == -1)
			{
				if (num_active_batches < MAX_COLOR_BATCHES)
				{
					slot = num_active_batches++;
				}
				else
				{
					D(("d_DrawQuadStrip: color batch table full, flushing slot 0 (color %08lx, %ld quads) to make room\n",
					   (ULONG)color_batch_color[0], (LONG)(color_batch_count[0]/4)));
					context->backend.fixed_color = color_batch_color[0];
					gl_EmitPrimitiveV3D(context, color_batch[0], color_batch_count[0], V3D_PRIM_TRIANGLEFAN, GL_FALSE, 4);
					slot = 0;
				}
				color_batch_color[slot] = quadColor;
				color_batch_count[slot] = 0;
			}

			/* Quad-strip vertex order is (v0,v1,v2,v3,...) alternating
			 * bottom/top rows, NOT already perimeter order like GL_QUADS
			 * -- swap the last two indices to turn each 4-vertex window
			 * into a valid perimeter-order fan, exactly matching the
			 * original's own verts[2]=i+3/verts[3]=i+2 swap before its
			 * W3D_DrawTriFanV call. */
			/* A slot holds MGL_MAXVERTS indices; send it before the quad
			 * that would overrun it. */
			if (color_batch_count[slot] + 4 > MGL_MAXVERTS)
			{
				context->backend.fixed_color = color_batch_color[slot];
				gl_EmitPrimitiveV3D(context, color_batch[slot], color_batch_count[slot], V3D_PRIM_TRIANGLEFAN, GL_FALSE, 4);
				color_batch_count[slot] = 0;
			}

			color_batch[slot][color_batch_count[slot]+0] = i+0;
			color_batch[slot][color_batch_count[slot]+1] = i+1;
			color_batch[slot][color_batch_count[slot]+2] = i+3;
			color_batch[slot][color_batch_count[slot]+3] = i+2;
			color_batch_count[slot] += 4;
		}
	}

	for (k = 0; k < num_active_batches; k++)
	{
		if (color_batch_count[k] > 0)
		{
			D(("d_DrawQuadStrip: emitting batch of %ld quads (color %08lx)\n",
			   (LONG)(color_batch_count[k]/4), (ULONG)color_batch_color[k]));
			context->backend.fixed_color = color_batch_color[k];
			gl_EmitPrimitiveV3D(context, color_batch[k], color_batch_count[k], V3D_PRIM_TRIANGLEFAN, GL_FALSE, 4);
		}
	}
	context->backend.fixed_color = keep_fixed;     /* as d_DrawQuads */
}
