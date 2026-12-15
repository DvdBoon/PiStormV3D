/*
 * drawext.c -- THE EXTENDED PATH: four texture units and GL_COMBINE
 * (GL_ARB_texture_env_combine, _dot3, _crossbar), drawn through shaders
 * generated for the texture state.
 *
 * MIT licence for this file's own code; it is linked into a library under
 * the Hyperion MiniGL Open Source License.
 *
 * A draw comes here only when context->ExtTexDraw says it must -- unit 2 or 3
 * enabled, an enabled unit in GL_COMBINE, a user clip plane, the logic op or
 * the polygon stipple enabled (texture.c, tex_UpdateExtended) --
 * so every draw the variant shaders cover keeps their path, packing and
 * uniforms, and pays the one test of that flag in gl_EmitPrimitiveV3DEx
 * (draw.c, which hands the draw to d_ExtDraw and that to mglv3d_ExtEmit).
 *
 * A FILE OF ITS OWN, not part of draw.c: in draw.c, every helper
 * this path shares with gl_EmitPrimitiveV3DExOne would gain a second caller,
 * GCC would stop inlining it there or change its out-of-line clone (and so,
 * through -fipa-ra, the emitter's registers), and an identical copy would be
 * folded back into it (-fipa-icf) -- the emitter every game's draws run
 * through would compile differently. So the few helpers it needs are copied
 * here, the state packets are sent every extended draw, and draw.c's dedup
 * cache is told to forget them afterwards (mglv3d_ExtForget).
 *
 * Per draw: the units with a complete texture (none and no clip plane: the variant
 * path draws it, untextured), each unit's environment as a combiner (v3d_gen_classic for the
 * GL 1.1 modes), the colour source, fog, alpha test, lighting and the number of
 * clip planes make a V3DGenKey; the context's cache (d_ext_cache) gives the program for it, made
 * at the first draw with that key (v3d_gen_program, under the shader lock) and
 * uploaded to GPU memory of its own. Then the same steps as the variant path:
 * one claim for positions and attributes, the fragment uniforms in the order
 * the program lists them (V3DGenProgram.fu), the vertex uniforms and lit tail
 * of the built-in lit shaders, a shader record, the binning commit.
 *
 * NOT HERE (each declines to the variant path, which draws units 0 and 1):
 * clip space (no caller reaches it). Not direct: mglv3d_direct_arrays
 * refuses an extended draw before its gather, and the buffer-object and
 * display-list GPU-copy draws (s_vbo) are rejected so they gather (draw.c,
 * d_ExtDraw). Units 2 and 3 take their coordinates from glMultiTexCoord2fARB
 * (immediate mode, vb_ExtTexFill) or, for an array draw, the current
 * coordinate. A lit extended draw takes the variant path's lit choice,
 * colour material and a real w included (d_ExtLitTier).
 *
 * CUBE MAPS AND TEXGEN (texcube.c). A unit with GL_TEXTURE_CUBE_MAP
 * enabled samples its cube map, complete or not at all (tex_ExtUnitTexture),
 * with three coordinates, s,t,r, where a 2D unit has two: the key's target
 * says so, and the generator reads three varyings and looks up through
 * TMUSCM. r comes from the side array glTexCoord3f/4f fills (vb_ExtRFill) or,
 * for an array draw, the current r. Coordinates the variant path does not
 * generate -- GL_REFLECTION_MAP, GL_NORMAL_MAP, r, and every mode on units
 * 1-3 -- are generated here on the CPU, per vertex (tex_ExtGenVertex), then
 * unit 0's texture matrix applies: s,t,r rows for a cube map (q 1), the s,t
 * plane for a 2D texture.
 */

#include "sysinc.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "../../backend/include/v3d_device.h"
#include "../../backend/include/v3d_context.h"
#include "../../backend/include/v3d_commands.h"
#include "../../backend/include/v3d_clbuf.h"
#include "../../backend/include/v3d_shader_assembler.h"
#include "../../backend/include/v3d_texture.h"
#include "../../backend/hw/v3d_hw.h"
#include "../../backend/hw/v3d_debug.h"
#include "drawvbo.h"
#include "palette.h"

/* draw.c's, as it has them (see that file for each). */
static inline void swap_float32_into_inline(void *dst, float val)
{
	ULONG u;

	memcpy(&u, &val, sizeof(u));
	*(ULONG *)dst = LE32(u);
}
#define swap_float32_into(dst, val) swap_float32_into_inline((dst), (val))

static v3d_u64 byteswap64(v3d_u64 x)
{
	v3d_u64 hi_lo_swapped = (x << 32) | (x >> 32);
	v3d_u32 hi = (v3d_u32)(hi_lo_swapped >> 32);
	v3d_u32 lo = (v3d_u32)hi_lo_swapped;
	return ((v3d_u64)LE32(hi) << 32) | LE32(lo);
}

/* The vertex and coordinate uniform block (draw.c, v3d_my_uniforms): the
 * same words in the same order, which the shaders read positionally. */
typedef struct
{
	float scale_p;
	float scale_p_y;
	float M_00, M_10, M_20, M_30;
	float M_01, M_11, M_21, M_31;
	float M_02, M_12, M_22, M_32;
	float M_03, M_13, M_23, M_33;
	float z_scale, z_offset;
} v3d_my_uniforms;

/* The lit tails (draw.c): the one-light tail's 35 words, the multi-light
 * tail's 26 and 15 a light, 20 a light for the local-viewer blocks. */
#define D_LIT_TAIL_BYTES        (35 * sizeof(float))
#define D_LIT_N_TAIL_BYTES(n)   ((26 + 15 * (n)) * sizeof(float))
#define D_LIT_L_TAIL_BYTES(n)   ((26 + 20 * (n)) * sizeof(float))
#define D_LIT_CM_TAIL_BYTES     (45 * sizeof(float))
#define D_LIT_CM_L_TAIL_BYTES(n) ((30 + 29 * (n)) * sizeof(float))   /* draw.c's D_LIT_CM_S_TAIL_FLOATS */

/* draw.c's lock-aware index list (DrawLockedTriangles), the same layout. */
typedef struct mglv3d_indexed_draw
{
	const GLvoid *indices;
	GLenum        type;
	int           nidx;
	int           first;
} mglv3d_indexed_draw;

extern int     g_mglv3d_vb_gather;      /* draw.c */
extern int     g_mglv3d_vb_normals;
extern int     g_mglv3d_flat_hw;
extern int     g_mglv3d_wire_hw;
extern int     g_mglv3d_frame_number;
extern int     g_mgl_mtex_flush_pending; /* texture.c */
extern v3d_u32 g_v3d_cl_generation;

/* The default attribute block's address in this CL generation and state_buf
 * block (draw.c keeps its own for the variant path). */
static struct
{
	v3d_u8* sb_start;
	v3d_u32 gen;
	ULONG   addr;
	int     valid;
} s_ext_defattr;

/* The ClipWindow rectangle and the viewport packets' values: draw.c's
 * d_ClipRectCompute. */
static void d_ExtClipRect(GLcontext context, UWORD* out)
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

/* The flat-shade flags packet: draw.c's d_FlatShadeFlags. */
static void d_ExtFlatShade(V3DContext *backend, v3d_u32 mask)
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

/*
 * THE STATE PACKETS, AS gl_EmitCullBlendState AND gl_EnsureDrawState SEND
 * THEM (draw.c) -- copies, sent every extended draw instead of through
 * draw.c's dedup cache, which mglv3d_ExtForget then tells to re-send
 * everything on the next variant draw. A change to the state they emit
 * belongs in both; the comments are the originals'.
 */
static void d_ExtCullBlendState(GLcontext context, UWORD vp_sx, UWORD vp_sy, UWORD vp_ax, UWORD vp_ay, UBYTE primType)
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
	/* gl_EmitCullBlendState's: points and lines need forward-facing
	 * primitives enabled; a triangle draw takes the hardware's polygon mode
	 * while g_mglv3d_wire_hw is set. */
	if ((primType & 15) < V3D_PRIM_TRIANGLES)
		effp = GL_TRUE;
	wf = ((primType & 15) >= V3D_PRIM_TRIANGLES) ? (UBYTE)g_mglv3d_wire_hw : 0;

	cp = (context->CurrentFrontFace == context->DrawCPFace) ? GL_TRUE : GL_FALSE;

	/* GL 1.1 4.1.7: blending is skipped while the logic op is enabled. */
	be = (context->Blend_State == GL_TRUE && !context->ColorLogicOp_State) ? GL_TRUE : GL_FALSE;

	dtf = (context->DepthTestEff == GL_TRUE) ? (UBYTE)context->backend.zmode : V3D_COMPARE_FUNC_ALWAYS;

	zue = (context->DepthTestEff == GL_TRUE && context->DepthMask == GL_TRUE) ? TRUE : FALSE;

	{
		int colormask = (context->ColorMaskR ? 0 : 0x1) |
		                (context->ColorMaskG ? 0 : 0x2) |
		                (context->ColorMaskB ? 0 : 0x4) |
		                (context->ColorMaskA ? 0 : 0x8);

		PointSize(backend, context->CurrentPointSize);
		LineWidth(backend, context->CurrentLineWidth);

		{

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

							if (bk->first_ez_state == V3D_EZ_UNDECIDED)
								bk->first_ez_state = draw_ez;
						}
						else
						{

							bk->ez_state = V3D_EZ_DISABLED;
						}
					}

				}

				eze_ezue = (context->DepthTestEff == GL_TRUE
				            && bk->ez_state != V3D_EZ_DISABLED) ? TRUE : FALSE;
			}

			GLboolean edo_want = (context->PolygonOffsetFill_State == GL_TRUE ||
			                      context->ZOffset_State == GL_TRUE) ? GL_TRUE : GL_FALSE;
			UBYTE edo = edo_want ? TRUE : FALSE;
			float edo_f = 0.0f, edo_u = 0.0f;
			UBYTE ezue = eze_ezue;

			if (edo)
			{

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

			if (context->DepthTestEff != GL_TRUE && !zue)
			{
				ezue = (context->backend.ez_state != V3D_EZ_DISABLED) ? TRUE : FALSE;
			}

			CfgBits(backend, effp, erfp, cp, edo, V3D_LINE_RASTERIZATION_DIAMOND_EXIT, 0, wf != 0,
			        dtf, zue, eze_ezue, ezue, FALSE, be, wf == 2, FALSE);
			if (edo)
				DepthOffset(backend, edo_f, edo_u);
			ClipperXYScaling(backend, vp_sx, vp_sy, context->DrawFBO == NULL);
			ClipperZScaleAndOffset(backend, 0.5f, 0.5f);
			ClipperZMinMaxClippingPlanes(backend, 0.0f, 1.0f);
			ViewportOffset(backend, vp_ax, 0, vp_ay, 0);
		}

		bsrc = (UBYTE)backend->blend_srcmode;
		bdst = (UBYTE)backend->blend_dstmode;
		if (context->Target565 && !context->DrawFBO)
		{
			/* gl_BlendNoDstAlpha: destination alpha reads as 1. */
			if (bsrc == V3D_BLEND_FACTOR_DSTALPHA)              bsrc = V3D_BLEND_FACTOR_ONE;
			else if (bsrc == V3D_BLEND_FACTOR_INVDSTALPHA)      bsrc = V3D_BLEND_FACTOR_ZERO;
			else if (bsrc == V3D_BLEND_FACTOR_SRCALPHASATURATE) bsrc = V3D_BLEND_FACTOR_ZERO;
			if (bdst == V3D_BLEND_FACTOR_DSTALPHA)              bdst = V3D_BLEND_FACTOR_ONE;
			else if (bdst == V3D_BLEND_FACTOR_INVDSTALPHA)      bdst = V3D_BLEND_FACTOR_ZERO;
		}
		{
		if (be)
		{

			BlendEnables(backend, 0x0F);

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

		ColorWriteMasks(backend, colormask);
	}
}

static void d_ExtEnsureDrawState(V3DContext* backend)
{

	if (backend->draw_state_configured)
		return;

	BlendConstantColor(backend, 0, 0, 0, 0);
	DoCommand(backend, v3d_OP_ZERO_ALL_FLAT_SHADE_FLAGS);
	DoCommand(backend, v3d_OP_ZERO_ALL_NON_PERSPECTIVE_FLAGS);
	DoCommand(backend, v3d_OP_ZERO_ALL_CENTROID_FLAGS);
	TransformFeedbackSpecs(backend, FALSE, 0);
	OcclusionQueryCounter(backend, 0);
	SampleState(backend, 1.0, 0xF);

	VCMCacheSize(backend, 4, 4);

	backend->draw_state_configured = TRUE;
	D(("d_ExtEnsureDrawState: configured per-pass residue\n"));
}


/* The generator's structures are bytes and three ints, so v3d_hw.h's pack(1)
 * (in force here, not in every unit that includes the header) cannot change
 * them; this says so at compile time. */
typedef char d_gen_layout_check[(sizeof(V3DGenKey) == 92 && sizeof(V3DGenProgram) == 82) ? 1 : -1];

/* Driver-private, laid out normally (see the texture cache). */
#pragma pack(push, 4)

/* One program in a context's cache: the key, the counts and uniform list, the
 * code in GPU memory (fragment, vertex, coordinate shader). code.hostptr NULL
 * means no program: with `failed` set, the generator refused the key and it
 * is not tried again; with `nomem` set, memory ran out making it and it is
 * tried again once the cache's tick reaches `retry`. */
typedef struct
{
	V3DGenKey     key;
	V3DGenProgram prog;
	v3d_mem       code;
	ULONG         used;      /* the cache's tick at its last use */
	ULONG         retry;     /* nomem: the tick of the next attempt */
	UBYTE         valid;
	UBYTE         failed;
	UBYTE         nomem;     /* attempts that ran out of memory in a row */
} d_ext_prog;

#define D_EXT_PROGS 32

typedef struct
{
	d_ext_prog p[D_EXT_PROGS];
	ULONG      tick;
	int        last;
} d_ext_cache;

#pragma pack(pop)

extern GLboolean *tex_UnitEnable(GLcontext context, int u);     /* texture.c */
extern GLint     *tex_UnitBinding(GLcontext context, int u);
extern GLenum    *tex_UnitEnv(GLcontext context, int u);
extern GLfloat   *tex_UnitEnvColor(GLcontext context, int u);

static int s_ext_said = 0;

extern void vb_ExtTexFill(GLcontext context, int upto);    /* vertexbuffer_min.c */
extern void vb_ExtRFill(GLcontext context, int upto);

/* Cube maps and texgen per unit (texcube.c). */
extern V3DTexture *tex_ExtUnitTexture(GLcontext context, int u, int *cube);
extern int         tex_ExtGenMask(GLcontext context, int u, int cube);
extern GLboolean   tex_UnitsExtended(GLcontext context);     /* texture.c */
extern void        tex_ExtGenBegin(GLcontext context);
extern void        tex_ExtGenVertex(GLcontext context, int u, int mask, const MGLVertex *v, GLfloat *str);
extern int         tex_ExtTexMatrix3(GLcontext context, int u, GLfloat *m);
extern GLboolean  *tex_GenOn(GLcontext context, int u, int c);
extern GLenum     *tex_GenMode(GLcontext context, int u, int c);
extern GLfloat    *tex_GenEyePlane(GLcontext context, int u, int c);
extern void mglv3d_ShaderSem(struct ExecBase* SysBase, int obtain);   /* draw.c */
extern void mglv3d_ExtForget(void);                                   /* draw.c */

/* Unit u's texture matrix's s,t rows (a b tx, c d ty) when it is not the
 * identity (draw.c's v_TexMatrixActive test). */
static int d_ExtTexMatrix(float* m6, const GLcontext context, int u)
{
	const ULONG *b = (const ULONG *)MGL_TEXMAT(context, u)->v;
	const float *m = (const float *)b;

	if (b[OF_11] == 0x3F800000UL && b[OF_22] == 0x3F800000UL &&
	    b[OF_12] == 0UL && b[OF_14] == 0UL &&
	    b[OF_21] == 0UL && b[OF_24] == 0UL)
		return 0;
	m6[0] = m[OF_11]; m6[1] = m[OF_12]; m6[2] = m[OF_14];
	m6[3] = m[OF_21]; m6[4] = m[OF_22]; m6[5] = m[OF_24];
	return 1;
}

/* draw.c's d_PackNormal3. */
static void d_ExtPackNormal(const GLcontext context, const MGLVertex* v, FLOAT* p)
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

/* Context teardown (MGLDeleteContext, after the backend has waited for the
 * GPU): every program's code and the cache. */
void d_ExtFree(GLcontext context)
{
	d_ext_cache *c = (d_ext_cache *)context->ExtProgs;
	int i;

	if (c != NULL)
	{
		struct ExecBase* const SysBase = context->device.sysbase;

		for (i = 0; i < D_EXT_PROGS; i++)
			if (c->p[i].valid && c->p[i].code.hostptr != NULL)
				v3d_mem_free(&context->device, &c->p[i].code);
		FreeVec(c);
		context->ExtProgs = NULL;
	}
}

/* GL's combine enums as the generator's. */
static UBYTE d_ExtComb(GLenum e)
{
	switch (e)
	{
		case GL_REPLACE:     return V3D_GEN_COMB_REPLACE;
		case GL_ADD:         return V3D_GEN_COMB_ADD;
		case GL_ADD_SIGNED:  return V3D_GEN_COMB_ADD_SIGNED;
		case GL_INTERPOLATE: return V3D_GEN_COMB_INTERPOLATE;
		case GL_SUBTRACT:    return V3D_GEN_COMB_SUBTRACT;
		case GL_DOT3_RGB:    return V3D_GEN_COMB_DOT3_RGB;
		case GL_DOT3_RGBA:   return V3D_GEN_COMB_DOT3_RGBA;
		default:             return V3D_GEN_COMB_MODULATE;
	}
}

static UBYTE d_ExtSrc(GLenum e)
{
	switch (e)
	{
		case GL_CONSTANT:      return V3D_GEN_SRC_CONSTANT;
		case GL_PRIMARY_COLOR: return V3D_GEN_SRC_PRIMARY;
		case GL_PREVIOUS:      return V3D_GEN_SRC_PREVIOUS;
		case GL_TEXTURE:       return V3D_GEN_SRC_TEXTURE;
		default:               return (UBYTE)(V3D_GEN_SRC_TEXTURE0 + (e - GL_TEXTURE0_ARB));
	}
}

static UBYTE d_ExtOp(GLenum e)
{
	switch (e)
	{
		case GL_ONE_MINUS_SRC_COLOR: return V3D_GEN_OP_ONE_MINUS_COLOR;
		case GL_SRC_ALPHA:           return V3D_GEN_OP_ALPHA;
		case GL_ONE_MINUS_SRC_ALPHA: return V3D_GEN_OP_ONE_MINUS_ALPHA;
		default:                     return V3D_GEN_OP_COLOR;
	}
}

static int d_ExtNargs(int func)
{
	return (func == V3D_GEN_COMB_REPLACE) ? 1 : ((func == V3D_GEN_COMB_INTERPOLATE) ? 3 : 2);
}

/* Unit u's combiner from its GL_COMBINE state, the fields its functions do
 * not read left zero (the key is compared as bytes). */
static void d_ExtCombineUnit(GLcontext context, int u, V3DGenUnit* k)
{
	const MGLTexUnit *t = &context->TexUnit[u];
	int i, n;

	k->env         = V3D_GEN_ENV_COMBINE;
	k->target      = V3D_GEN_TARGET_2D;
	k->comb_rgb    = d_ExtComb(t->CombineRGB);
	k->scale_rgb   = (UBYTE)((t->RGBScale == 4.0f) ? 4 : ((t->RGBScale == 2.0f) ? 2 : 1));
	n = (k->comb_rgb >= V3D_GEN_COMB_DOT3_RGB) ? 2 : d_ExtNargs(k->comb_rgb);
	for (i = 0; i < n; i++)
	{
		k->src_rgb[i] = d_ExtSrc(t->SourceRGB[i]);
		k->op_rgb[i]  = d_ExtOp(t->OperandRGB[i]);
	}
	if (k->comb_rgb == V3D_GEN_COMB_DOT3_RGBA)
	{
		/* GL 1.3: the alpha function is not used. */
		k->scale_alpha = 1;
		return;
	}
	k->comb_alpha  = d_ExtComb(t->CombineAlpha);
	if (k->comb_alpha >= V3D_GEN_COMB_DOT3_RGB)
		k->comb_alpha = V3D_GEN_COMB_MODULATE;   /* refused by glTexEnv; defensive */
	k->scale_alpha = (UBYTE)((t->AlphaScale == 4.0f) ? 4 : ((t->AlphaScale == 2.0f) ? 2 : 1));
	n = d_ExtNargs(k->comb_alpha);
	for (i = 0; i < n; i++)
	{
		k->src_alpha[i] = d_ExtSrc(t->SourceAlpha[i]);
		k->op_alpha[i]  = (t->OperandAlpha[i] == GL_ONE_MINUS_SRC_ALPHA) ? V3D_GEN_OP_ONE_MINUS_ALPHA
		                                                                 : V3D_GEN_OP_ALPHA;
	}
}

/*
 * The program for `key`: from the cache, or generated, uploaded and cached.
 * NULL when there is none (the variant path then draws units 0 and 1):
 *   - a key the generator refuses is remembered for good, so it costs the
 *     assembly once;
 *   - a key whose making ran out of memory (the assembler's working memory,
 *     this buffer, the GPU code) is tried again after 16 extended draws,
 *     then 32, 64 ... at most 4096 -- memory that frees up brings the
 *     program back, memory that does not costs one attempt in thousands of
 *     draws.
 * A full cache gives up its least recently used entry, its code retired with
 * the job being built (v3d_frame_defer_free): draws already binned may still
 * name it. The tick counts extended draws.
 */
static d_ext_prog* d_ExtProgram(GLcontext context, const V3DGenKey* key)
{
	struct ExecBase* const SysBase = context->device.sysbase;
	V3DContext* backend = &context->backend;
	d_ext_cache* c = (d_ext_cache*)context->ExtProgs;
	d_ext_prog* e;
	v3d_qpu_instruction* tmp;
	int i, victim = 0, ok, found;

	if (c == NULL)
	{
		c = (d_ext_cache*)AllocVec(sizeof(d_ext_cache), MEMF_ANY | MEMF_CLEAR);
		if (c == NULL)
			return NULL;
		context->ExtProgs = c;
	}
	c->tick++;

	found = 0;
	e = &c->p[c->last];
	if (e->valid && memcmp(&e->key, key, sizeof(V3DGenKey)) == 0)
		found = 1;
	else
	{
		victim = 0;
		for (i = 0; i < D_EXT_PROGS; i++)
		{
			e = &c->p[i];
			if (e->valid && memcmp(&e->key, key, sizeof(V3DGenKey)) == 0)
			{
				c->last = i;
				found = 1;
				break;
			}
			if (!e->valid)
			{
				if (c->p[victim].valid)
					victim = i;
			}
			else if (c->p[victim].valid && e->used < c->p[victim].used)
				victim = i;
		}
	}
	if (found)
	{
		e->used = c->tick;
		if (e->code.hostptr != NULL)
			return e;
		if (e->failed || (LONG)(c->tick - e->retry) < 0)
			return NULL;
		/* out of memory last time, and its wait is over: once more, in
		 * the same entry (it keeps its count) */
		memset(&e->prog, 0, sizeof(e->prog));
	}
	else
	{
		e = &c->p[victim];
		if (e->valid && e->code.hostptr != NULL)
			v3d_frame_defer_free(&backend->frame, &e->code);
		memset(e, 0, sizeof(*e));
		e->key   = *key;
		e->valid = 1;
		e->used  = c->tick;
		c->last  = victim;
	}

	ok = -1;   /* no memory, until the generator says otherwise */
	tmp = (v3d_qpu_instruction*)AllocVec(2 * V3D_SHADER_MAX_INSTRUCTIONS * sizeof(v3d_qpu_instruction), MEMF_ANY);
	if (tmp != NULL)
	{
		/* The lock gl_EnsureShaders takes: the assembler's statics are
		 * one, whoever assembles. */
		mglv3d_ShaderSem(SysBase, 1);
		ok = v3d_gen_program(&context->device, key, &e->prog, tmp, 2 * V3D_SHADER_MAX_INSTRUCTIONS);
		mglv3d_ShaderSem(SysBase, 0);
	}
	if (ok > 0)
	{
		ULONG n = (ULONG)(e->prog.frag_count + e->prog.vert_count + e->prog.coord_count);

		if (v3d_mem_alloc(&context->device, &e->code, n * 8) >= 0 && e->code.hostptr != NULL)
		{
			v3d_u64* dst = (v3d_u64*)e->code.hostptr;
			ULONG len = n * 8, k;

			for (k = 0; k < n; k++)
				dst[k] = byteswap64(tmp[k]);
			CachePreDMA(e->code.hostptr, &len, 0);
		}
		else
		{
			e->code.hostptr = NULL;
			ok = -1;
		}
	}
	if (tmp != NULL)
		FreeVec(tmp);
	if (ok == 0)
	{
		e->failed = 1;
		if (!s_ext_said)
		{
			s_ext_said = 1;
			E(("d_ExtProgram: no shader for this texture state -- drawn with units 0 and 1 only. Said once per run.\n"));
		}
		return NULL;
	}
	if (ok < 0)
	{
		if (e->nomem < 255)
			e->nomem++;
		e->retry = c->tick + (16UL << ((e->nomem > 9) ? 8 : e->nomem - 1));
		D(("d_ExtProgram: out of memory making a program (%ld in a row), tried again in %ld draws\n",
		   (LONG)e->nomem, (LONG)(e->retry - c->tick)));
		return NULL;
	}
	e->nomem = 0;
	return e;
}

/* The eleven fog words (eye distance U0..U2, A B C D M, fog colour), as the
 * variant path writes them -- see gl_EmitPrimitiveV3DExOne for the formulas. */
static void d_ExtFogWords(GLcontext context, float* w)
{
	V3DContext* backend = &context->backend;
	const float* pm = context->Projection[context->ProjectionNr].v;
	const float* mv = CurrentMV->v;
	float u0 = 1.0f, u1 = 0.0f, u2 = 0.0f;
	float range = backend->fog_end - backend->fog_start;
	float invRange = (range > -0.0001f && range < 0.0001f) ? 0.0f : (1.0f / range);
	float density = backend->fog_density;
	const float LOG2E = 1.442695041f;
	float fA = 0.0f, fB = 0.0f, fC = 0.0f, fD = 0.0f, fM = 0.0f;
	int plain = (mv[3] == 0.0f && mv[7] == 0.0f && mv[11] == 0.0f && mv[15] == 1.0f &&
	             !(g_mglv3d_vb_gather == 0 ? context->VBRealW : g_mglv3d_vb_gather == 2));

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
	if (backend->fog_mode == V3D_FOG_EXP)
		fC = -density * LOG2E;
	else if (backend->fog_mode == V3D_FOG_EXP2)
		fD = -density * density * LOG2E;
	else
	{
		fA = backend->fog_end * invRange;
		fB = -invRange;
		fM = 1.0f;
	}
	w[0] = u0; w[1] = u1; w[2] = u2;
	w[3] = fA; w[4] = fB; w[5] = fC; w[6] = fD; w[7] = fM;
	w[8]  = (float)backend->fog_r / 255.0f;
	w[9]  = (float)backend->fog_g / 255.0f;
	w[10] = (float)backend->fog_b / 255.0f;
}

/* A light's five spot words (axis, exponent, cone) for the local-viewer
 * blocks, which work out the spot factor too: draw.c's d_LitTailSpot. */
static void d_ExtLitTailSpot(FLOAT* t, const MGLLight* L)
{
	GLfloat dx = 0.0f, dy = 0.0f, dz = 0.0f;
	GLfloat e = 0.0f, cone = -4194304.0f;

	if (L != NULL && L->SpotCutoff != 180.0f)
	{
		GLfloat len2 = L->SpotDirection[0] * L->SpotDirection[0]
		             + L->SpotDirection[1] * L->SpotDirection[1]
		             + L->SpotDirection[2] * L->SpotDirection[2];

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

/* One light's 15 words of the multi-light tail, 20 with spot set (the
 * local-viewer blocks), and cm the colour-material twins' nine more:
 * draw.c's d_LitTailLight. */
static void d_ExtLitTailLight(GLcontext context, FLOAT* t, const MGLLight* L, int li, int spot, int cm)
{
	const GLfloat K = 100000000.0f;
	GLfloat px = 0.0f, py = 0.0f, pz = K;
	GLfloat k0 = 1.0f, k1 = 0.0f, k2 = 0.0f;
	int ko = spot ? 6 : 3;          /* where k0 k1 k2 go */
	int po = spot ? 11 : 6;         /* where the three products go */
	GLenum md = context->ColorMaterialMode;
	int tA = cm && (md == GL_AMBIENT || md == GL_AMBIENT_AND_DIFFUSE);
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
		d_ExtLitTailSpot(t, L);
	swap_float32_into(&t[ko], k0); swap_float32_into(&t[ko + 1], k1); swap_float32_into(&t[ko + 2], k2);
	for (c = 0; c < 3; c++)
	{
		/* GL attenuates a light's ambient term, so it is here per light and
		 * not in the base colour (see the caller). */
		swap_float32_into(&t[po + c],     L ? L->Ambient[c] * (tA ? 0.0f : context->Material.Ambient[c]) : 0.0f);
		swap_float32_into(&t[po + 3 + c], L ? context->LitDiffuse[li][c] : 0.0f);
		swap_float32_into(&t[po + 6 + c], L ? context->LitSpecular[li][c] : 0.0f);
		if (cm)
		{
			swap_float32_into(&t[po + 9 + c],  (L && tA) ? L->Ambient[c] : 0.0f);
			swap_float32_into(&t[po + 12 + c], L ? context->LitDiffuseC[li][c] : 0.0f);
			swap_float32_into(&t[po + 15 + c], L ? context->LitSpecularC[li][c] : 0.0f);
		}
	}
}

/* The colour-material twins' base colour, K0 at b and after the lights the
 * base's and alpha's K1 halves at e: draw.c's d_LitTailCmBase. */
static void d_ExtLitTailCmBase(GLcontext context, FLOAT* b, FLOAT* e)
{
	GLenum md = context->ColorMaterialMode;
	int tE = (md == GL_EMISSION), tA = (md == GL_AMBIENT || md == GL_AMBIENT_AND_DIFFUSE);
	int c;

	for (c = 0; c < 3; c++)
	{
		swap_float32_into(&b[c], (tE ? 0.0f : context->Material.Emission[c])
		                         + context->LightModelAmbient[c] * (tA ? 0.0f : context->Material.Ambient[c]));
		swap_float32_into(&e[c], (tE ? 1.0f : 0.0f) + (tA ? context->LightModelAmbient[c] : 0.0f));
	}
	swap_float32_into(&e[3], context->LitBaseC[3]);
}

/*
 * The tail of the built-in lit shaders the generated vertex shader is made
 * from (one light, or the multi-light tier lit_n: 20 words a light for the
 * spot and local-viewer blocks, lit_spot), at tail. The same words as
 * gl_EmitPrimitiveV3DExOne writes for those shapes, colour material's K1 half
 * (colmat) included. skin: a blended draw's, whose modelview and normal
 * matrix are the identity -- its prologue has blended into eye space.
 */
static void d_ExtLitTail(GLcontext context, FLOAT* tail, int lit_n, int lit_spot, int colmat, int skin)
{
	int k;

	{
		GLfloat inv[16];
		GLfloat it[9];
		GLfloat lx = 0.0f, ly = 0.0f, lz = 1.0f, lw = 0.0f;
		int     li = 0;

		for (k = 0; k < MGL_MAX_LIGHTS; k++)
			if (context->LightMask & (1U << k)) { li = k; break; }
		if (skin || m_Invert4(CurrentMV->v, inv))
		{
			const MGLLight* L = &context->Light[li];

			lx = L->Position[0];
			ly = L->Position[1];
			lz = L->Position[2];
			lw = L->Position[3];
			#define b(x) (inv[OF_##x])
			if (skin)
				for (k = 0; k < 9; k++)
					it[k] = (k % 4 == 0) ? 1.0f : 0.0f;
			else
			{
				it[0] = b(11); it[1] = b(21); it[2] = b(31);
				it[3] = b(12); it[4] = b(22); it[5] = b(32);
				it[6] = b(13); it[7] = b(23); it[8] = b(33);
			}
			#undef b
			if (lw == 0.0f)
			{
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
			for (k = 0; k < 9; k++)
				it[k] = (k % 4 == 0) ? 1.0f : 0.0f;
		}
		#define a(x) (CurrentMV->v[OF_##x])
		if (skin)
			for (k = 0; k < 12; k++)
				swap_float32_into(&tail[k], (k % 5 == 0) ? 1.0f : 0.0f);
		else
		{
			swap_float32_into(&tail[0],  a(11)); swap_float32_into(&tail[1],  a(12));
			swap_float32_into(&tail[2],  a(13)); swap_float32_into(&tail[3],  a(14));
			swap_float32_into(&tail[4],  a(21)); swap_float32_into(&tail[5],  a(22));
			swap_float32_into(&tail[6],  a(23)); swap_float32_into(&tail[7],  a(24));
			swap_float32_into(&tail[8],  a(31)); swap_float32_into(&tail[9],  a(32));
			swap_float32_into(&tail[10], a(33)); swap_float32_into(&tail[11], a(34));
		}
		#undef a
		if (context->LitBackPass)
			for (k = 0; k < 9; k++)
				it[k] = -it[k];
		for (k = 0; k < 9; k++)
			swap_float32_into(&tail[12 + k], it[k]);
		if (lit_n)
		{
			int slot = 0;
			int per = (lit_spot ? 20 : 15) + (colmat ? 9 : 0);

			swap_float32_into(&tail[21], context->Material.Shininess);
			if (colmat)
				d_ExtLitTailCmBase(context, &tail[22], &tail[26 + per * lit_n]);
			else
				for (k = 0; k < 3; k++)
					swap_float32_into(&tail[22 + k], context->Material.Emission[k]
					                                 + context->LightModelAmbient[k] * context->Material.Ambient[k]);
			swap_float32_into(&tail[25], colmat ? context->LitBase[3] : context->Material.Diffuse[3]);
			for (k = 0; k < MGL_MAX_LIGHTS && slot < lit_n; k++)
				if (context->LightMask & (1U << k))
					d_ExtLitTailLight(context, &tail[26 + per * slot++], &context->Light[k], k, lit_spot, colmat);
			while (slot < lit_n)
				d_ExtLitTailLight(context, &tail[26 + per * slot++], NULL, 0, lit_spot, colmat);
		}
		else
		{
			swap_float32_into(&tail[21], lx);
			swap_float32_into(&tail[22], ly);
			swap_float32_into(&tail[23], lz);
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
			/* Colour material's K1 half, three words a channel (base,
			 * diffuse, specular), then alpha: draw.c's order. */
			if (colmat)
			{
				for (k = 0; k < 3; k++)
				{
					swap_float32_into(&tail[35 + 3 * k], context->LitBaseC[k]);
					swap_float32_into(&tail[36 + 3 * k], context->LitDiffuseC[li][k]);
					swap_float32_into(&tail[37 + 3 * k], context->LitSpecularC[li][k]);
				}
				swap_float32_into(&tail[44], context->LitBaseC[3]);
			}
		}
	}
}

/* The vertex uniform block at vu and, lit, the tail after it (d_ExtLitTail). */
static void d_ExtVertexUniforms(GLcontext context, v3d_my_uniforms* vu, int lit, int lit_n, int lit_spot, int colmat)
{
	swap_float32_into(&vu->scale_p, context->sx * 2.0f);
	swap_float32_into(&vu->scale_p_y, context->sy * context->DrawYScale);
	swap_float32_into(&vu->M_00, context->CombinedMatrix.v[OF_11]); swap_float32_into(&vu->M_10, context->CombinedMatrix.v[OF_12]);
	swap_float32_into(&vu->M_20, context->CombinedMatrix.v[OF_13]); swap_float32_into(&vu->M_30, context->CombinedMatrix.v[OF_14]);
	swap_float32_into(&vu->M_01, context->CombinedMatrix.v[OF_21]); swap_float32_into(&vu->M_11, context->CombinedMatrix.v[OF_22]);
	swap_float32_into(&vu->M_21, context->CombinedMatrix.v[OF_23]); swap_float32_into(&vu->M_31, context->CombinedMatrix.v[OF_24]);
	swap_float32_into(&vu->M_02, context->CombinedMatrix.v[OF_31]); swap_float32_into(&vu->M_12, context->CombinedMatrix.v[OF_32]);
	swap_float32_into(&vu->M_22, context->CombinedMatrix.v[OF_33]); swap_float32_into(&vu->M_32, context->CombinedMatrix.v[OF_34]);
	swap_float32_into(&vu->M_03, context->CombinedMatrix.v[OF_41]); swap_float32_into(&vu->M_13, context->CombinedMatrix.v[OF_42]);
	swap_float32_into(&vu->M_23, context->CombinedMatrix.v[OF_43]); swap_float32_into(&vu->M_33, context->CombinedMatrix.v[OF_44]);
	swap_float32_into(&vu->z_scale, context->sz);
	swap_float32_into(&vu->z_offset, context->az);
	if (lit)
		d_ExtLitTail(context, (FLOAT*)(vu + 1), lit_n, lit_spot, colmat, 0);
}

/* The multi-light tier of a lit draw (mglv3d_ExtEmit's choice, below): left
 * 0 for the one-light shader. */
static void d_ExtLitTier(GLcontext context, int real_w, int* lit_n, int* lit_local, int* lit_spot)
{
	const MGLLight* one = NULL;
	int nl = 0, spot = 0, k;

	for (k = 0; k < MGL_MAX_LIGHTS; k++)
		if (context->LightMask & (1U << k))
		{
			if (context->Light[k].SpotCutoff != 180.0f)
				spot = 1;
			one = &context->Light[k];
			nl++;
		}
	if (nl > 0 && context->LightModelLocalViewer)
	{
		*lit_local = 1;
		*lit_spot = 1;
		*lit_n = (nl <= 2) ? 2 : ((nl <= 4) ? 4 : 8);
	}
	else if (nl > 0 && !(nl == 1 && !spot &&
	                      (one->Position[3] == 0.0f ||
	                       (!real_w && one->ConstantAttenuation == 1.0f && one->LinearAttenuation == 0.0f &&
	                        one->QuadraticAttenuation == 0.0f))))
	{
		*lit_spot = (spot || real_w) ? 1 : 0;
		*lit_n = (nl <= 2) ? 2 : ((nl <= 4) ? 4 : 8);
	}
}

/* Unit u's combiner in the key: GL_COMBINE as set, a GL 1.1 mode as its
 * combine (v3d_gen_classic), the target a cube map's or 3D texture's. */
static void d_ExtUnitKey(GLcontext context, int u, const V3DTexture* t, int cube, V3DGenUnit* k)
{
	/* A texture of GL_ALPHA data is stored (1,1,1,A) whatever its internal
	 * format (V3DTexture.alpha_only): it takes ALPHA's columns, as the variant
	 * path keeps it on GL_MODULATE. */
	int base = t->alpha_only ? V3D_TEXBASE_ALPHA : t->no_alpha;
	GLenum m = *tex_UnitEnv(context, u);

	if (m == GL_COMBINE)
	{
		d_ExtCombineUnit(context, u, k);
		k->alpha_base = (UBYTE)(base == V3D_TEXBASE_ALPHA);
	}
	else
		v3d_gen_classic(k,
		                (m == GL_REPLACE) ? V3D_GEN_CLASSIC_REPLACE :
		                (m == GL_DECAL)   ? V3D_GEN_CLASSIC_DECAL :
		                (m == GL_BLEND)   ? V3D_GEN_CLASSIC_BLEND :
		                (m == GL_ADD)     ? V3D_GEN_CLASSIC_ADD : V3D_GEN_CLASSIC_MODULATE,
		                base);
	if (cube)
		k->target = (cube == 2) ? V3D_GEN_TARGET_3D : V3D_GEN_TARGET_CUBE;
}

/* Default attribute values: (0,0,0,1) sixteen times, as the variant path's
 * block (its g_default_values_buff), one block a CL generation and
 * state_buf block. */
static ULONG d_ExtDefaultAttrs(GLcontext context, v3d_mem* sm, v3d_static_buffer* sb)
{
	V3DContext* backend = &context->backend;
	int i;

	if (!(s_ext_defattr.valid && s_ext_defattr.gen == g_v3d_cl_generation && s_ext_defattr.sb_start == sb->start))
	{
		FLOAT* uscl = (FLOAT*)v3d_cl_claim_fast(&context->device, sm, sb, 16 * 4 * sizeof(float), &backend->frame);

		for (i = 0; i < 16; i++)
		{
			swap_float32_into(&uscl[i * 4 + 0], 0.0f);
			swap_float32_into(&uscl[i * 4 + 1], 0.0f);
			swap_float32_into(&uscl[i * 4 + 2], 0.0f);
			swap_float32_into(&uscl[i * 4 + 3], 1.0f);
		}
		s_ext_defattr.addr     = (ULONG)uscl;
		s_ext_defattr.gen      = g_v3d_cl_generation;
		s_ext_defattr.sb_start = sb->start;
		s_ext_defattr.valid    = 1;
	}
	return s_ext_defattr.addr;
}

/* The fragment uniforms at fu, in the order the program reads them
 * (V3DGenProgram.fu): TMU configs, colour, environment colours, fog, alpha
 * reference, point size, the depth write's config word. */
static void d_ExtFragUniforms(GLcontext context, const V3DGenProgram* prog, ULONG* fu,
                              const ULONG* ts_addr, const ULONG* ss_addr, ULONG stip)
{
	V3DContext* backend = &context->backend;
	float fogw[11];
	int i;

	if (backend->fog_enable)
		d_ExtFogWords(context, fogw);
	for (i = 0; i < prog->nfu; i++)
	{
		int w = prog->fu[i];
		int k = w & 0x0F;

		if (w < V3D_GEN_U_TMU_P1)
		{
			v3d_tmu_config_parameter_0* p0 = (v3d_tmu_config_parameter_0*)&fu[i];

			fu[i] = 0;
			p0->return_words_of_texture_data = 3;
			p0->texture_state_address_rshift_4 = ts_addr[k] >> 4;
			fu[i] = LE32(fu[i]);
		}
		else if (w < V3D_GEN_U_COLOUR)
		{
			v3d_tmu_config_parameter_1* p1 = (v3d_tmu_config_parameter_1*)&fu[i];

			k = w - V3D_GEN_U_TMU_P1;
			fu[i] = 0;
			p1->per_pixel_mask_enable = FALSE;
			p1->unnormalized_coordinates = FALSE;
			p1->output_type_32_bit = FALSE;
			p1->sampler_state_address_rshift_3 = ss_addr[k] >> 3;
			fu[i] = LE32(fu[i]);
		}
		else if (w < V3D_GEN_U_ENVCOLOUR)
			swap_float32_into((FLOAT*)&fu[i], (float)((backend->fixed_color >> (8 * k)) & 0xFF) / 255.0f);
		else if (w < V3D_GEN_U_FOG)
			swap_float32_into((FLOAT*)&fu[i], tex_UnitEnvColor(context, k >> 2)[k & 3]);
		else if (w < V3D_GEN_U_ALPHAREF)
			swap_float32_into((FLOAT*)&fu[i], fogw[(w - V3D_GEN_U_FOG) % 11]);
		else if (w == V3D_GEN_U_ALPHAREF)
			swap_float32_into((FLOAT*)&fu[i], backend->alpha_ref);
		else if (w == V3D_GEN_U_POINTSIZE)
			swap_float32_into((FLOAT*)&fu[i], context->CurrentPointSize);
		else if (w == V3D_GEN_U_STIPPLE)
			fu[i] = LE32(stip);
		else
			fu[i] = LE32(0xffffff84u);
	}
}

/*
 * Draws `count` vertices of the vertex buffer, named by `indices` (or ix's
 * locked index list; seq: indices is the identity list), as
 * gl_EmitPrimitiveV3DExOne would with the texture state's own shaders. FALSE:
 * not drawn, nothing claimed -- the caller draws it the variant way. TRUE:
 * drawn, or dropped the way the variant path drops. The program is
 * self-contained (its coordinate shader too), so the built-in shaders need
 * not exist yet.
 */
/* GL_POLYGON_STIPPLE applies to polygons only (GL 1.1 3.5.2); a non-fill
 * polygon mode reaches here as lines or points (draw.c, WIREFRAME_WANTED). */
#define D_STIPPLED(c, prim) ((c)->PolygonStipple_State && (prim) >= V3D_PRIM_TRIANGLES && \
                             (prim) <= V3D_PRIM_TRIANGLEFAN)

/* The 32 stipple rows the fragment shader loads, by hardware row y & 31,
 * little-endian, and their address: the screen is stored top-down, so its row
 * y is GL's window row DrawHeight - 1 - y (MESA's invert_stipple,
 * st_atom_stipple.c); an FBO is stored bottom-up (DrawYScale < 0, fbo.c). */
static ULONG d_ExtStipple(GLcontext context, v3d_mem* sm, v3d_static_buffer* sb)
{
	UBYTE* raw = (UBYTE*)v3d_cl_claim_fast(&context->device, sm, sb, 32 * 4 + 4, &context->backend.frame);
	ULONG* rows;
	int y;

	if (raw == NULL)
		return 0;
	rows = (ULONG*)(((ULONG)raw + 3) & ~3UL);
	for (y = 0; y < 32; y++)
		rows[y] = LE32(context->PolygonStipple[(context->DrawYScale > 0.0f)
		                                       ? ((context->DrawHeight - 1 - y) & 31) : y]);
	return (ULONG)rows;
}

/* The enabled clip planes in object space, in plane order, for the vertex
 * shader: p_obj = p_eye * M with M this draw's modelview (GL keeps the plane in
 * eye space, matrix.c), so p_obj . v == p_eye . (M v). Once a draw, not a vertex. */
static void d_ExtClipPlanes(GLcontext context, FLOAT* w)
{
	const GLfloat* m = CurrentMV->v;
	int p, j;

	for (p = 0; p < MGL_MAX_CLIP_PLANES; p++)
	{
		const GLfloat* e = context->ClipPlane[p];

		if (!(context->ClipPlaneMask & (1U << p)))
			continue;
		/* Row vector times the column-major M: (row r, col j) is m[j*4 + r]. */
		for (j = 0; j < 4; j++)
			swap_float32_into(w++, e[0] * m[j*4 + 0] + e[1] * m[j*4 + 1]
			                     + e[2] * m[j*4 + 2] + e[3] * m[j*4 + 3]);
	}
}

GLboolean mglv3d_ExtEmit(GLcontext context, int* indices, int count, UBYTE primType,
                         int chunk_size, const mglv3d_indexed_draw *ix, int seq)
{
	V3DContext* backend = &context->backend;
	V3DTexture* tex[V3D_GEN_UNITS];
	int cube[V3D_GEN_UNITS], gen[V3D_GEN_UNITS];       /* a cube map; the coordinates generated */
	ULONG ts_addr[V3D_GEN_UNITS], ss_addr[V3D_GEN_UNITS];
	V3DGenKey key;
	d_ext_prog* e;
	const V3DGenProgram* prog;
	v3d_static_buffer* sb;
	v3d_mem* sm;
	MGLVertex* vb;
	FLOAT *posbuf, *attr;
	ULONG *fu;
	v3d_my_uniforms *vu, *cu;
	UWORD* idxbuf = NULL;
	ULONG idxbytes = 0;
	ULONG default_attr_values_address, unif_frag_address, unif_vex_address, unif_coord_address;
	ULONG staterecordAddress, nrec, nwords, stip = 0;
	int unif_frag_pre_capacity;
	int u, i, nunits, lit, lit_n, lit_local, lit_spot, colmat, smooth, colour, real_w, pw, aw;
	int alpha, point, sepspec, ow;
	int imm23, immr, tcw, anycube, anygen, nclip;
	int tmon[V3D_GEN_UNITS];
	float tmu[V3D_GEN_UNITS][12];

	if (backend->frame_corrupted)
		return GL_TRUE;

	/* The units that sample: enabled, with a complete texture (an object can
	 * exist without level 0, GL 1.1 3.8.8) -- a cube map before the 2D
	 * texture, all six faces or nothing (texcube.c). tcw: the coordinate
	 * words a vertex, two a 2D unit and three a cube map's. */
	nunits = 0;
	tcw = 0;
	anycube = 0;
	anygen = 0;
	for (u = 0; u < V3D_GEN_UNITS; u++)
	{
		tex[u] = tex_ExtUnitTexture(context, u, &cube[u]);
		gen[u] = 0;
		if (tex[u] == NULL)
			continue;
		nunits++;
		tcw += cube[u] ? 3 : 2;
		anycube |= cube[u];
		gen[u] = tex_ExtGenMask(context, u, cube[u]);
		anygen |= gen[u];
	}
	/* The enabled clip planes: a distance varying each. With one, the logic
	 * op or a stippled polygon, a draw with no unit sampling comes here too
	 * -- the variant path can do none of them. */
	nclip = 0;
	for (i = 0; i < MGL_MAX_CLIP_PLANES; i++)
		if (context->ClipPlaneMask & (1U << i))
			nclip++;
	if (nunits == 0 && nclip == 0 && !context->ColorLogicOp_State && !D_STIPPLED(context, primType))
		return GL_FALSE;

	/* Fog, synced from GL state as the variant path does (fog_Set's stores). */
	backend->fog_enable = context->Fog_State;
	if (backend->fog_enable)
	{
		backend->fog_start = (float)context->FogStart;
		backend->fog_end = (float)context->FogEnd;
	}

	lit    = context->Lighting_State ? 1 : 0;
	smooth = (context->ShadeModel == GL_SMOOTH);
	colour = (lit || smooth);
	vb     = context->VertexBuffer;
	/* A real w, lit or not (draw.c's d_HasRealW): w or q other than 1.0. */
	real_w = 0;
	if (g_mglv3d_vb_gather == 0)
		real_w = context->VBRealW ? 1 : 0;
	else if (g_mglv3d_vb_gather == 2)
	{
		for (i = 0; i < count && !real_w; i++)
		{
			const MGLVertex* v = &vb[seq ? i : indices[i]];

			if (v->v.w != 1.0f || v->q != 1.0f)
				real_w = 1;
		}
	}

	/* draw.c's lit choice (gl_EmitPrimitiveV3DExOne, d_LitTier), written out
	 * in d_ExtLitTier: a local viewer, more than one light, a spot light or
	 * distance attenuation (with a real w, any point light) takes the
	 * multi-light tier -- its local-viewer blocks, or the spot twins' for a
	 * spot light, a real w or colour material, else the plain ones. */
	colmat = (lit && context->ColorMaterial_State) ? 1 : 0;
	lit_n  = 0;
	lit_local = 0;
	lit_spot = 0;
	if (lit)
		d_ExtLitTier(context, real_w, &lit_n, &lit_local, &lit_spot);
	if (colmat && lit_n)
		lit_spot = 1;

	/* The variant path's two fragment twins (draw.c): a smooth point's disc,
	 * not with fog, the alpha test or a second unit; the secondary colour
	 * (GL_SEPARATE_SPECULAR_COLOR) on the one-light shader with unit 0 alone
	 * in GL_MODULATE, and none of colour material, a real w, fog, the alpha
	 * test or a smooth point. */
	alpha = (backend->alpha_test_enable && backend->alpha_func != V3D_ALPHAFUNC_ALWAYS) ? 1 : 0;
	point = (primType == V3D_PRIM_POINTS && context->PointSmooth_State == GL_TRUE &&
	         !backend->fog_enable && !alpha && nunits <= 1) ? 1 : 0;
	sepspec = (lit && !colmat && lit_n == 0 && nunits == 1 && tex[0] != NULL && !cube[0] &&
	           context->LightModelSeparateSpecular && *tex_UnitEnv(context, 0) == GL_MODULATE &&
	           !real_w && !backend->fog_enable && !alpha && !point) ? 1 : 0;

	/* The key: every byte set, the unused ones zero. */
	memset(&key, 0, sizeof(key));
	for (u = 0; u < V3D_GEN_UNITS; u++)
		if (tex[u] != NULL)
			d_ExtUnitKey(context, u, tex[u], cube[u], &key.unit[u]);
	key.colour     = (UBYTE)(colour ? V3D_GEN_COLOUR_VARYING : V3D_GEN_COLOUR_UNIFORM);
	key.fog        = (UBYTE)(backend->fog_enable ? 1 : 0);
	key.alpha_func = (UBYTE)((backend->alpha_test_enable && backend->alpha_func != V3D_ALPHAFUNC_ALWAYS)
	                         ? backend->alpha_func + 1 : 0);
	key.lit        = (UBYTE)(lit ? (lit_n ? lit_n : 1) : 0);
	key.real_w     = (UBYTE)real_w;
	key.local      = (UBYTE)lit_local;
	key.clip       = (UBYTE)nclip;
	key.flags      = (UBYTE)((colmat ? V3D_GEN_F_COLMAT : 0) | ((lit_spot && !lit_local) ? V3D_GEN_F_SPOT : 0) |
	                         (sepspec ? V3D_GEN_F_SEPSPEC : 0) | (point ? V3D_GEN_F_POINT : 0) |
	                         (D_STIPPLED(context, primType) ? V3D_GEN_F_STIPPLE : 0));
	key.logicop    = (UBYTE)(context->ColorLogicOp_State ? context->LogicOp - GL_CLEAR + 1 : 0);

	e = d_ExtProgram(context, &key);
	if (e == NULL)
		return GL_FALSE;
	prog = &e->prog;

	if (tex[1] != NULL)
		g_mgl_mtex_flush_pending = 0;

	sb = &backend->state_buf[backend->build_slot];
	sm = &backend->state_mem[backend->build_slot];
	backend->current_buf = sb;

	/* Each unit's texture and sampler state records, made for this draw
	 * (the variant path's state-record cache is draw.c's). */
	for (u = 0; u < V3D_GEN_UNITS; u++)
		if (tex[u] != NULL)
			v3d_texture_emit_state(&context->device, backend, tex[u], &ts_addr[u], &ss_addr[u],
			                       (short)(context->TexLodBias[u] * 256.0f));

	default_attr_values_address = d_ExtDefaultAttrs(context, sm, sb);

	/* ONE claim: positions (x,y,z, and w for a real w), then per vertex the
	 * enabled units' s,t and the colour (r,g,b,a) or, lit, the normal (and
	 * colour material's colour). A second claim that grew state_buf would
	 * strand the first. */
	pw = real_w ? 4 : 3;
	aw = tcw + (lit ? 3 + (colmat ? 4 : 0) : (colour ? 4 : 0));
	posbuf = (FLOAT*)v3d_cl_claim_fast(&context->device, sm, sb,
	                                    (ULONG)count * (ULONG)(pw + aw) * sizeof(float), &backend->frame);
	if (posbuf == NULL)
		return GL_TRUE;
	attr = posbuf + count * pw;

	/* Each unit's texture matrix: the s,t plane for a 2D texture, the s,t,r
	 * rows for a cube map (texcube.c). */
	for (u = 0; u < V3D_GEN_UNITS; u++)
		tmon[u] = (tex[u] == NULL) ? 0 : cube[u] ? tex_ExtTexMatrix3(context, u, tmu[u])
		                                          : d_ExtTexMatrix(tmu[u], context, u);
	/* Units 2 and 3: an immediate-mode block's own pairs, the side array
	 * filled up to the last vertex; an array draw (or no memory) takes the
	 * current pair for every vertex. */
	imm23 = 0;
	if ((tex[2] != NULL || tex[3] != NULL) && g_mglv3d_vb_gather == 0)
	{
		int maxv = 0;

		for (i = 0; i < count; i++)
		{
			int vi = seq ? i : indices[i];

			if (vi + 1 > maxv)
				maxv = vi + 1;
		}
		vb_ExtTexFill(context, maxv);
		imm23 = (context->ExtTexCoords != NULL && context->ExtTexFilled >= maxv);
	}
	/* A cube map's r: the block's own (ExtTexR, filled like units 2 and 3's
	 * pairs), or the current r for an array draw. And the texgen's per-draw
	 * set-up (the inverse rotation for the normals). */
	immr = 0;
	if (anycube && g_mglv3d_vb_gather == 0)
	{
		int maxv = 0;

		for (i = 0; i < count; i++)
		{
			int vi = seq ? i : indices[i];

			if (vi + 1 > maxv)
				maxv = vi + 1;
		}
		vb_ExtRFill(context, maxv);
		immr = (context->ExtTexR != NULL && context->ExtTexRFilled >= maxv);
	}
	if (anygen)
		tex_ExtGenBegin(context);

	for (i = 0; i < count; i++)
	{
		int vi = seq ? i : indices[i];
		const MGLVertex* v = &vb[vi];
		FLOAT* p = posbuf + i * pw;
		FLOAT* a = attr + i * aw;

		if (!real_w)
		{
			swap_float32_into(&p[0], v->v.x);
			swap_float32_into(&p[1], v->v.y);
			swap_float32_into(&p[2], v->v.z);
		}
		else if (v->q != 1.0f)
		{
			/* The real-w path's glTexCoord4f q: w = 1/q, x,y,z times it. */
			swap_float32_into(&p[0], v->v.x / v->q);
			swap_float32_into(&p[1], v->v.y / v->q);
			swap_float32_into(&p[2], v->v.z / v->q);
			swap_float32_into(&p[3], 1.0f / v->q);
		}
		else
		{
			swap_float32_into(&p[0], v->v.x);
			swap_float32_into(&p[1], v->v.y);
			swap_float32_into(&p[2], v->v.z);
			swap_float32_into(&p[3], v->v.w);
		}
		for (u = 0; u < V3D_GEN_UNITS; u++)
		{
			if (tex[u] == NULL)
				continue;
			if (cube[u] || gen[u] || tmon[u])
			{
				/* s,t,r -- the vertex's, the generated ones over
				 * them, the unit's texture matrix -- and three words for a cube
				 * map, two for a 2D texture. */
				GLfloat str[3];

				if (u == 0)
				{
					str[0] = v->v.u0;
					str[1] = v->v.v0;
				}
				else if (u == 1)
				{
					str[0] = v->v.u1;
					str[1] = v->v.v1;
				}
				else if (imm23)
				{
					str[0] = context->ExtTexCoords[vi * 4 + (u - 2) * 2];
					str[1] = context->ExtTexCoords[vi * 4 + (u - 2) * 2 + 1];
				}
				else
				{
					str[0] = context->CurTexST23[u - 2][0];
					str[1] = context->CurTexST23[u - 2][1];
				}
				str[2] = immr ? context->ExtTexR[vi * 4 + u] : context->CurTexR[u];
				if (gen[u])
					tex_ExtGenVertex(context, u, gen[u], v, str);
				if (tmon[u])
				{
					const float* m = tmu[u];
					GLfloat s0 = str[0], t0 = str[1], r0 = str[2];

					if (cube[u])
					{
						str[0] = m[0] * s0 + m[1] * t0 + m[2]  * r0 + m[3];
						str[1] = m[4] * s0 + m[5] * t0 + m[6]  * r0 + m[7];
						str[2] = m[8] * s0 + m[9] * t0 + m[10] * r0 + m[11];
					}
					else
					{
						str[0] = m[0] * s0 + m[1] * t0 + m[2];
						str[1] = m[3] * s0 + m[4] * t0 + m[5];
					}
				}
				swap_float32_into(&a[0], str[0]);
				swap_float32_into(&a[1], str[1]);
				if (cube[u])
				{
					swap_float32_into(&a[2], str[2]);
					a += 3;
				}
				else
					a += 2;
				continue;
			}
			if (u == 0)
			{
				swap_float32_into(&a[0], v->v.u0);
				swap_float32_into(&a[1], v->v.v0);
			}
			else if (u == 1)
			{
				swap_float32_into(&a[0], v->v.u1);
				swap_float32_into(&a[1], v->v.v1);
			}
			else if (imm23)
			{
				const GLfloat* st = context->ExtTexCoords + vi * 4 + (u - 2) * 2;

				swap_float32_into(&a[0], st[0]);
				swap_float32_into(&a[1], st[1]);
			}
			else
			{
				swap_float32_into(&a[0], context->CurTexST23[u - 2][0]);
				swap_float32_into(&a[1], context->CurTexST23[u - 2][1]);
			}
			a += 2;
		}
		if (lit)
		{
			d_ExtPackNormal(context, v, a);
			if (colmat)
			{
				swap_float32_into(&a[3], v->color.r);
				swap_float32_into(&a[4], v->color.g);
				swap_float32_into(&a[5], v->color.b);
				swap_float32_into(&a[6], v->color.a);
			}
		}
		else if (colour)
		{
			swap_float32_into(&a[0], v->color.r);
			swap_float32_into(&a[1], v->color.g);
			swap_float32_into(&a[2], v->color.b);
			swap_float32_into(&a[3], v->color.a);
		}
	}

	/* The locked index list, rebased and swapped (the variant path's). */
	if (ix != NULL)
	{
		int k;
		int cap_before = sb->capacity;
		const int nidx = ix->nidx;
		const int first = ix->first;

		idxbytes = ((ULONG)nidx * 2 + 3) & ~3UL;
		idxbuf = (UWORD*)v3d_cl_claim_fast(&context->device, sm, sb, idxbytes, &backend->frame);
		if (sb->capacity != cap_before)
		{
			E_FEW(("mglv3d_ExtEmit: state_buf grew while claiming the index buffer -- marking frame corrupted, dropping\n"));
			backend->frame_corrupted = TRUE;
			return GL_TRUE;
		}
		switch (ix->type)
		{
			case GL_UNSIGNED_BYTE:
			{
				const GLubyte *q = (const GLubyte *)ix->indices;
				for (k = 0; k < nidx; k++)
					idxbuf[k] = LE16((UWORD)((int)q[k] - first));
				break;
			}
			case GL_UNSIGNED_SHORT:
			{
				const GLushort *q = (const GLushort *)ix->indices;
				for (k = 0; k < nidx; k++)
					idxbuf[k] = LE16((UWORD)((int)q[k] - first));
				break;
			}
			default:
			{
				const GLuint *q = (const GLuint *)ix->indices;
				for (k = 0; k < nidx; k++)
					idxbuf[k] = LE16((UWORD)(q[k] - (GLuint)first));
				break;
			}
		}
		if (idxbytes > (ULONG)nidx * 2)
			idxbuf[nidx] = 0;
	}

	/* The stipple rows, ahead of the window below: a growth inside it drops
	 * the frame. */
	if (key.flags & V3D_GEN_F_STIPPLE)
	{
		stip = d_ExtStipple(context, sm, sb);
		if (stip == 0)
			return GL_TRUE;
	}

	/* The fragment uniforms, ONE claim, in the order the program reads them. */
	unif_frag_pre_capacity = sb->capacity;
	fu = (ULONG*)v3d_cl_claim_fast(&context->device, sm, sb, (ULONG)(prog->nfu ? prog->nfu : 1) * 4, &backend->frame);
	unif_frag_address = (ULONG)fu;
	d_ExtFragUniforms(context, prog, fu, ts_addr, ss_addr, stip);

	/* The vertex uniforms: the clip planes first, four words each (the
	 * vertex shader reads them ahead of its core's), then the core's block.
	 * The coordinate uniforms are a copy of that block alone. */
	{
		FLOAT* vbase = (FLOAT*)v3d_cl_claim_fast(&context->device, sm, sb,
		                                          (ULONG)nclip * 4 * sizeof(float) + sizeof(v3d_my_uniforms)
		                                            + (lit ? (lit_n ? (colmat ? D_LIT_CM_L_TAIL_BYTES(lit_n)
		                                                            : (lit_spot ? D_LIT_L_TAIL_BYTES(lit_n) : D_LIT_N_TAIL_BYTES(lit_n)))
		                                                            : (colmat ? D_LIT_CM_TAIL_BYTES : D_LIT_TAIL_BYTES)) : 0),
		                                          &backend->frame);

		unif_vex_address = (ULONG)vbase;
		if (nclip)
			d_ExtClipPlanes(context, vbase);
		vu = (v3d_my_uniforms*)(vbase + nclip * 4);
	}
	d_ExtVertexUniforms(context, vu, lit, lit_n, lit_spot, colmat);
	cu = (v3d_my_uniforms*)v3d_cl_claim_fast(&context->device, sm, sb, sizeof(v3d_my_uniforms), &backend->frame);
	unif_coord_address = (ULONG)cu;
	*cu = *vu;

	/* The shader record and its attribute records: position, the texture
	 * coordinates four to a record (up to twelve words, four cube maps), the
	 * colour or normal, and colour material's colour. */
	nrec = 1 + (ULONG)((tcw + 3) / 4) + (ULONG)((lit || colour) ? 1 : 0) + (ULONG)colmat;
	ow = (prog->out_words > prog->in_words) ? prog->out_words : prog->in_words;
	nwords = (sizeof(v3d_gl_shader_state_record) + nrec * sizeof(v3d_gl_shader_state_attribute_record)) / 4;
	sb->used = (sb->used + 31) & ~31;   /* the record 32-aligned (draw.c, d_AlignBuffer) */
	{
		v3d_gl_shader_state_record* shader = (v3d_gl_shader_state_record*)v3d_cl_claim_fast(
			&context->device, sm, sb, nwords * 4, &backend->frame);
		v3d_static_buffer attrs;
		ULONG* swivel;
		ULONG code = (ULONG)e->code.hostptr;
		ULONG stride = (ULONG)aw * sizeof(float);
		int w;

		staterecordAddress = (ULONG)shader;
		memset(shader, 0, nwords * 4);
		shader->enable_clipping = TRUE;
		shader->fragment_shader_uses_real_pixel_centre_w_in_addition_to_centroid_w2 = TRUE;
		/* A smooth point's coordinate: the two implicit varyings, read first
		 * and not counted (draw.c, d_BuildShaderRecord). */
		shader->disable_implicit_point_line_varyings = point ? FALSE : TRUE;
		shader->number_of_varyings_in_fragment_shader = prog->nvary;
		shader->do_scoreboard_wait_on_first_thread_switch = 0;
		/* The alpha test's discard and passthrough depth write: the pair the
		 * variant path sets for its alpha-test shaders (d_BuildShaderRecord). */
		shader->turn_off_early_z_test = prog->zwrite ? TRUE : FALSE;
		shader->fragment_shader_does_z_writes = prog->zwrite ? TRUE : FALSE;
		shader->coordinate_shader_output_vpm_segment_size = 1;
		shader->coordinate_shader_input_vpm_segment_size = 1;
		/* The output: the two sectors every shape uses, which hold the
		 * sixteen words at most (4 + two a unit + four) a 2D draw writes;
		 * the input by the formula, align(words, 8) / 8. The blocks are
		 * shared, so the output is never smaller than the input (MESA's
		 * MAX2). Past sixteen input words, MESA's shared-block value: 1
		 * (v3dx_draw.c, the output segment holding them). */
		shader->vertex_shader_output_vpm_segment_size = (ow > 16) ? (ow + 7) / 8 : 2;
		shader->vertex_shader_input_vpm_segment_size = (prog->in_words > 16) ? 1 : (prog->in_words + 7) / 8;
		shader->address_of_default_attribute_values = LE32(default_attr_values_address);
		shader->fragment_shader_code_address_rshift_3 = code >> 3;
		shader->fragment_shader_uniforms_address = LE32(unif_frag_address);
		shader->fragment_shader_4_way_threadable = TRUE;
		shader->fragment_shader_start_in_final_thread_section = FALSE;
		shader->fragment_shader_propagate_nans = TRUE;
		shader->vertex_shader_code_address_rshift_3 = (code + (ULONG)prog->frag_count * 8) >> 3;
		shader->vertex_shader_uniforms_address = LE32(unif_vex_address);
		shader->vertex_shader_4_way_threadable = TRUE;
		shader->vertex_shader_start_in_final_thread_section = TRUE;
		shader->vertex_shader_propagate_nans = TRUE;
		shader->coordinate_shader_code_address_rshift_3 =
			(code + (ULONG)(prog->frag_count + prog->vert_count) * 8) >> 3;
		shader->coordinate_shader_uniforms_address = LE32(unif_coord_address);
		shader->coordinate_shader_4_way_threadable = TRUE;
		shader->coordinate_shader_start_in_final_thread_section = TRUE;
		shader->coordinate_shader_propagate_nans = TRUE;
		swivel = (ULONG*)shader;
		swivel[3] = LE32(swivel[3]);
		swivel[5] = LE32(swivel[5]);
		swivel[7] = LE32(swivel[7]);

		attrs.start      = (v3d_u8*)shader + sizeof(v3d_gl_shader_state_record);
		attrs.used       = 0;
		attrs.capacity   = nrec * sizeof(v3d_gl_shader_state_attribute_record);
		attrs.overflowed = 0;
		backend->current_buf = &attrs;
		glShaderStateAttributeRecord(backend, posbuf, FALSE, FALSE, FALSE, real_w ? v3d_VEC_4 : v3d_VEC_3,
		                              v3d_ATTRIBUTE_FLOAT, (UBYTE)pw, (UBYTE)pw, 0, (ULONG)pw * sizeof(float), 0xFFFFFF);
		for (w = 0; w < tcw; w += 4)
			glShaderStateAttributeRecord(backend, attr + w, FALSE, FALSE, FALSE, v3d_VEC_4,
			                              v3d_ATTRIBUTE_FLOAT, (UBYTE)((tcw - w > 4) ? 4 : tcw - w), 0, 0, stride, 0xFFFFFF);
		if (lit)
			glShaderStateAttributeRecord(backend, attr + tcw, FALSE, FALSE, FALSE, v3d_VEC_3,
			                              v3d_ATTRIBUTE_FLOAT, 3, 0, 0, stride, 0xFFFFFF);
		if (colmat)
			glShaderStateAttributeRecord(backend, attr + tcw + 3, FALSE, FALSE, FALSE, v3d_VEC_4,
			                              v3d_ATTRIBUTE_FLOAT, 4, 0, 0, stride, 0xFFFFFF);
		else if (colour && !lit)
			glShaderStateAttributeRecord(backend, attr + tcw, FALSE, FALSE, FALSE, v3d_VEC_4,
			                              v3d_ATTRIBUTE_FLOAT, 4, 0, 0, stride, 0xFFFFFF);
	}

	/* The binning commit: the variant path's, from ClipWindow on, every
	 * packet sent (no dedup here; mglv3d_ExtForget below). */
	backend->current_buf = &backend->binning_buf[backend->build_slot];
	{
		UWORD r[8];

		d_ExtClipRect(context, r);
		ClipWindow(backend, r[0], r[1], r[2], r[3]);
		d_ExtCullBlendState(context, r[4], r[5], r[6], r[7], primType);
	}

	if (sb->capacity != unif_frag_pre_capacity)
	{
		E_FEW(("mglv3d_ExtEmit: state_buf grew mid-sequence building this draw's uniforms -- marking frame corrupted, dropping\n"));
		backend->frame_corrupted = TRUE;
		mglv3d_ExtForget();
		return GL_TRUE;
	}

	d_ExtEnsureDrawState(backend);

	/* The colour varyings flat while draw.c's d_FlatHw draws (its smooth
	 * colour, the provoking vertex's), else none. */
	d_ExtFlatShade(backend, (g_mglv3d_flat_hw && smooth && prog->colour_vary != 0xFF)
	                        ? ((sepspec ? 0x7FUL : 0xFUL) << prog->colour_vary) : 0UL);

	/* MESA re-sends TRANSFORM_FEEDBACK_SPECS when the primitive changes;
	 * every extended draw sends it. */
	TransformFeedbackSpecs(backend, FALSE, 0);

	/* The mid-frame texture reuse stamp, every unit sampled (see the variant
	 * path's binning commit). */
	for (u = 0; u < V3D_GEN_UNITS; u++)
		if (tex[u] != NULL)
			tex[u]->last_draw_frame = (v3d_u32)g_mglv3d_frame_number;

	/* More than sixteen output words (three VPM sectors a vertex, cube maps'
	 * three-word coordinates): the VCM cache at two batches for this draw,
	 * MESA's lower bound, so the larger segments fit wherever four did not;
	 * the pass's four (gl_EnsureDrawState) again after it. */
	if (ow > 16)
		VCMCacheSize(backend, 2, 2);

	glShaderState(backend, staterecordAddress, nrec);

	if (ix != NULL)
	{
		IndexBufferSetup(backend, (ULONG)idxbuf, idxbytes);
		IndexedPrimList(backend, primType, v3d_INDEX_TYPE_16_BIT, (ULONG)ix->nidx, FALSE, 0);
	}
	else
	{
		for (i = 0; i < count; i += chunk_size)
			VertexArrayPrims(backend, primType, (ULONG)chunk_size, (ULONG)i);
	}

	if (ow > 16)
		VCMCacheSize(backend, 4, 4);

	/* draw.c's dedup cache does not know what this draw sent: its next draw
	 * sends everything again. */
	mglv3d_ExtForget();
	return GL_TRUE;
}

/* M's inverse-transpose rows for the skinned lit shader, three words and a
 * zero each: the cofactors over the determinant, the cofactors alone for a
 * singular M (the shader renormalises the blended normal). */
static void d_ExtSkinNormalRows(const Matrix* M, ULONG* p)
{
	#define e(r, c) (M->v[(c) * 4 + (r)])
	GLfloat f[9], det, s;
	int i;

	f[0] = e(1, 1) * e(2, 2) - e(1, 2) * e(2, 1);
	f[1] = e(1, 2) * e(2, 0) - e(1, 0) * e(2, 2);
	f[2] = e(1, 0) * e(2, 1) - e(1, 1) * e(2, 0);
	f[3] = e(0, 2) * e(2, 1) - e(0, 1) * e(2, 2);
	f[4] = e(0, 0) * e(2, 2) - e(0, 2) * e(2, 0);
	f[5] = e(0, 1) * e(2, 0) - e(0, 0) * e(2, 1);
	f[6] = e(0, 1) * e(1, 2) - e(0, 2) * e(1, 1);
	f[7] = e(0, 2) * e(1, 0) - e(0, 0) * e(1, 2);
	f[8] = e(0, 0) * e(1, 1) - e(0, 1) * e(1, 0);
	det = e(0, 0) * f[0] + e(0, 1) * f[1] + e(0, 2) * f[2];
	#undef e
	s = (det != 0.0f) ? 1.0f / det : 1.0f;
	for (i = 0; i < 12; i++)
		swap_float32_into(&p[i], ((i & 3) == 3) ? 0.0f : f[(i >> 2) * 3 + (i & 3)] * s);
}

/*
 * A skinned draw's vertex uniforms and its palette, as draw.c's d_SkinUniforms
 * writes them for the skinned shaders (47 words: scale_p, scale_p_y, the
 * palette's address, the index mask and fill, c, a and b, twelve TMU configs,
 * the projection, z_scale, z_offset), then the enabled clip planes in eye
 * space, four words each, which the generated skinned shader reads last.
 * With a blended normal (nn: lit, or texgen reading it), each matrix's
 * inverse-transpose rows 3072 bytes past the palette; lit, the tail after
 * the planes (d_ExtLitTail). Texgen's words (d_ExtSkinTgWords) go after the
 * TMU configs, and then *csu is a copy of the 47 words without them, for the
 * coordinate shader; else 0. *mix: the constant indices 0,1,2,3 when the
 * draw has no index array. ONE claim for the words, so the planes follow the
 * block. Returns its address.
 */
static int d_ExtSkinTgWords(GLcontext context, const V3DGenKey* key, ULONG* w);

static ULONG d_ExtSkinUniforms(GLcontext context, const d_vbo_draw* d, v3d_mem* sm, v3d_static_buffer* sb,
                               int nclip, ULONG* mix, int lit, int lit_n, int lit_spot, int colmat,
                               int nn, const V3DGenKey* key, ULONG* csu)
{
	V3DContext* backend = &context->backend;
	const Matrix *P = CurrentP;
	GLfloat a[4], b[4], c[4];
	UBYTE *raw;
	ULONG *pal, *u, fill, tail;
	int i, r, k, n = context->ActiveVertexUnits, ws = d->wsize, nt = d_ExtSkinTgWords(context, key, NULL), pb;
	int count = context->MatrixPalette_State ? MGL_MAX_PALETTE_MATRICES : MGL_MAX_VERTEX_UNITS;
	int is = d->isize;

	/* Unblended (d->unblend): the modelview in all four entries, one weight
	 * of 1, the constant indices 0,1,2,3. */
	if (d->unblend)
	{
		n = ws = 1;
		is = count = MGL_MAX_VERTEX_UNITS;
	}
	tail = !lit ? 0 : (lit_n ? (colmat ? D_LIT_CM_L_TAIL_BYTES(lit_n)
	                                  : (lit_spot ? D_LIT_L_TAIL_BYTES(lit_n) : D_LIT_N_TAIL_BYTES(lit_n)))
	                         : (colmat ? D_LIT_CM_TAIL_BYTES : D_LIT_TAIL_BYTES));
	raw = (UBYTE *)v3d_cl_claim_fast(&context->device, sm, sb,
	                                 MGL_MAX_PALETTE_MATRICES * (nn ? 96 : 48) + 16, &backend->frame);
	pal = (ULONG *)(((ULONG)raw + 15) & ~15UL);
	for (i = 0; i < count; i++)
	{
		const Matrix *M = d->unblend ? CurrentMV : p_UnitMatrix(context, i, i);

		for (r = 0; r < 3; r++)
			for (k = 0; k < 4; k++)
				swap_float32_into(&pal[i * 12 + r * 4 + k], M->v[k * 4 + r]);
		if (nn)
			d_ExtSkinNormalRows(M, &pal[(MGL_MAX_PALETTE_MATRICES + i) * 12]);
	}

	for (k = 0; k < 4; k++)
	{
		a[k] = (k < n && k < ws) ? 1.0f : 0.0f;
		b[k] = 0.0f;
		c[k] = 0.0f;
	}
	if (context->WeightSumUnity_State && !d->unblend && ws < MGL_MAX_VERTEX_UNITS)
	{
		for (k = 0; k < ws; k++)
			c[k] = 1.0f;
		if (ws < n)
			b[ws] = 1.0f;
	}

	u = (ULONG *)v3d_cl_claim_fast(&context->device, sm, sb, (47 + nt + 4 * nclip) * sizeof(ULONG) + tail, &backend->frame);
	swap_float32_into(&u[0], context->sx * 2.0f);
	swap_float32_into(&u[1], context->sy * context->DrawYScale);
	u[2] = LE32((ULONG)pal);
	u[3] = LE32(is >= 4 ? 0xFFFFFFFFUL : (1UL << (8 * is)) - 1);
	for (fill = 0, k = is; k < 4; k++)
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
	pb = 29 + d_ExtSkinTgWords(context, key, &u[29]);
	for (r = 0; r < 4; r++)
		for (k = 0; k < 4; k++)
			swap_float32_into(&u[pb + r * 4 + k], P->v[k * 4 + r]);
	swap_float32_into(&u[pb + 16], context->sz);
	swap_float32_into(&u[pb + 17], context->az);
	for (i = 0, k = pb + 18; i < MGL_MAX_CLIP_PLANES; i++)
		if (context->ClipPlaneMask & (1U << i))
			for (r = 0; r < 4; r++)
				swap_float32_into(&u[k++], context->ClipPlane[i][r]);
	if (lit)
		d_ExtLitTail(context, (FLOAT *)&u[k], lit_n, lit_spot, colmat, 1);

	*csu = 0;
	if (nt)
	{
		ULONG *cs = (ULONG *)v3d_cl_claim_fast(&context->device, sm, sb, 47 * sizeof(ULONG), &backend->frame);

		for (i = 0; i < 29; i++)
			cs[i] = u[i];
		for (i = 0; i < 18; i++)
			cs[29 + i] = u[pb + i];
		*csu = (ULONG)cs;
	}

	*mix = 0;
	if (!d->mix)
	{
		UBYTE *m = (UBYTE *)v3d_cl_claim_fast(&context->device, sm, sb, 4, &backend->frame);

		m[0] = 0; m[1] = 1; m[2] = 2; m[3] = 3;
		*mix = (ULONG)m;
	}
	return (ULONG)u;
}

typedef char d_skin_units_check[(D_SKIN_UNITS == V3D_GEN_UNITS) ? 1 : -1];

/* Unit u's texgen in a blended draw: the key's gen byte for the coordinates
 * the GPU makes from the blended eye position and normal (EYE_LINEAR,
 * SPHERE_MAP, REFLECTION_MAP, NORMAL_MAP), *obj a bit for each OBJECT_LINEAR
 * one, made from the object position here, and *nn when one reads the
 * normal. r only with three coordinates (cube). */
static UBYTE d_ExtSkinGen(GLcontext context, int u, int cube, int* obj, int* nn)
{
	int c, m[3] = { V3D_GEN_TG_NONE, V3D_GEN_TG_NONE, V3D_GEN_TG_NONE };

	*obj = 0;
	for (c = 0; c < (cube ? 3 : 2); c++)
	{
		GLenum mode = *tex_GenMode(context, u, c);

		if (!*tex_GenOn(context, u, c))
			continue;
		if (mode == GL_OBJECT_LINEAR)
			*obj |= 1 << c;
		else if (mode == GL_EYE_LINEAR)
			m[c] = V3D_GEN_TG_EYE;
		else if (mode == GL_SPHERE_MAP && c < 2)
			m[c] = V3D_GEN_TG_SPHERE;
		else if (mode == GL_REFLECTION_MAP)
			m[c] = V3D_GEN_TG_REFL;
		else if (mode == GL_NORMAL_MAP)
			m[c] = V3D_GEN_TG_NORMAL;
		if (m[c] >= V3D_GEN_TG_SPHERE)
			*nn = 1;
	}
	return (UBYTE)V3D_GEN_TG_GEN(m[0], m[1], m[2]);
}

/* The uniform words a skinned key's gen reads (v3d_assembler.c,
 * gen_skin_texgen), at u when u is not NULL: per unit in order, each EYE
 * coordinate's plane, then the texture matrix -- s,t rows of 3 (a b tx,
 * c d ty) for two coordinates, s,t,r rows of 4 for three; the identity's when
 * the unit has none. Returns their count. */
static int d_ExtSkinTgWords(GLcontext context, const V3DGenKey* key, ULONG* w)
{
	static const float id2[6] = { 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f };
	static const float id3[12] = { 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f };
	float m[12];
	int u, c, i, n = 0;

	for (u = 0; u < V3D_GEN_UNITS; u++)
	{
		const V3DGenUnit* U = &key->unit[u];
		int nc = (U->target != V3D_GEN_TARGET_2D) ? 3 : 2;
		const float* mm;

		if (!U->gen)
			continue;
		for (c = 0; c < nc; c++)
		{
			if (((c < 2) ? (U->gen >> (3 * c)) & 7 : (U->gen >> 6) & 3) != V3D_GEN_TG_EYE)
				continue;
			for (i = 0; i < 4; i++, n++)
				if (w)
					swap_float32_into(&w[n], tex_GenEyePlane(context, u, c)[i]);
		}
		if (nc == 2)
			mm = d_ExtTexMatrix(m, context, u) ? m : id2;
		else
			mm = tex_ExtTexMatrix3(context, u, m) ? m : id3;
		for (i = 0; i < nc * (nc + 1); i++, n++)
			if (w)
				swap_float32_into(&w[n], mm[i]);
	}
	return n;
}

/*
 * A packed blended draw (draw.c, d_SkinDraw): the units it samples, as
 * mglv3d_ExtEmit finds them, and their texgen (d_ExtSkinGen). 1: the
 * generated program draws it -- a unit above 0, a cube map, a texture
 * matrix, texgen, or units that make any draw an extended one; 0: the
 * built-in skinned shaders may. imm: an immediate block of n vertices, whose
 * units 2-3 and r come from its side arrays.
 */
int mglv3d_ExtSkinUnits(GLcontext context, d_skin_units* su, int imm, int n)
{
	int u, ext = 0, any23 = 0, anycube = 0;

	memset(su, 0, sizeof(*su));
	for (u = 0; u < V3D_GEN_UNITS; u++)
	{
		if (tex_ExtUnitTexture(context, u, &su->cube[u]) == NULL)
		{
			su->cube[u] = 0;
			continue;
		}
		su->gpu[u] = d_ExtSkinGen(context, u, su->cube[u], &su->obj[u], &su->nn);
		su->on[u] = 1;
		su->tcw += su->cube[u] ? 3 : 2;
		su->tmon[u] = su->cube[u] ? tex_ExtTexMatrix3(context, u, su->tm[u])
		                          : d_ExtTexMatrix(su->tm[u], context, u);
		if (u > 0 || su->cube[u] || su->tmon[u] || su->gpu[u] || su->obj[u])
			ext = 1;
		any23 |= (u >= 2);
		anycube |= su->cube[u];
	}
	if (tex_UnitsExtended(context))
		ext = 1;
	if (imm && any23)
	{
		vb_ExtTexFill(context, n);
		su->imm23 = (context->ExtTexCoords != NULL && context->ExtTexFilled >= n);
	}
	if (imm && anycube)
	{
		vb_ExtRFill(context, n);
		su->immr = (context->ExtTexR != NULL && context->ExtTexRFilled >= n);
	}
	return ext;
}

/* Vertex v's coordinates for every unit su samples, swapped, into a: its
 * own, or units 2-3 and r from the side arrays (vertex vi) or the current
 * values, the object-linear ones generated, then the unit's texture matrix
 * -- mglv3d_ExtEmit's; with eye-space texgen the GPU applies the matrix. */
void mglv3d_ExtSkinCoords(GLcontext context, const d_skin_units* su, const MGLVertex* v, int vi, FLOAT* a)
{
	int u;

	for (u = 0; u < V3D_GEN_UNITS; u++)
	{
		GLfloat str[3];

		if (!su->on[u])
			continue;
		if (u == 0)
		{
			str[0] = v->v.u0;
			str[1] = v->v.v0;
		}
		else if (u == 1)
		{
			str[0] = v->v.u1;
			str[1] = v->v.v1;
		}
		else if (su->imm23)
		{
			str[0] = context->ExtTexCoords[vi * 4 + (u - 2) * 2];
			str[1] = context->ExtTexCoords[vi * 4 + (u - 2) * 2 + 1];
		}
		else
		{
			str[0] = context->CurTexST23[u - 2][0];
			str[1] = context->CurTexST23[u - 2][1];
		}
		str[2] = su->immr ? context->ExtTexR[vi * 4 + u] : context->CurTexR[u];
		if (su->obj[u])
			tex_ExtGenVertex(context, u, su->obj[u], v, str);
		if (su->tmon[u] && !su->gpu[u])
		{
			const float* m = su->tm[u];
			GLfloat s0 = str[0], t0 = str[1], r0 = str[2];

			if (su->cube[u])
			{
				str[0] = m[0] * s0 + m[1] * t0 + m[2]  * r0 + m[3];
				str[1] = m[4] * s0 + m[5] * t0 + m[6]  * r0 + m[7];
				str[2] = m[8] * s0 + m[9] * t0 + m[10] * r0 + m[11];
			}
			else
			{
				str[0] = m[0] * s0 + m[1] * t0 + m[2];
				str[1] = m[3] * s0 + m[4] * t0 + m[5];
			}
		}
		swap_float32_into(&a[0], str[0]);
		swap_float32_into(&a[1], str[1]);
		if (su->cube[u])
		{
			swap_float32_into(&a[2], str[2]);
			a += 3;
		}
		else
			a += 2;
	}
}

/* Vertex v's normal and, cm, its colour for colour material, swapped, into
 * a: a lit packed blended draw's (draw.c, d_SkinDraw), as mglv3d_ExtEmit packs. */
void mglv3d_ExtSkinNormal(GLcontext context, const MGLVertex* v, FLOAT* a, int cm)
{
	d_ExtPackNormal(context, v, a);
	if (cm)
	{
		swap_float32_into(&a[3], v->color.r);
		swap_float32_into(&a[4], v->color.g);
		swap_float32_into(&a[5], v->color.b);
		swap_float32_into(&a[6], v->color.a);
	}
}

/*
 * A SKINNED draw for the generated program: a buffer-object one with a clip
 * plane, the logic op or a stippled polygon (draw.c's d_ExtDraw, for a
 * D_SR_SKIN draw), or a packed one (d->ext, draw.c's d_SkinDraw), which may
 * also sample any units, be lit, generate coordinates (texgen; the normal
 * in d->ext_nrm when lit or a mode reads it) and carry a real w (d->realw,
 * the position x,y,z,w); a smooth point is a disc where mglv3d_ExtEmit
 * makes one. Smooth -- a lit GL_FLAT one
 * with its colour varyings flat while g_mglv3d_flat_hw is set -- with the
 * skinned vertex shader and the distances added. FALSE: a shape this does
 * not cover, nothing claimed, and the caller draws it unblended -- a
 * program the generator refuses, or for a buffer-object draw
 * lighting, a texture on another unit, a cube map, a texture matrix, no
 * plane, or units that make the draw an extended one by themselves
 * (tex_UnitsExtended).
 */
GLboolean mglv3d_ExtEmitSkin(GLcontext context, const d_vbo_draw* d, UBYTE primType, int count, int chunk_size)
{
	V3DContext* backend = &context->backend;
	V3DTexture* tex[V3D_GEN_UNITS];
	V3DGenKey key;
	d_ext_prog* e;
	const V3DGenProgram* prog;
	v3d_static_buffer* sb;
	v3d_mem* sm;
	ULONG ts_addr[V3D_GEN_UNITS], ss_addr[V3D_GEN_UNITS];
	ULONG *fu, mix, colk = 0, wk = 0, stip = 0;
	ULONG default_attr_values_address, unif_frag_address, unif_vex_address, staterecordAddress, nrec, nwords;
	int unif_frag_pre_capacity;
	int cube[V3D_GEN_UNITS];
	int u, i, nunits = 0, nclip = 0, ow, wn;
	int lit, colmat, lit_n = 0, lit_local = 0, lit_spot = 0, sepspec, nn = 0, obj, anytg = 0, point;
	UBYTE kg[V3D_GEN_UNITS];
	ULONG csu;
	float tm[6];

	if (backend->frame_corrupted)
		return GL_TRUE;
	for (i = 0; i < MGL_MAX_CLIP_PLANES; i++)
		if (context->ClipPlaneMask & (1U << i))
			nclip++;
	if ((!d->ext && !d->tg && nclip == 0 && !context->ColorLogicOp_State && !D_STIPPLED(context, primType)) ||
	    (context->Lighting_State && d->ext_nrm == NULL) || !d->colour ||
	    (context->ShadeModel != GL_SMOOTH && !(d->tg && d->col == NULL)) ||
	    (!d->ext && tex_UnitsExtended(context)))
		return GL_FALSE;
	/* A packed draw carries every sampling unit's coordinates, the matrix
	 * applied unless the GPU generates some (kg); a buffer-object draw unit
	 * 0's 2D s,t alone, or with texgen (d->tg) both made on the GPU, its
	 * texture matrix applied there. The normal with them (nn): lit, or texgen
	 * reading it. */
	for (u = 0; u < V3D_GEN_UNITS; u++)
	{
		kg[u] = 0;
		tex[u] = tex_ExtUnitTexture(context, u, &cube[u]);
		if (tex[u] == NULL)
			continue;
		kg[u] = d_ExtSkinGen(context, u, cube[u], &obj, &nn);
		if (!d->ext && (u > 0 || cube[u] || obj ||
		                (d->tg ? ((kg[u] & 7) == 0 || (kg[u] & 0x38) == 0)
		                       : (!d->tex || d_ExtTexMatrix(tm, context, 0) || kg[u]))))
			return GL_FALSE;
		anytg |= kg[u];
		nunits++;
	}
	nn |= context->Lighting_State ? 1 : 0;
	if (nn && d->ext_nrm == NULL)
		return GL_FALSE;

	backend->fog_enable = context->Fog_State;
	if (backend->fog_enable)
	{
		backend->fog_start = (float)context->FogStart;
		backend->fog_end = (float)context->FogEnd;
	}
	/* Lit: mglv3d_ExtEmit's tiers and secondary colour, no real w (the
	 * shader divides the blended position by w itself); colour material
	 * when d_SkinDraw packed its colour, the spot twins' words on the
	 * multi-light tier. */
	lit    = context->Lighting_State ? 1 : 0;
	colmat = (lit && context->ColorMaterial_State && d->ext_cm) ? 1 : 0;
	if (lit)
		d_ExtLitTier(context, 0, &lit_n, &lit_local, &lit_spot);
	if (colmat && lit_n)
		lit_spot = 1;
	/* A smooth point's disc as mglv3d_ExtEmit's: not with fog, the alpha
	 * test or a second unit, which keep it square. */
	point = (primType == V3D_PRIM_POINTS && context->PointSmooth_State == GL_TRUE && !backend->fog_enable &&
	         !(backend->alpha_test_enable && backend->alpha_func != V3D_ALPHAFUNC_ALWAYS) && nunits <= 1) ? 1 : 0;
	sepspec = (lit && !colmat && lit_n == 0 && nunits == 1 && tex[0] != NULL && !cube[0] &&
	           context->LightModelSeparateSpecular && *tex_UnitEnv(context, 0) == GL_MODULATE && !point &&
	           !backend->fog_enable && !(backend->alpha_test_enable && backend->alpha_func != V3D_ALPHAFUNC_ALWAYS)) ? 1 : 0;
	memset(&key, 0, sizeof(key));
	for (u = 0; u < V3D_GEN_UNITS; u++)
		if (tex[u] != NULL)
		{
			d_ExtUnitKey(context, u, tex[u], cube[u], &key.unit[u]);
			key.unit[u].gen = kg[u];
		}
	key.tg         = (UBYTE)((anytg && (context->Normalize_State || context->RescaleNormal_State))
	                         ? V3D_GEN_TG_NORMALIZE : 0);
	key.colour     = V3D_GEN_COLOUR_VARYING;
	key.fog        = (UBYTE)(backend->fog_enable ? 1 : 0);
	key.alpha_func = (UBYTE)((backend->alpha_test_enable && backend->alpha_func != V3D_ALPHAFUNC_ALWAYS)
	                         ? backend->alpha_func + 1 : 0);
	key.lit        = (UBYTE)(lit ? (lit_n ? lit_n : 1) : 0);
	key.local      = (UBYTE)lit_local;
	key.clip       = (UBYTE)nclip;
	key.real_w     = (UBYTE)(d->realw ? 1 : 0);
	key.flags      = (UBYTE)(V3D_GEN_F_SKIN | (D_STIPPLED(context, primType) ? V3D_GEN_F_STIPPLE : 0) |
	                         (point ? V3D_GEN_F_POINT : 0) |
	                         (colmat ? V3D_GEN_F_COLMAT : 0) | ((lit_spot && !lit_local) ? V3D_GEN_F_SPOT : 0) |
	                         (sepspec ? V3D_GEN_F_SEPSPEC : 0));
	key.logicop    = (UBYTE)(context->ColorLogicOp_State ? context->LogicOp - GL_CLEAR + 1 : 0);
	e = d_ExtProgram(context, &key);
	if (e == NULL)
		return GL_FALSE;
	prog = &e->prog;

	sb = &backend->state_buf[backend->build_slot];
	sm = &backend->state_mem[backend->build_slot];
	if (tex[1] != NULL)
		g_mgl_mtex_flush_pending = 0;
	backend->current_buf = sb;
	for (u = 0; u < V3D_GEN_UNITS; u++)
		if (tex[u] != NULL)
			v3d_texture_emit_state(&context->device, backend, tex[u], &ts_addr[u], &ss_addr[u],
			                       (short)(context->TexLodBias[u] * 256.0f));
	default_attr_values_address = d_ExtDefaultAttrs(context, sm, sb);
	/* The current colour, four bytes read at stride 0, for a draw with no
	 * colour array (fixed_color lies in memory as R,G,B,A). */
	if (d->col == NULL)
	{
		ULONG* k = (ULONG*)v3d_cl_claim_fast(&context->device, sm, sb, sizeof(ULONG), &backend->frame);

		if (k == NULL)
			return GL_TRUE;
		*k = LE32(backend->fixed_color);
		colk = (ULONG)k;
	}
	/* Unblended: the weight 1.0, read at stride 0. */
	if (d->unblend)
	{
		ULONG* k = (ULONG*)v3d_cl_claim_fast(&context->device, sm, sb, sizeof(ULONG), &backend->frame);

		if (k == NULL)
			return GL_TRUE;
		swap_float32_into(k, 1.0f);
		wk = (ULONG)k;
	}
	/* The palette and vertex uniforms before the fragment-uniform window
	 * below: their 3 KB can grow state_buf, and a growth inside it drops the
	 * frame (draw.c's order). */
	unif_vex_address = d_ExtSkinUniforms(context, d, sm, sb, nclip, &mix, lit, lit_n, lit_spot, colmat,
	                                     nn, &key, &csu);
	if (D_STIPPLED(context, primType))
	{
		stip = d_ExtStipple(context, sm, sb);
		if (stip == 0)
			return GL_TRUE;
	}

	unif_frag_pre_capacity = sb->capacity;
	fu = (ULONG*)v3d_cl_claim_fast(&context->device, sm, sb, (ULONG)(prog->nfu ? prog->nfu : 1) * 4, &backend->frame);
	unif_frag_address = (ULONG)fu;
	d_ExtFragUniforms(context, prog, fu, ts_addr, ss_addr, stip);

	/* The records in the skinned shaders' input order: position, each unit's
	 * coordinates, the colour bytes -- lit, the normal and colour material's
	 * colour -- the weights, the index word (draw.c, D_SR_SKIN). */
	nrec = 4 + (ULONG)nunits + (ULONG)(nn && !lit) + (ULONG)colmat;
	ow = (prog->out_words > prog->in_words) ? prog->out_words : prog->in_words;
	nwords = (sizeof(v3d_gl_shader_state_record) + nrec * sizeof(v3d_gl_shader_state_attribute_record)) / 4;
	sb->used = (sb->used + 31) & ~31;
	{
		v3d_gl_shader_state_record* shader = (v3d_gl_shader_state_record*)v3d_cl_claim_fast(
			&context->device, sm, sb, nwords * 4, &backend->frame);
		v3d_static_buffer attrs;
		ULONG* swivel;
		ULONG code = (ULONG)e->code.hostptr;

		staterecordAddress = (ULONG)shader;
		memset(shader, 0, nwords * 4);
		shader->enable_clipping = TRUE;
		shader->fragment_shader_uses_real_pixel_centre_w_in_addition_to_centroid_w2 = TRUE;
		shader->disable_implicit_point_line_varyings = point ? FALSE : TRUE;
		shader->number_of_varyings_in_fragment_shader = prog->nvary;
		shader->do_scoreboard_wait_on_first_thread_switch = 0;
		shader->turn_off_early_z_test = prog->zwrite ? TRUE : FALSE;
		shader->fragment_shader_does_z_writes = prog->zwrite ? TRUE : FALSE;
		/* The skinned coordinate shader reads 3 + 4 + 1 = 8 words, one
		 * sector, or with a real w 9, two: its output never less, its input
		 * MESA's 1 for a shared block. The vertex shader 12 and the
		 * coordinates, its output never less; past sixteen input words,
		 * mglv3d_ExtEmit's 1. */
		shader->coordinate_shader_output_vpm_segment_size = d->realw ? 2 : 1;
		shader->coordinate_shader_input_vpm_segment_size = 1;
		shader->vertex_shader_output_vpm_segment_size = (ow > 16) ? (ow + 7) / 8 : 2;
		shader->vertex_shader_input_vpm_segment_size = (prog->in_words > 16) ? 1 : (prog->in_words + 7) / 8;
		shader->address_of_default_attribute_values = LE32(default_attr_values_address);
		shader->fragment_shader_code_address_rshift_3 = code >> 3;
		shader->fragment_shader_uniforms_address = LE32(unif_frag_address);
		shader->fragment_shader_4_way_threadable = TRUE;
		shader->fragment_shader_start_in_final_thread_section = FALSE;
		shader->fragment_shader_propagate_nans = TRUE;
		shader->vertex_shader_code_address_rshift_3 = (code + (ULONG)prog->frag_count * 8) >> 3;
		shader->vertex_shader_uniforms_address = LE32(unif_vex_address);
		shader->vertex_shader_4_way_threadable = TRUE;
		shader->vertex_shader_start_in_final_thread_section = TRUE;
		shader->vertex_shader_propagate_nans = TRUE;
		shader->coordinate_shader_code_address_rshift_3 =
			(code + (ULONG)(prog->frag_count + prog->vert_count) * 8) >> 3;
		shader->coordinate_shader_uniforms_address = LE32(csu ? csu : unif_vex_address);
		shader->coordinate_shader_4_way_threadable = TRUE;
		shader->coordinate_shader_start_in_final_thread_section = TRUE;
		shader->coordinate_shader_propagate_nans = TRUE;
		swivel = (ULONG*)shader;
		swivel[3] = LE32(swivel[3]);
		swivel[5] = LE32(swivel[5]);
		swivel[7] = LE32(swivel[7]);

		attrs.start      = (v3d_u8*)shader + sizeof(v3d_gl_shader_state_record);
		attrs.used       = 0;
		attrs.capacity   = nrec * sizeof(v3d_gl_shader_state_attribute_record);
		attrs.overflowed = 0;
		backend->current_buf = &attrs;
		wn = d->unblend ? 1 : d->wsize;
		glShaderStateAttributeRecord(backend, d->pos, FALSE, FALSE, FALSE, d->realw ? v3d_VEC_4 : v3d_VEC_3,
		                              v3d_ATTRIBUTE_FLOAT, d->realw ? 4 : 3, d->realw ? 4 : 3, 0,
		                              d->pos_stride, d->max_index);
		if (d->ext)
		{
			ULONG off = 0;

			for (u = 0; u < V3D_GEN_UNITS; u++)
			{
				int nc = cube[u] ? 3 : 2;

				if (tex[u] == NULL)
					continue;
				glShaderStateAttributeRecord(backend, (APTR)((UBYTE*)d->ext_tex + off), FALSE, FALSE, FALSE,
				                              (UBYTE)nc, v3d_ATTRIBUTE_FLOAT, nc, 0, 0, d->ext_stride, d->max_index);
				off += (ULONG)nc * 4;
			}
		}
		/* With texgen the shader does not read the two coordinate words (it
		 * makes them): the position record fills them. */
		else if (tex[0] != NULL)
			glShaderStateAttributeRecord(backend, d->tg ? d->pos : d->tex, FALSE, FALSE, FALSE, v3d_VEC_2,
			                              v3d_ATTRIBUTE_FLOAT, 2, 0, 0, d->tg ? d->pos_stride : d->tex_stride,
			                              d->max_index);
		if (nn)
			glShaderStateAttributeRecord(backend, d->ext_nrm, FALSE, FALSE, FALSE, v3d_VEC_3,
			                              v3d_ATTRIBUTE_FLOAT, 3, 0, 0, d->ext_nrm_stride, d->max_index);
		if (lit)
		{
			if (colmat)
				glShaderStateAttributeRecord(backend, d->ext_nrm + 3, FALSE, FALSE, FALSE, v3d_VEC_4,
				                              v3d_ATTRIBUTE_FLOAT, 4, 0, 0, d->ext_nrm_stride, d->max_index);
		}
		else
			glShaderStateAttributeRecord(backend, d->col ? (APTR)d->col : (APTR)colk, FALSE, TRUE, FALSE, v3d_VEC_4,
			                              v3d_ATTRIBUTE_BYTE, 4, 0, 0, d->col ? d->col_stride : 0, d->max_index);
		glShaderStateAttributeRecord(backend, d->unblend ? (APTR)wk : (APTR)d->wgt, FALSE, FALSE, FALSE,
		                              (UBYTE)(wn == 4 ? v3d_VEC_4 : wn), v3d_ATTRIBUTE_FLOAT, 4, 4, 0,
		                              d->unblend ? 0 : d->wgt_stride, d->max_index);
		glShaderStateAttributeRecord(backend, d->mix ? (APTR)d->mix : (APTR)mix, TRUE, FALSE, FALSE,
		                              v3d_VEC_1, v3d_ATTRIBUTE_INT, 1, 1, 0,
		                              d->mix ? d->mix_stride : 0, d->max_index);
	}

	backend->current_buf = &backend->binning_buf[backend->build_slot];
	{
		UWORD r[8];

		d_ExtClipRect(context, r);
		ClipWindow(backend, r[0], r[1], r[2], r[3]);
		d_ExtCullBlendState(context, r[4], r[5], r[6], r[7], primType);
	}
	if (sb->capacity != unif_frag_pre_capacity)
	{
		E_FEW(("mglv3d_ExtEmitSkin: state_buf grew mid-sequence building this draw's uniforms -- marking frame corrupted, dropping\n"));
		backend->frame_corrupted = TRUE;
		mglv3d_ExtForget();
		return GL_TRUE;
	}
	d_ExtEnsureDrawState(backend);
	d_ExtFlatShade(backend, (lit && g_mglv3d_flat_hw) ? ((sepspec ? 0x7FUL : 0xFUL) << prog->colour_vary) : 0UL);
	TransformFeedbackSpecs(backend, FALSE, 0);
	for (u = 0; u < V3D_GEN_UNITS; u++)
		if (tex[u] != NULL)
			tex[u]->last_draw_frame = (v3d_u32)g_mglv3d_frame_number;
	if (ow > 16)
		VCMCacheSize(backend, 2, 2);
	glShaderState(backend, staterecordAddress, nrec);
	if (d->nidx)
	{
		IndexBufferSetup(backend, d->idx_base, d->idx_size);
		IndexedPrimList(backend, primType, d->idx_type, d->nidx, FALSE, d->idx_offset);
	}
	else
		for (i = 0; i < count; i += chunk_size)
			VertexArrayPrims(backend, primType, (ULONG)chunk_size, (ULONG)i);
	if (ow > 16)
		VCMCacheSize(backend, 4, 4);
	mglv3d_ExtForget();
	return GL_TRUE;
}
