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
 * MiniGLV3D fork of MiniGL/src/texture.c.
 *
 * FORMAT CONVERSION. The original converted GL pixel data into 16-bit
 * Warp3D texture formats (`context->w3dFormat`/`w3dAlphaFormat`, R5G6B5/
 * A4R4G4B4); that is what `MGLConvert` and its conversion routines
 * (`SHORT565_565`, `RGBA_ARGB`, `INDEX_RGB`, ...) and the `ARGBFORM`/
 * `RGBFORM` packing macros were for. This driver stores every texture as
 * RGBA8 (4 bytes/pixel), so none of that is ported. Instead
 * `tex_GLFormatToSrcFmt` below maps a GL (format, type) pair onto a
 * backend-local `V3D_SRCFMT_*` ID, and a row-stride loop calls
 * `v3d_texture_convert_row` (`backend/hw/v3d_texture.c`), which converts
 * that source format into RGBA8:
 *   - `GL_RGBA`+`GL_UNSIGNED_BYTE` -> `V3D_SRCFMT_RGBA8` (R,G,B,A byte
 *     order, the order the texture stores).
 *   - `GL_RGB`+`GL_UNSIGNED_BYTE` -> `V3D_SRCFMT_RGB8` (R,G,B, alpha forced
 *     0xff by the backend function).
 *   - `GL_LUMINANCE_ALPHA` -> `V3D_SRCFMT_LA8` (L,A byte order).
 *   - `MGL_UNSIGNED_SHORT_5_6_5` -> `V3D_SRCFMT_RGB565` (R5G6B5 from MSB,
 *     the same bit layout as the original's `RGBFORM` macro).
 *   - `MGL_UNSIGNED_SHORT_4_4_4_4` -> `V3D_SRCFMT_ARGB4` (A4R4G4B4 from
 *     MSB, the same layout as the original's `ARGBFORM` macro).
 *   - `GL_COLOR_INDEX` -- not a `V3D_SRCFMT_*`: the V3D TMU has no palette
 *     hardware, so an indexed image is expanded to RGBA8 on the CPU during
 *     upload, through the palette `GLColorTable` keeps in the GL context.
 *     See `TEX_SRCFMT_COLOR_INDEX8` and `tex_BuildPaletteLUT` below.
 *   - `GL_LUMINANCE` -> `V3D_SRCFMT_L8`, `GL_ALPHA` -> `V3D_SRCFMT_A8`
 *     (one byte per texel, expanded by the backend to (L,L,L,1) and
 *     (1,1,1,A) -- RGB passes through an ALPHA texture's MODULATE, as in
 *     GL's base-format table and the original MiniGL's own A8_ARGB
 *     conversion). The original's support for these was indirect, through
 *     A4R4G4B4, as its "Surgeon" comment says.
 * `V3D_SRCFMT_ARGB8` is GL_BGRA with GL_UNSIGNED_INT_8_8_8_8_REV;
 * `V3D_SRCFMT_ARGB1555` is not reachable from any GL entry point here.
 * `V3D_TEXWRAP_BORDER` is GL_CLAMP_TO_BORDER's.
 *
 * OBJECT MODEL. The original's `w3dTexBuffer[]`/`w3dTexMemory[]` (parallel
 * GPU-handle and CPU-mirror arrays) become `context->textureObjects[]`, a
 * `V3DTexture**` with one pointer per GL texture name, `malloc`'d on the
 * first `glTexImage2D` for that name (the original's own "create on first
 * use" pattern). No CPU-side mirror is kept the way `w3dTexMemory` was:
 * `V3DTexture.texture_mem` holds the uploaded data in GPU memory, and every
 * upload works from the caller's own `pixels` argument, so a mirror would
 * add nothing. The original's sub-image update rewrote a sub-rectangle of
 * that mirror in place; GLTexSubImage2DNoMIP instead writes the box
 * straight into the texture's tiled GPU memory (`v3d_store_tiled_image`'s
 * tiling, not a flat buffer). `tex_FreeTextures` (called from `context.c`'s
 * `vid_CloseDisplay`/`vid_CloseWindow`) frees each `V3DTexture` with
 * `v3d_texture_free` + `free()`, in place of
 * `W3D_FreeTexObj`+`W3D_FreeAllTexObj`.
 *
 * `tex_SetEnv`/`tex_SetFilter`/`tex_SetWrap` -- the original made immediate
 * `W3D_Set*` hardware calls. Here they write the bound `V3DTexture`'s
 * `texenv_mode` (`V3D_TEXENV_*`, `v3d_texture.h`), `min_filter`/
 * `mag_filter`/`mip_filter_nearest` and `wrap_s`/`wrap_t` fields;
 * `v3d_texture_emit_state` reads filter and wrap off the object when it
 * builds the texture's state records.
 *
 * `tex_ConvertTexture` (the original's "reformat this texture to gain an
 * alpha channel for additive-blend emulation" helper) is not ported: RGBA8
 * always has an alpha channel, so there is nothing to convert to.
 *
 * `tex_Alloc`/`tex_Free`/`tex_Statistic` are the original's small CPU
 * allocator with byte accounting, unchanged; this file uses it for the RGBA8
 * conversion scratch buffer. `MGLTexMemStat` adds the textures' own blocks to
 * its count (see there).
 */

#include "sysinc.h"

#include <stdlib.h>
#include <stdio.h>
#include <string.h>

#include "../../backend/include/v3d_device.h"
#include "../../backend/include/v3d_context.h"
#include "../../backend/include/v3d_texture.h"
#include "../../backend/hw/v3d_debug.h"
#include "fbo.h"


extern struct ExecBase *SysBase;

void tex_FreeTextures(GLcontext context);
static void tex_PalForget(GLcontext context, GLint name);   /* below, with the palettes */
static void tex_PalFreeAll(GLcontext context);
void tex_SetEnv(GLcontext context, GLenum env);
void tex_SetMinFilter(GLcontext context, GLenum min);
void tex_SetMagFilter(GLcontext context, GLenum mag);
void tex_SetWrapS(GLcontext context, GLenum wrap_s);
void tex_SetWrapT(GLcontext context, GLenum wrap_t);
extern void GLBlendFunc(GLcontext context, GLenum sfactor, GLenum dfactor);
extern void MGLFlushPendingRender(GLcontext context);     /* context.c */
extern int  g_mglv3d_texture_park_overflows;              /* backend/hw/v3d_texture.c */
extern void v3d_texture_park_census(V3DDevice* device, ULONG* c);   /* backend/hw/v3d_texture.c */

/*
 * A UNIT'S STATE, WHEREVER IT LIVES. Units 0 and 1 keep their own fields
 * (Texture2D_State[], CurrentBinding / VirtualBinding, TexEnv[],
 * TexEnvColor[]); units 2 and 3 have theirs in TexUnit[] (context.h,
 * MGLTexUnit). Every caller passes a unit below MGL_TEXUNITS -- the active and
 * client-active units are refused outside that range.
 */
GLboolean *tex_UnitEnable(GLcontext context, int u)
{
	return (u < MAX_TEXUNIT) ? &context->Texture2D_State[u] : &context->TexUnit[u].Enabled2D;
}

GLint *tex_UnitBinding(GLcontext context, int u)
{
	if (u == 0)
		return &context->CurrentBinding;
	if (u == 1)
		return &context->VirtualBinding;
	return &context->TexUnit[u].Binding;
}

GLenum *tex_UnitEnv(GLcontext context, int u)
{
	return (u < MAX_TEXUNIT) ? &context->TexEnv[u] : &context->TexUnit[u].EnvMode;
}

GLfloat *tex_UnitEnvColor(GLcontext context, int u)
{
	return (u < MAX_TEXUNIT) ? context->TexEnvColor[u] : context->TexUnit[u].EnvColor;
}

/*
 * ExtTexDraw (context.h): a draw needs the generated shaders when unit 2 or 3
 * is enabled, or an enabled unit is in GL_COMBINE -- or (texcube.c's
 * tex_UnitNeedsExt) has a cube map enabled or generates a coordinate the
 * variant path does not -- or unit 1 is enabled without unit 0, or a unit
 * above 0 has a texture matrix of its own -- or a user clip plane
 * (ClipPlaneMask), the logic op (ColorLogicOp_State) or the polygon stipple
 * (PolygonStipple_State) is enabled. Called by everything that changes an
 * enable, an environment mode, a texgen mode or a texture matrix, so the draw
 * path tests one flag. A unit enabled without a
 * complete texture still counts; the draw finds it has nothing to sample and
 * draws the old way, unless a clip plane, the logic op or (for a polygon) the
 * stipple is on.
 */
extern GLboolean tex_UnitNeedsExt(GLcontext context, int u);     /* texcube.c */
extern int       tex_ExtTexMatrix3(GLcontext context, int u, GLfloat *m);   /* texcube.c */

/* Whether unit u is enabled: a cube map or a 3D texture enables the unit as
 * GL_TEXTURE_2D does. */
static GLboolean tex_UnitOn(GLcontext context, int u)
{
	return (*tex_UnitEnable(context, u) || context->TexUnit[u].EnabledCube ||
	        context->TexUnit[u].Enabled3D) ? GL_TRUE : GL_FALSE;
}

/* Whether unit u by itself sends a draw to the generated shaders. The variant
 * path samples unit 1 only beside unit 0, and applies unit 0's texture matrix
 * alone. */
static GLboolean tex_UnitExt(GLcontext context, int u)
{
	if (!tex_UnitOn(context, u))
		return GL_FALSE;
	return (u >= MAX_TEXUNIT || *tex_UnitEnv(context, u) == GL_COMBINE || tex_UnitNeedsExt(context, u) ||
	        (u == 1 && !tex_UnitOn(context, 0)) || (context->TexMatNotIdentity & (1U << u)))
	       ? GL_TRUE : GL_FALSE;
}

void tex_UpdateExtended(GLcontext context)
{
	GLboolean ext = (context->ClipPlaneMask != 0 || context->ColorLogicOp_State ||
	                 context->PolygonStipple_State) ? GL_TRUE : GL_FALSE;
	int u;

	for (u = 0; u < MGL_TEXUNITS && !ext; u++)
		ext = tex_UnitExt(context, u);
	context->ExtTexDraw = ext;
}

/* ExtTexDraw without the clip planes: whether the units alone make a draw an
 * extended one. drawext.c's skinned draw declines those, which are drawn
 * unblended with no plane. */
GLboolean tex_UnitsExtended(GLcontext context)
{
	int u;

	for (u = 0; u < MGL_TEXUNITS; u++)
		if (tex_UnitExt(context, u))
			return GL_TRUE;
	return GL_FALSE;
}

/* After unit u's GL_TEXTURE_2D enable changed to `on` (MGLSetState). For a
 * unit above 0, enabling can only set ExtTexDraw and disabling only clear it,
 * so a flag that already says so needs no test, and an enable tests unit u
 * alone -- GLQuake toggles unit 1 around every surface. Unit 0's enable also
 * decides whether unit 1 draws alone: a set flag is recomputed, and a clear
 * one is set by unit 0 itself when enabled or by unit 1 when unit 0 is not. */
void tex_UpdateExtendedUnit(GLcontext context, int u, GLboolean on)
{
	if (u == 0)
	{
		if (context->ExtTexDraw)
			tex_UpdateExtended(context);
		else if (tex_UnitExt(context, on ? 0 : 1))
			context->ExtTexDraw = GL_TRUE;
		return;
	}
	if (on)
	{
		if (!context->ExtTexDraw && tex_UnitExt(context, u))
			context->ExtTexDraw = GL_TRUE;
	}
	else if (context->ExtTexDraw)
		tex_UpdateExtended(context);
}

/* After every matrix call (matrix.c): a texture matrix of unit 1 to 3 decides
 * whether that unit's draws take the generated shaders. Its TexMatNotIdentity
 * bit follows the matrix, and the flag is recomputed when the bit changes. */
void tex_TexMatrixChanged(GLcontext context)
{
	GLfloat m[12];
	GLuint u, bit, now;

	if (context->CurrentMatrixMode != GL_TEXTURE || context->ActiveTexture == 0)
		return;
	u = context->ActiveTexture;
	bit = 1U << u;
	now = tex_ExtTexMatrix3(context, (int)u, m) ? bit : 0;
	if ((context->TexMatNotIdentity & bit) != now)
	{
		context->TexMatNotIdentity ^= bit;
		tex_UpdateExtended(context);
	}
}

/* GL 1.3's combine defaults for every unit, and units 2 and 3's environment
 * (GL_MODULATE, colour 0). At context creation (context.c). */
void tex_UnitDefaults(GLcontext context)
{
	int u, k;

	for (u = 0; u < MGL_TEXUNITS; u++)
	{
		MGLTexUnit *t = &context->TexUnit[u];

		t->Enabled2D       = GL_FALSE;
		t->Binding         = 0;
		t->EnvMode         = GL_MODULATE;
		for (k = 0; k < 4; k++)
			t->EnvColor[k] = 0.0f;
		t->CombineRGB      = GL_MODULATE;
		t->CombineAlpha    = GL_MODULATE;
		t->SourceRGB[0]    = GL_TEXTURE;
		t->SourceRGB[1]    = GL_PREVIOUS;
		t->SourceRGB[2]    = GL_CONSTANT;
		t->SourceAlpha[0]  = GL_TEXTURE;
		t->SourceAlpha[1]  = GL_PREVIOUS;
		t->SourceAlpha[2]  = GL_CONSTANT;
		t->OperandRGB[0]   = GL_SRC_COLOR;
		t->OperandRGB[1]   = GL_SRC_COLOR;
		t->OperandRGB[2]   = GL_SRC_ALPHA;
		t->OperandAlpha[0] = GL_SRC_ALPHA;
		t->OperandAlpha[1] = GL_SRC_ALPHA;
		t->OperandAlpha[2] = GL_SRC_ALPHA;
		t->RGBScale        = 1.0f;
		t->AlphaScale      = 1.0f;
	}
	context->CurTexST23[0][0] = context->CurTexST23[0][1] = 0.0f;
	context->CurTexST23[1][0] = context->CurTexST23[1][1] = 0.0f;
	context->ExtTexDraw = GL_FALSE;
	/* Cube maps and texgen per unit, and the r coordinate (texcube.c). */
	{
		extern void tex_CubeDefaults(GLcontext context);

		tex_CubeDefaults(context);
	}
}

static ULONG Allocated_Size = 0;
static ULONG Peak_Size      = 0;
static ULONG s_tex_peak_seen = 0;    /* mglTexMemStat's peak, see there */

/*
 * The NULL check is load-bearing, not defensive tidiness. Without it this
 * function dereferences malloc's result immediately (`*x = size`) and then
 * returns `x+1`, so on a failed allocation it writes the size through a NULL
 * pointer and hands back 0x00000004 -- a non-NULL value, which makes every
 * caller's `if (!p)` test dead code. The caller then writes the converted texture
 * over low memory starting at address 4, which is where SysBase lives.
 *
 * Allocated_Size is also only charged on success: incrementing it before the
 * allocation is attempted permanently inflates the running total that tex_Free
 * later decrements.
 */
void *tex_Alloc(ULONG size)
{
	ULONG *x;

	x=(ULONG *)malloc(size+4);
	if (!x)
		return NULL;

	*x = size;
	Allocated_Size += size+4;

	if (Allocated_Size > Peak_Size) Peak_Size = Allocated_Size;

	return x+1;
}

void tex_Free(void *chunk)
{
	ULONG *mem = (ULONG *)chunk;
	mem--;
	Allocated_Size -= *mem;
	Allocated_Size -= 4;
	free(mem);
}

void tex_Statistic(void)
{
	D(("Peak Allocation Size: %lu\n", Peak_Size));
}

/* Context teardown. Both counters are file statics, so in the resident library
 * they outlive the context that charged them and the next program would start
 * with this one's peak. */
void tex_ResetStats(void)
{
	Allocated_Size  = 0;
	Peak_Size       = 0;
	s_tex_peak_seen = 0;
}

/*
 * mglTexMemStat: the memory textures take. The GPU-side blocks (texture_mem,
 * one per resident texture, mip chain included) are what an application means
 * by texture memory; the converter's CPU scratch (Allocated_Size above) is
 * short-lived and only ever adds to them. Counting the scratch alone would
 * answer 0 with every texture loaded, useless to a game sizing its texture
 * set. The blocks are summed at the call -- a stats query, never in a
 * frame -- so no allocation path has to keep a second counter in step. The
 * peak is the highest such answer, and the scratch peak where that is higher.
 */
void MGLTexMemStat(GLcontext context, GLint *Current, GLint *Peak)
{
	ULONG sum = Allocated_Size;
	int   i;

	if (context && context->textureObjects)
	{
		for (i = 0; i < context->textureObjectCount; i++)
		{
			if (context->textureObjects[i])
				sum += (ULONG)context->textureObjects[i]->texture_mem.size;
		}
	}
	if (sum > s_tex_peak_seen)
		s_tex_peak_seen = sum;
	if (Peak_Size > s_tex_peak_seen)
		s_tex_peak_seen = Peak_Size;

	if (Current) *Current = (GLint)sum;
	if (Peak)    *Peak    = (GLint)s_tex_peak_seen;
}

/* glIsTexture (GLIsTexture, after the range test below).
 *
 * BOUNDS CHECKING IS NOT OPTIONAL HERE. The tables hold textureObjectCount
 * entries and the name comes from the application. Returning GL_FALSE for an
 * out-of-range name is both the spec answer -- it is not the name of a
 * texture object -- and the safe one. Name 0 is the default texture and is
 * never a texture object.
 *
 * Keyed on GeneratedTextures[], not textureObjects[]: the latter stays NULL
 * until the first GLTexImage2D, so it would wrongly answer GL_FALSE for a
 * generated-and-bound-but-not-yet-uploaded name. Strict GL says a name is not
 * a texture object until first BOUND, and this driver keeps no per-name bound
 * flag, so it answers "generated and not deleted" instead. */
/*
 * The one range test for an application-supplied texture name, shared by
 * GLIsTexture, GLDeleteTextures and GLBindTexture. Both arrays hold exactly
 * textureObjectCount entries and are allocated together (context.c), so one
 * test covers both.
 *
 * Note the UNSIGNED comparison. A signed test,
 * `(int)texture >= context->textureObjectCount`, is false for any name at or
 * above 2^31: those cast to a negative int, pass the guard and then index the
 * array with a huge unsigned subscript. Comparing as GLuint has no such hole.
 *
 * Name 0 is the default texture, never a texture object, so it is refused.
 */
static int tex_NameInRange(GLcontext context, GLuint texture)
{
	if (texture == 0)
		return 0;
	if (context->textureObjects == NULL || context->GeneratedTextures == NULL)
		return 0;

	return (texture < (GLuint)context->textureObjectCount);
}

GLboolean GLIsTexture(GLcontext context, GLuint texture)
{
	if (!tex_NameInRange(context, texture))
		return GL_FALSE;

	return context->GeneratedTextures[texture] ? GL_TRUE : GL_FALSE;
}

/*
 * glAreTexturesResident. "Resident" means held where the GPU samples it
 * without first being paged back in. In this driver that is every texture
 * there is: an upload goes into the texture's own allocation, and nothing
 * ever moves one out to make room for another. So every valid name is resident -- and GL's rule for
 * that case is to return GL_TRUE and leave `residences` untouched.
 *
 * "Valid" is exactly glIsTexture's test, generated and not deleted, so the two
 * cannot disagree. GL's errors are followed exactly: a negative count, or any
 * name that is zero or not a texture, is GL_INVALID_VALUE and returns GL_FALSE.
 */
GLboolean GLAreTexturesResident(GLcontext context, GLsizei n, const GLuint *textures, GLboolean *residences)
{
	GLsizei i;

	if (context->CurrentPrimitive != GL_BASE)
	{
		GLFlagError(context, 1, GL_INVALID_OPERATION);
		return GL_FALSE;
	}

	if (n < 0)
	{
		GLFlagError(context, 1, GL_INVALID_VALUE);
		return GL_FALSE;
	}

	if (n > 0 && textures == NULL)
		return GL_FALSE;

	for (i = 0; i < n; i++)
	{
		if (!GLIsTexture(context, textures[i]))
		{
			GLFlagError(context, 1, GL_INVALID_VALUE);
			return GL_FALSE;
		}
	}

	return GL_TRUE;
}

/*
 * glPrioritizeTextures. A priority ranks textures for eviction when texture
 * memory runs short, and this driver never evicts (see GLAreTexturesResident
 * above) -- there is no decision for a priority to influence. GL also makes
 * the priority per-texture state readable through glGetTexParameter, which
 * here does not answer GL_TEXTURE_PRIORITY, so no stored value could ever be
 * asked for either. Validating the call is therefore the complete
 * implementation. GL silently ignores names that are zero or not textures,
 * so they need no check.
 */
void GLPrioritizeTextures(GLcontext context, GLsizei n, const GLuint *textures, const GLclampf *priorities)
{
	if (context->CurrentPrimitive != GL_BASE)
	{
		GLFlagError(context, 1, GL_INVALID_OPERATION);
		return;
	}

	if (n < 0)
	{
		GLFlagError(context, 1, GL_INVALID_VALUE);
		return;
	}
}

/* Defined further down, next to the upload paths it serves. See its own
 * comment for the whole mechanism. */
static void tex_SyncBeforeModify(GLcontext context, V3DTexture *tex);
extern void gl_InvalidateTexStateCache(V3DTexture *tex);   /* draw.c */

/*
 * Every name is range-checked (tex_NameInRange) before either table is
 * indexed. The table is 4096 entries by default, which is headroom rather
 * than safety: the name comes straight from the application, so nothing stops
 * it exceeding any size chosen here.
 *
 * Deleting a texture that is still bound reverts that unit's binding to the
 * default texture, as GL requires, and clears the unit's cached V3DTexture*
 * in context->backend.bound_texture[unit] along with it.
 */
void GLDeleteTextures(GLcontext context, GLsizei n, const GLuint *textures)
{
	int i;

	GLFlagError(context, n < 0, GL_INVALID_VALUE);

	if (n < 0 || textures == NULL)
		return;

	for (i = 0; i < n; i++)
	{
		GLuint name = *textures++;

		/* GL says names that are 0 or not textures are silently ignored.
		 * Out-of-range is this driver's own case and is ignored the same way. */
		if (!tex_NameInRange(context, name))
			continue;

		/* Unbind before freeing, so no cached pointer outlives the object. */
		if (context->CurrentBinding == (GLint)name)
		{
			context->CurrentBinding = 0;
			context->backend.bound_texture[0] = NULL;
		}
		if (context->VirtualBinding == (GLint)name)
		{
			context->VirtualBinding = 0;
			context->backend.bound_texture[1] = NULL;
		}
		/* Units 2 and 3 cache no pointer: the draw resolves their names. */
		if (context->TexUnit[2].Binding == (GLint)name)
			context->TexUnit[2].Binding = 0;
		if (context->TexUnit[3].Binding == (GLint)name)
			context->TexUnit[3].Binding = 0;
		/* Every unit's cube map binding, which the draw resolves
		 * by name too. */
		{
			int u;

			for (u = 0; u < MGL_TEXUNITS; u++)
			{
				if (context->TexUnit[u].CubeBinding == (GLint)name)
					context->TexUnit[u].CubeBinding = 0;
				if (context->TexUnit[u].Binding3D == (GLint)name)
					context->TexUnit[u].Binding3D = 0;
			}
		}

		if (context->textureObjects[name])
		{
			V3DTexture *doomed = context->textureObjects[name];

			/* Rendered first if the open job draws into it, and detached
			 * from the bound framebuffer (fbo.c). */
			fbo_TextureChanging(context, doomed);
			fbo_TextureDeleted(context, name);

			/* Evict this texture from draw.c's state-record cache, which is
			 * keyed on the V3DTexture pointer: the struct is about to be
			 * free()d, and malloc can hand the same address to the next
			 * texture created. */
			gl_InvalidateTexStateCache(doomed);

			/* Park, don't free: a draw binned earlier this frame can still
			 * name this block's address, and v3d_mem_free -> FreeVec returns
			 * it to the system pool at once. No rename -- the texture is going
			 * away, so there is nothing to carry across and parking alone is
			 * sufficient.
			 *
			 * ON A FULL LIST, FLUSH FIRST. MGLFlushPendingRender drains the
			 * park list itself, and only after a wait that actually succeeded,
			 * so this recovers every block whose command list has retired --
			 * the reachable case, a delete storm during a level load while the
			 * last frame's render is still in flight. It stalls, but only on a
			 * path that has already run out of room.
			 *
			 * WAITING CANNOT RECOVER THE REST, which is why the list is sized
			 * to a stated bound (backend/hw/v3d_texture.c): blocks
			 * parked since the last present are not marked submitted, so no
			 * wait retires them -- the danger they carry is in the future, when
			 * the CL being built now is submitted, not in a render running now.
			 *
			 * LAST RESORT IS A LEAK, NOT A FREE. Freeing hands the system pool
			 * memory a binned draw will name, so the GPU then reads or writes
			 * whatever is allocated there next -- corruption outside the
			 * driver. Leaking costs one texture's block, permanently on
			 * AmigaOS since this is AllocVec memory, and it is bounded by the
			 * deletes in that one frame. The counter is the signal to raise
			 * V3D_TEX_PARK_MAX rather than to go looking for a leak. */
			if (v3d_texture_retire_mem(&context->device, &doomed->texture_mem) < 0)
			{
				MGLFlushPendingRender(context);

				if (v3d_texture_retire_mem(&context->device, &doomed->texture_mem) < 0)
				{
					g_mglv3d_texture_park_overflows++;
					E(("GLDeleteTextures: park list full after a flush -- "
					   "texture %ld's GPU memory is LEAKED rather than freed "
					   "under a draw that will name it. %ld so far.\n",
					   (LONG)name, (LONG)g_mglv3d_texture_park_overflows));
					/* Once: what fills the list -- another context's blocks
					 * (one that ended without deleting its context), this
					 * one's never released, or this frame's. */
					if (g_mglv3d_texture_park_overflows == 1)
					{
						ULONG c[7];

						v3d_texture_park_census(&context->device, c);
						E(("GLDeleteTextures: the park list holds %lu blocks: %lu of this context "
						   "(%lu submitted, %lu deletes), %lu of other contexts. Since the library "
						   "opened: %lu parked, %lu released, %lu drains.\n",
						   c[0], c[1], c[2], c[3], c[0] - c[1], c[4], c[5], c[6]));
					}
				}
			}

			free(doomed);
			context->textureObjects[name] = NULL;
		}

		tex_PalForget(context, (GLint)name);
		context->GeneratedTextures[name] = 0;
	}
}

/*
 * Exhaustion reports GL_OUT_OF_MEMORY, not GL_INVALID_OPERATION: GL 1.1 lists
 * no error for glGenTextures, and 2.5 makes OUT_OF_MEMORY the code for a
 * resource limit. The names it could not produce are set to 0 rather than left
 * as the caller had them, so ignoring the error binds the default texture
 * instead of whatever was on the stack.
 */
void GLGenTextures(GLcontext context, GLsizei n, GLuint *textures)
{
	int i,j;

	GLFlagError(context, n < 0, GL_INVALID_VALUE);

	if (n < 0 || textures == NULL)
		return;

	j = 1;
	for (i=0; i<n; i++)
	{
		/* Find a free texture */
		while (j < context->textureObjectCount)
		{
			if (context->GeneratedTextures[j] == 0) break;
			j++;
		}

		/* Table full. The test is >=, not ==: a zero-length table leaves j at
		 * 1, which compares unequal, so == would hand out name 1 and then
		 * write GeneratedTextures[1] past the allocation. */
		if (j >= context->textureObjectCount)
		{
		    GLFlagError(context, 1, GL_OUT_OF_MEMORY);
		    while (i < n) { *textures++ = 0; i++; }
		    return;
		}

		/* Insert the texture in the output array, and flag it as used internally */
		*textures = j;
		context->GeneratedTextures[j] = 1;
		textures++;
		j++;
	}
}


void tex_FreeTextures(GLcontext context)
{
	int i;

	/* Teardown never passes through the normal drain, and vid_CloseWindow frees
	 * every texture with a render possibly still in flight. Wait once here, so
	 * the frees below and the park drain that follows are both safe. */
	MGLFlushPendingRender(context);

	/* <= : the last slot is glDrawPixels' own texture (context.c). */
	for (i=0; i<=context->textureObjectCount; i++)
	{
		if (context->textureObjects[i])
		{
			gl_InvalidateTexStateCache(context->textureObjects[i]);
			v3d_texture_free(&context->device, context->textureObjects[i]);
			free(context->textureObjects[i]);
			context->textureObjects[i] = NULL;
		}
	}
	tex_PalFreeAll(context);

	/* Release every parked block, or a session's worth of renamed allocations
	 * leaks. Unconditional: after the flush above there is nothing left
	 * running that could name them. */
	v3d_texture_drain_parked_all(&context->device);
}


void tex_SetEnv(GLcontext context, GLenum env)
{
	GLenum *unit_env;

	/*
	 * THE ENVIRONMENT IS PER TEXTURE UNIT, not per texture object -- GL 1.1
	 * 3.8.9: the ACTIVE unit's entry, which draw.c reads. Binding a different
	 * texture leaves it alone, and no texture needs to be bound: GL lets the
	 * environment be set for a unit whose texture is not bound yet.
	 */
	context->CurTexEnv = env;

	switch(env)
	{
		case GL_MODULATE:
		case GL_DECAL:
		case GL_REPLACE:
		case GL_BLEND:
		case GL_ADD:
		case GL_COMBINE:
			/* ExtTexDraw follows the mode, so it is recomputed only when
			 * the mode changes: GLQuake sets the same one every surface. */
			unit_env = tex_UnitEnv(context, (int)context->ActiveTexture);
			if (*unit_env != env)
			{
				*unit_env = env;
				tex_UpdateExtended(context);
			}
			break;
		default:
			break;
	}
}

/*
 * GL_COMBINE's parameters (GL_ARB_texture_env_combine, _dot3, _crossbar), for
 * the active unit, from either entry point: `iv` the integer form, `fv` the
 * float form (the two scales, which take 1, 2 or 4). Stored whatever the unit's
 * mode is, as GL says; draw.c reads them when the mode is GL_COMBINE.
 */
static void tex_SetCombine(GLcontext context, GLenum pname, GLint iv, GLfloat fv)
{
	MGLTexUnit *t = &context->TexUnit[context->ActiveTexture];
	GLenum e = (GLenum)iv;

	switch (pname)
	{
		case GL_COMBINE_RGB:
		case GL_COMBINE_ALPHA:
			if (e == GL_REPLACE || e == GL_MODULATE || e == GL_ADD || e == GL_ADD_SIGNED ||
			    e == GL_INTERPOLATE || e == GL_SUBTRACT)
				;
			else if (pname == GL_COMBINE_RGB && (e == GL_DOT3_RGB || e == GL_DOT3_RGBA))
				;
			else
			{
				GLFlagError(context, 1, GL_INVALID_ENUM);
				return;
			}
			if (pname == GL_COMBINE_RGB)
				t->CombineRGB = e;
			else
				t->CombineAlpha = e;
			return;

		case GL_SOURCE0_RGB:   case GL_SOURCE1_RGB:   case GL_SOURCE2_RGB:
		case GL_SOURCE0_ALPHA: case GL_SOURCE1_ALPHA: case GL_SOURCE2_ALPHA:
			/* GL_TEXTUREn: GL_ARB_texture_env_crossbar. */
			if (e != GL_TEXTURE && e != GL_CONSTANT && e != GL_PRIMARY_COLOR && e != GL_PREVIOUS &&
			    !(e >= GL_TEXTURE0_ARB && e < GL_TEXTURE0_ARB + MGL_TEXUNITS))
			{
				GLFlagError(context, 1, GL_INVALID_ENUM);
				return;
			}
			if (pname >= GL_SOURCE0_ALPHA)
				t->SourceAlpha[pname - GL_SOURCE0_ALPHA] = e;
			else
				t->SourceRGB[pname - GL_SOURCE0_RGB] = e;
			return;

		case GL_OPERAND0_RGB: case GL_OPERAND1_RGB: case GL_OPERAND2_RGB:
			if (e != GL_SRC_COLOR && e != GL_ONE_MINUS_SRC_COLOR &&
			    e != GL_SRC_ALPHA && e != GL_ONE_MINUS_SRC_ALPHA)
			{
				GLFlagError(context, 1, GL_INVALID_ENUM);
				return;
			}
			t->OperandRGB[pname - GL_OPERAND0_RGB] = e;
			return;

		case GL_OPERAND0_ALPHA: case GL_OPERAND1_ALPHA: case GL_OPERAND2_ALPHA:
			if (e != GL_SRC_ALPHA && e != GL_ONE_MINUS_SRC_ALPHA)
			{
				GLFlagError(context, 1, GL_INVALID_ENUM);
				return;
			}
			t->OperandAlpha[pname - GL_OPERAND0_ALPHA] = e;
			return;

		case GL_RGB_SCALE:
		case GL_ALPHA_SCALE:
			if (fv != 1.0f && fv != 2.0f && fv != 4.0f)
			{
				GLFlagError(context, 1, GL_INVALID_VALUE);
				return;
			}
			if (pname == GL_RGB_SCALE)
				t->RGBScale = fv;
			else
				t->AlphaScale = fv;
			return;

		default:
			GLFlagError(context, 1, GL_INVALID_ENUM);
			return;
	}
}

/*
 * GL_TEXTURE_ENV_COLOR, which GL_BLEND's equation and GL_COMBINE's
 * GL_CONSTANT source read (drawext.c). It takes four floats, which the
 * integer entry point cannot carry, so it needs a function of its own.
 *
 * GL_TEXTURE_ENV_MODE and GL_COMBINE's parameters are accepted here too, GL
 * allowing either entry point for either pname, and forwarded so each has
 * one implementation.
 *
 * The colour is clamped to [0,1], as GL clamps it on the way in: the vfpack
 * clamps the shader's result anyway, but a negative component would darken
 * rather than count as zero.
 */
/* GL_EXT_texture_lod_bias: the active unit's bias, held to
 * +-GL_MAX_TEXTURE_LOD_BIAS_EXT (TEX_MAX_LOD_BIAS, the TMU's LOD range). */
#define TEX_MAX_LOD_BIAS 15.0f

static void tex_SetLodBias(GLcontext context, GLenum pname, GLfloat bias)
{
	int unit = (int)context->ActiveTexture;

	if (pname != GL_TEXTURE_LOD_BIAS_EXT || unit >= MGL_TEXUNITS)
	{
		GLFlagError(context, 1, GL_INVALID_ENUM);
		return;
	}
	if (bias > TEX_MAX_LOD_BIAS)  bias = TEX_MAX_LOD_BIAS;
	if (bias < -TEX_MAX_LOD_BIAS) bias = -TEX_MAX_LOD_BIAS;
	context->TexLodBias[unit] = bias;
}

/* glTexEnvf: a float, as GL defines it, so a fractional LOD bias survives;
 * every other pname as glTexEnvi takes it. */
void GLTexEnvf(GLcontext context, GLenum target, GLenum pname, GLfloat param)
{
	if (target == GL_TEXTURE_FILTER_CONTROL_EXT)
		tex_SetLodBias(context, pname, param);
	else if (target == GL_TEXTURE_ENV && pname != GL_TEXTURE_ENV_COLOR)
		GLTexEnvfv(context, target, pname, &param);
	else
		GLTexEnvi(context, target, pname, (GLint)param);
}

void GLTexEnvfv(GLcontext context, GLenum target, GLenum pname, const GLfloat *params)
{
	int unit = (int)context->ActiveTexture;
	GLfloat *colour;
	int i;

	if (target == GL_TEXTURE_FILTER_CONTROL_EXT && params != NULL)
	{
		tex_SetLodBias(context, pname, params[0]);
		return;
	}
	if (target != GL_TEXTURE_ENV || params == NULL)
	{
		GLFlagError(context, 1, GL_INVALID_ENUM);
		return;
	}

	if (pname == GL_TEXTURE_ENV_MODE)
	{
		GLTexEnvi(context, target, pname, (GLint)params[0]);
		return;
	}

	if (pname != GL_TEXTURE_ENV_COLOR)
	{
		/* GL_COMBINE's parameters, the two scales as floats. */
		tex_SetCombine(context, pname, (GLint)params[0], params[0]);
		return;
	}

	colour = tex_UnitEnvColor(context, unit);
	for (i = 0; i < 4; i++)
	{
		GLfloat v = params[i];

		if (v < 0.0f) v = 0.0f;
		if (v > 1.0f) v = 1.0f;
		colour[i] = v;
	}
}

static UBYTE tex_GLFilter2V3D(GLenum filter)
{
	switch(filter)
	{
		case GL_NEAREST:                return V3D_TEXFILTER_NEAREST;
		case GL_LINEAR:                 return V3D_TEXFILTER_LINEAR;
		case GL_NEAREST_MIPMAP_NEAREST: return V3D_TEXFILTER_NEAREST_MIPMAP;
		case GL_LINEAR_MIPMAP_NEAREST:  return V3D_TEXFILTER_LINEAR_MIPMAP;
		case GL_NEAREST_MIPMAP_LINEAR:  return V3D_TEXFILTER_NEAREST_MIPMAP;
		case GL_LINEAR_MIPMAP_LINEAR:   return V3D_TEXFILTER_LINEAR_MIPMAP;
	}
	return V3D_TEXFILTER_NEAREST;
}

/* The GL minification enums encode TWO independent filters: the second word
 * is the filter applied BETWEEN mip levels, which V3D_TEXFILTER_* above
 * cannot represent -- it folds all four mipmap modes onto two values. That
 * lost axis is a separate hardware field (mip_filter_nearest), so map it
 * separately here rather than widening that enum.
 *
 * Only the MIN filter can select mipmapping; GL restricts MAG to
 * GL_NEAREST/GL_LINEAR, so this is never asked about the mag filter. */
static UBYTE tex_GLMipFilterNearest(GLenum min_filter)
{
	switch(min_filter)
	{
		case GL_NEAREST_MIPMAP_NEAREST: return 1;   /* pick one level  */
		case GL_LINEAR_MIPMAP_NEAREST:  return 1;
		case GL_NEAREST_MIPMAP_LINEAR:  return 0;   /* blend two levels */
		case GL_LINEAR_MIPMAP_LINEAR:   return 0;
	}
	/* Not a mipmapping mode. The value is unused once max_level is 0, but
	 * default to nearest so an unmipmapped texture can never be charged for
	 * a second level fetch. */
	return 1;
}

/* The texture bound to the ACTIVE unit -- VirtualBinding for unit 1,
 * CurrentBinding for unit 0. The same selection tex_SetEnv, GLBindTexture and
 * GLTexImage2DNoMIP make. */
static V3DTexture *tex_Bound(GLcontext context)
{
	return context->textureObjects[*tex_UnitBinding(context, (int)context->ActiveTexture)];
}

/* The texture a parameter call on `target` reaches: the active unit's cube
 * map for GL_TEXTURE_CUBE_MAP (NULL for name 0, which has no object here),
 * its 2D texture for any other target, as glTexParameteri routes them. */
static V3DTexture *tex_ForTarget(GLcontext context, GLenum target)
{
	GLint name;

	if (target != GL_TEXTURE_CUBE_MAP && target != GL_TEXTURE_3D)
		return tex_Bound(context);
	name = (target == GL_TEXTURE_3D) ? context->TexUnit[context->ActiveTexture].Binding3D
	                                 : context->TexUnit[context->ActiveTexture].CubeBinding;
	return (name != 0) ? context->textureObjects[name] : NULL;
}

/*
 * ONE AXIS PER CALL, and that is the whole point of these four.
 *
 * glTexParameteri names exactly one half of a filter or wrap pair, and GL 1.1
 * 3.8.3 makes both purely per-object state. So each of these writes ONLY the
 * field it names and leaves the other exactly as this texture had it. A
 * function that wrote both halves would have to source the unnamed one from
 * somewhere outside the texture, which is a leak between texture objects. No invalidation is needed: the texture
 * state-record cache in draw.c compares all twelve fields on every lookup,
 * filter and wrap among them.
 */
void tex_SetMinFilter(GLcontext context, GLenum min)
{
	V3DTexture *tex = tex_Bound(context);

	if (!tex) return;

	/* The GL min enum carries the mip filter too, so both fields move. */
	tex->min_filter = tex_GLFilter2V3D(min);
	tex->mip_filter_nearest = tex_GLMipFilterNearest(min);
}

void tex_SetMagFilter(GLcontext context, GLenum mag)
{
	V3DTexture *tex = tex_Bound(context);

	if (!tex) return;

	tex->mag_filter = tex_GLFilter2V3D(mag);
}

/* The wrap modes: GL_REPEAT, and GL_CLAMP and GL_CLAMP_TO_EDGE both on the
 * TMU's clamp -- which IS clamp-to-edge (GL_CLAMP's blend into the border
 * colour at the edge under GL_LINEAR is not done) -- and GL_CLAMP_TO_BORDER
 * (GL_ARB_texture_border_clamp) on the TMU's border, which samples the
 * texture's GL_TEXTURE_BORDER_COLOR outside [0,1], and GL_MIRRORED_REPEAT
 * (GL_ARB_texture_mirrored_repeat) on the TMU's mirror. Anything else is
 * GL_INVALID_ENUM and leaves the mode as it was. */
static int tex_WrapMode(GLcontext context, GLenum wrap, v3d_u8 *mode)
{
	switch (wrap)
	{
		case GL_REPEAT:          *mode = V3D_TEXWRAP_REPEAT; return 1;
		case GL_CLAMP:
		case GL_CLAMP_TO_EDGE:   *mode = V3D_TEXWRAP_CLAMP;  return 1;
		case GL_CLAMP_TO_BORDER: *mode = V3D_TEXWRAP_BORDER; return 1;
		case GL_MIRRORED_REPEAT: *mode = V3D_TEXWRAP_MIRROR; return 1;
		default:
			GLFlagError(context, 1, GL_INVALID_ENUM);
			return 0;
	}
}

/* V3DTexture.wrap_clamp_gl: which axes were given the GL_CLAMP spelling. */
static void tex_NoteClamp(V3DTexture *tex, GLenum wrap, v3d_u8 bit)
{
	if (wrap == GL_CLAMP)
		tex->wrap_clamp_gl |= bit;
	else
		tex->wrap_clamp_gl &= (v3d_u8)~bit;
}

void tex_SetWrapS(GLcontext context, GLenum wrap_s)
{
	V3DTexture *tex = tex_Bound(context);
	v3d_u8 mode;

	if (!tex) return;

	if (tex_WrapMode(context, wrap_s, &mode))
	{
		tex->wrap_s = mode;
		tex_NoteClamp(tex, wrap_s, 1);
	}
}

void tex_SetWrapT(GLcontext context, GLenum wrap_t)
{
	V3DTexture *tex = tex_Bound(context);
	v3d_u8 mode;

	if (!tex) return;

	if (tex_WrapMode(context, wrap_t, &mode))
	{
		tex->wrap_t = mode;
		tex_NoteClamp(tex, wrap_t, 2);
	}
}

void GLTexEnvi(GLcontext context, GLenum target, GLenum pname, GLint param)
{
	/*
	 * target, pname AND param ARE ALL VALIDATED. gl.h maps glTexEnviv onto
	 * this function, and a library client's glTexEnvi comes here, so an
	 * unchecked `param` would be installed as the environment mode.
	 *
	 * GL_TEXTURE_ENV_COLOR is refused here: it needs four floats, which this
	 * signature cannot carry, and GLTexEnvfv takes it instead. Every glTexEnv*
	 * call across glquake, quake2, ioq3 and h2 passes GL_TEXTURE_ENV_MODE, so
	 * no game reaches that refusal.
	 */
	if (target == GL_TEXTURE_FILTER_CONTROL_EXT)
	{
		tex_SetLodBias(context, pname, (GLfloat)param);
		return;
	}
	if (target != GL_TEXTURE_ENV)
	{
		GLFlagError(context, 1, GL_INVALID_ENUM);
		return;
	}

	if (pname == GL_TEXTURE_ENV_COLOR)
	{
		/* Four floats through a one-int entry point cannot be meant. GL has no
		 * integer spelling for this pname either, so this is the right refusal
		 * rather than a dropped call -- see GLTexEnvfv, which takes it. */
		GLFlagError(context, 1, GL_INVALID_ENUM);
		return;
	}

	if (pname != GL_TEXTURE_ENV_MODE)
	{
		/* GL_COMBINE's parameters (GL 1.3); anything else is refused there.
		 * glTexEnvf arrives here as an int, which carries the scales' 1, 2
		 * and 4 exactly. */
		tex_SetCombine(context, pname, param, (GLfloat)param);
		return;
	}

	switch (param)
	{
		case GL_MODULATE:
		case GL_DECAL:
		case GL_REPLACE:
		case GL_BLEND:
		case GL_ADD:
		case GL_COMBINE:
			/* GL_COMBINE draws through the generated shaders
			 * (drawext.c), on any unit. */
			break;

		default:
			GLFlagError(context, 1, GL_INVALID_ENUM);
			return;
	}

	/* tex_SetEnv records the mode in the ACTIVE unit's entry and keeps
	 * ExtTexDraw. The original MiniGL ignored unit 1 here until
	 * mglDrawMultitexBuffer; this driver does not (see tex_SetEnv). */
	tex_SetEnv(context, param);
}

/*
 * MGLDrawMultitexBuffer (gl.h's mglDrawMultitexBuffer macro).
 *
 * The original (MiniGL/src/draw.c) is a deferred two-pass-blend flush: app
 * code accumulates polygons into a global mtex_pbuffer[] via glBegin/glEnd,
 * then this function draws the WHOLE accumulated buffer in two Warp3D
 * vertex-array-pointer passes (TMU0 unblended, TMU1 blended), using the
 * BSrc/BDst/TexEnv parameters passed to THIS call, then resets the buffer
 * and restores the prior blend state -- the temporary-override-then-restore
 * shape only makes sense because nothing has actually been drawn yet at the
 * point this is called.
 *
 * None of that buffer/two-pass machinery exists in this port, and none is
 * needed: multitexturing here is a single shader that samples both units'
 * textures and combines them in ONE pass, dispatched at glEnd() time via
 * gl_EmitPrimitiveV3D -- there is no deferred buffer to flush.
 *
 * What this function does: applies TexEnv to the V3DTexture bound to
 * GL_TEXTURE1_ARB (context->VirtualBinding) and records it as unit 1's
 * TexEnv, and applies BSrc/BDst through GLBlendFunc.
 *
 * DIFFERENCE FROM THE ORIGINAL: since there is no deferred buffer, this call
 * cannot retroactively affect geometry already submitted by an earlier
 * glEnd() -- unlike the original, where BSrc/BDst/TexEnv only ever applied to
 * the buffer this SAME call flushes. The blend func and unit-1 texenv mode
 * set here persist forward (ordinary GL state semantics) rather than being
 * scoped to-and-reverted-after one buffered draw. A caller must therefore
 * make this call BEFORE the glBegin/glEnd pair it is meant to affect, not
 * after it as the original's buffered model allowed.
 *
 * That order requirement is DETECTED rather than only documented. The
 * original's buffered model is not restored and must not be: multitexturing
 * here is one shader pass that samples both units, so there is no second pass
 * for BSrc/BDst to drive, and the original's own early-out is `polypointer ==
 * 0` -- there is no polypointer. Restoring it would mean adding a deferral
 * buffer purely to honour a call-order convention.
 */

/* Set here, cleared by draw.c when a multitextured draw is actually emitted.
 * Still set at the NEXT call means nothing multitextured was drawn in between,
 * which is base MiniGL's buffered order -- where this call flushed the geometry
 * itself. A program that calls this exactly once is therefore not caught; the
 * pattern this finds is the per-frame one both the multitexture demo and
 * glquake use. */
int g_mgl_mtex_flush_pending = 0;

void MGLDrawMultitexBuffer(GLcontext context, GLenum BSrc, GLenum BDst, GLenum TexEnv)
{
	static int said = 0;

	/* Validated before anything changes, as GLTexEnvi validates its target and
	 * pname. This call takes MODULATE, DECAL and REPLACE; GL_ADD on unit 1 is
	 * set through glTexEnvi (EXT_texture_env_add), and draw.c maps any other
	 * mode to MODULATE -- so recording an unsupported mode
	 * leaves context->TexEnv[1] disagreeing with the combine the draw takes. The
	 * blend factors need no check here: GLBlendFunc already raises
	 * GL_INVALID_ENUM for both. */
	if (TexEnv != GL_MODULATE && TexEnv != GL_DECAL && TexEnv != GL_REPLACE)
	{
		GLFlagError(context, 1, GL_INVALID_ENUM);
		return;
	}

	if (g_mgl_mtex_flush_pending && !said)
	{
		said = 1;
		D(("MGLDrawMultitexBuffer: called again with no multitextured draw in "
		   "between. Base MiniGL flushed a buffered draw HERE; this driver "
		   "cannot, because the geometry already went out at glEnd. Call it "
		   "BEFORE the glBegin/glEnd pair it should affect. Said once per run.\n"));
	}
	g_mgl_mtex_flush_pending = 1;

	/* The texture object's texenv_mode is deliberately NOT written. draw.c reads
	 * context->TexEnv[1] for the unit's combine mode and does not read the
	 * object's field, so the write would be dead -- and that field's per-object
	 * permanence is what produces glquake's white-texture failure (its surface
	 * path's own comment), so writing it keeps that failure one `if` away. */
	if (context->TexEnv[1] != TexEnv)
	{
		context->TexEnv[1] = TexEnv;
		tex_UpdateExtended(context);
	}

	GLBlendFunc(context, BSrc, BDst);
}

/* GL_SGIS_texture_lod on the bound texture (see V3DTexture.base_level). */
static void tex_SetLevelRange(GLcontext context, GLenum pname, GLint level)
{
	V3DTexture *tex = tex_Bound(context);

	if (!tex) return;
	if (level > 255) level = 255;
	if (pname == GL_TEXTURE_BASE_LEVEL)
		tex->base_level = (v3d_u8)level;
	else
		tex->max_level_gl = (v3d_u8)level;
	tex->lod_key = V3D_TEX_LOD_KEY(tex);
}

static void tex_SetLod(GLcontext context, GLenum pname, GLint lod)
{
	V3DTexture *tex = tex_Bound(context);

	if (!tex) return;
	if (lod < -128) lod = -128;
	if (lod > 127) lod = 127;
	if (pname == GL_TEXTURE_MIN_LOD)
		tex->min_lod = (signed char)lod;
	else
		tex->max_lod = (signed char)lod;
	tex->lod_key = V3D_TEX_LOD_KEY(tex);
}

/* GL_EXT_texture_filter_anisotropic on the texture `target` reaches (see
 * V3DTexture.max_aniso); `aniso` is 1 or more. */
static void tex_SetAnisotropy(GLcontext context, GLenum target, GLint aniso)
{
	V3DTexture *tex = tex_ForTarget(context, target);

	if (!tex) return;
	tex->max_aniso = (v3d_u8)((aniso > 16) ? 16 : aniso);
}

/*
 * glTexParameteri on GL_TEXTURE_CUBE_MAP: the same parameters as the
 * 2D target's below, on the cube map bound at the active unit -- the
 * TexUnit[].CubeBinding name, never the 2D binding. GL_TEXTURE_WRAP_R is
 * GL 1.2's, checked and kept as the other two wraps are (V3DTexture.wrap_r,
 * into the sampler as MESA does; a cube map's r is a direction's third
 * component, so the TMU's face pick is what reads it). No cube map bound (name
 * 0, the default cube map, which this driver does not have): nothing to set.
 */
static void tex_CubeParameteri(GLcontext context, GLenum target, GLenum pname, GLint param)
{
	/* GL_TEXTURE_3D's object the same way, its binding instead. */
	V3DTexture *tex = tex_ForTarget(context, target);
	v3d_u8 mode;

	switch (pname)
	{
		case GL_TEXTURE_MIN_FILTER:
			if (tex)
			{
				tex->min_filter = tex_GLFilter2V3D((GLenum)param);
				tex->mip_filter_nearest = tex_GLMipFilterNearest((GLenum)param);
			}
			break;
		case GL_TEXTURE_MAG_FILTER:
			if (tex)
				tex->mag_filter = tex_GLFilter2V3D((GLenum)param);
			break;
		case GL_TEXTURE_WRAP_S:
			if (tex_WrapMode(context, (GLenum)param, &mode) && tex)
			{
				tex->wrap_s = mode;
				tex_NoteClamp(tex, (GLenum)param, 1);
			}
			break;
		case GL_TEXTURE_WRAP_T:
			if (tex_WrapMode(context, (GLenum)param, &mode) && tex)
			{
				tex->wrap_t = mode;
				tex_NoteClamp(tex, (GLenum)param, 2);
			}
			break;
		case GL_TEXTURE_WRAP_R:
			if (tex_WrapMode(context, (GLenum)param, &mode) && tex)
			{
				tex->wrap_r = mode;
				tex_NoteClamp(tex, (GLenum)param, 4);
			}
			break;
		/* GL_EXT_texture_filter_anisotropic, as on the 2D target. */
		case GL_TEXTURE_MAX_ANISOTROPY_EXT:
			if (param < 1)
				GLFlagError(context, 1, GL_INVALID_VALUE);
			else
				tex_SetAnisotropy(context, target, param);
			break;
		case GL_TEXTURE_BASE_LEVEL:
		case GL_TEXTURE_MAX_LEVEL:
			if (param < 0)
				GLFlagError(context, 1, GL_INVALID_VALUE);
			else if (tex)
			{
				if (param > 255) param = 255;
				if (pname == GL_TEXTURE_BASE_LEVEL)
					tex->base_level = (v3d_u8)param;
				else
					tex->max_level_gl = (v3d_u8)param;
				tex->lod_key = V3D_TEX_LOD_KEY(tex);
			}
			break;
		case GL_TEXTURE_MIN_LOD:
		case GL_TEXTURE_MAX_LOD:
			if (tex)
			{
				if (param < -128) param = -128;
				if (param > 127) param = 127;
				if (pname == GL_TEXTURE_MIN_LOD)
					tex->min_lod = (signed char)param;
				else
					tex->max_lod = (signed char)param;
				tex->lod_key = V3D_TEX_LOD_KEY(tex);
			}
			break;
		default:
			GLFlagError(context, 1, GL_INVALID_ENUM);
	}
}

/* Out of line: GLTexParameterfv and GLTexParameteriv below call it, and
 * -finline-functions would give each a copy. */
__attribute__((noinline)) void GLTexParameteri(GLcontext context, GLenum target, GLenum pname, GLint param)
{
	/* The cube map's own, and the 3D texture's. Every other target
	 * reaches the 2D binding below. */
	if (target == GL_TEXTURE_CUBE_MAP || target == GL_TEXTURE_3D)
	{
		tex_CubeParameteri(context, target, pname, param);
		return;
	}

	switch(pname)
	{
		/*
		 * Each case writes ONLY the field it names, onto the texture bound at
		 * the active unit. Passing the unnamed half from anywhere outside the
		 * texture would stamp it with another texture's value.
		 *
		 * No context-wide copy exists: the four GLcontext fields that could
		 * hold one are reserved (context.h), glGetTexParameter reading the
		 * bound texture's own and nothing else reading them. All four carry
		 * something else: RequestedBuffers, CurPolygonModeBack, CloseWorkbench
		 * and PerspectiveMapping_State.
		 */
		case GL_TEXTURE_MIN_FILTER:
			tex_SetMinFilter(context, (GLenum)param);
			break;

		case GL_TEXTURE_MAG_FILTER:
			tex_SetMagFilter(context, (GLenum)param);
			break;

		case GL_TEXTURE_WRAP_S:
			tex_SetWrapS(context, (GLenum)param);
			break;

		case GL_TEXTURE_WRAP_T:
			tex_SetWrapT(context, (GLenum)param);
			break;

		/* GL_SGIS_texture_lod. A negative level is GL_INVALID_VALUE; the LODs
		 * take any value, clamped to what the hardware holds. */
		case GL_TEXTURE_BASE_LEVEL:
		case GL_TEXTURE_MAX_LEVEL:
			if (param < 0)
				GLFlagError(context, 1, GL_INVALID_VALUE);
			else
				tex_SetLevelRange(context, pname, param);
			break;
		case GL_TEXTURE_MIN_LOD:
		case GL_TEXTURE_MAX_LOD:
			tex_SetLod(context, pname, param);
			break;

		/* GL_EXT_texture_filter_anisotropic. Below 1 is GL_INVALID_VALUE;
		 * above the 16 GL_MAX_TEXTURE_MAX_ANISOTROPY_EXT answers is 16. */
		case GL_TEXTURE_MAX_ANISOTROPY_EXT:
			if (param < 1)
				GLFlagError(context, 1, GL_INVALID_VALUE);
			else
				tex_SetAnisotropy(context, target, param);
			break;

		/* GL_TEXTURE_BORDER_COLOR is four values: GLTexParameterfv and
		 * GLTexParameteriv take it, and here it is GL_INVALID_ENUM, as GL
		 * has it for the one-value forms. */
		default:
			GLFlagError(context, 1, GL_INVALID_ENUM);
	}
}

/* A colour component as the texels hold it: clamped to [0,1], as GL clamps
 * GL_TEXTURE_BORDER_COLOR, in 8 bits. NaN reads as 0. Truncated, then moved
 * by the fraction left: a cast rounds under the caller's FPCR, so
 * v * 255 + 0.5 comes out one high under round-to-nearest (mgl_FloatToInt,
 * others.c). */
static v3d_u8 tex_UnitToByte(GLfloat v)
{
	GLfloat x, rem;
	GLint   i;

	if (!(v > 0.0f))
		return 0;
	if (v >= 1.0f)
		return 255;
	x = v * 255.0f;
	i = (GLint)x;
	rem = x - (GLfloat)i;
	/* `<`, not `<=`: a cast that rounds (fmove.l under the caller's FPCR)
	 * turns 127.5 into 128 and leaves -0.5, which is the tie resolved. */
	if (rem >= 0.5f)
		i++;
	else if (rem < -0.5f)
		i--;
	return (v3d_u8)i;
}

/* GL_ARB_texture_border_clamp's colour on the texture `target` reaches (see
 * V3DTexture.border_r and v3d_texture_emit_state, which converts it to the
 * texture's base format). Out of line, for the two callers below. */
static __attribute__((noinline)) void tex_SetBorder(GLcontext context, GLenum target, const GLfloat *c)
{
	V3DTexture *tex = tex_ForTarget(context, target);

	if (!tex) return;
	tex->border_r   = tex_UnitToByte(c[0]);
	tex->border_g   = tex_UnitToByte(c[1]);
	tex->border_b   = tex_UnitToByte(c[2]);
	tex->border_a   = tex_UnitToByte(c[3]);
	tex->border_key = V3D_TEX_BORDER_KEY(tex);
}

/*
 * glTexParameterfv. GL_TEXTURE_BORDER_COLOR takes all four values; every
 * other name takes the first, as glTexParameterf would: the maximum
 * anisotropy checked as the float it is, so 0.5 is GL_INVALID_VALUE and not
 * a 0 that happens to be refused too, and the rest through GLTexParameteri,
 * a value no GLint holds being no name it takes (GL_INVALID_ENUM, the
 * library's glTexParameterf's rule).
 */
/* A float toward zero whatever the caller's FPCR: GCC 6.5's own optimiser
 * pass (-fbbb) deletes the fintrz of a cast whose float already sits in an
 * FP register, leaving an fmove.l that rounds by FPCR; the library's
 * glTexParameterf (slot 215) truncates. So glTexParameterf and glTexParameterfv give the same name or
 * count for the same value (an anisotropy of 1.5 is off through both). */
static GLint tex_FloatToward0(GLfloat v)
{
	GLint i = (GLint)v;

	if (v >= 0.0f && (GLfloat)i > v)
		i--;
	else if (v < 0.0f && (GLfloat)i < v)
		i++;
	return i;
}

void GLTexParameterfv(GLcontext context, GLenum target, GLenum pname, const GLfloat *params)
{
	GLfloat v;

	if (pname == GL_TEXTURE_BORDER_COLOR)
	{
		tex_SetBorder(context, target, params);
		return;
	}

	v = params[0];
	if (pname == GL_TEXTURE_MAX_ANISOTROPY_EXT)
	{
		if (!(v >= 1.0f))
		{
			GLFlagError(context, 1, GL_INVALID_VALUE);
			return;
		}
		if (v > 16.0f)
			v = 16.0f;
	}
	else if (!(v >= -2147483648.0f && v < 2147483648.0f))
	{
		GLFlagError(context, 1, GL_INVALID_ENUM);
		return;
	}
	GLTexParameteri(context, target, pname, tex_FloatToward0(v));
}

/* glTexParameteriv. A colour given as integers maps 2^31-1 to 1.0, as GL
 * maps every signed integer colour; the rest is GLTexParameteri's. */
void GLTexParameteriv(GLcontext context, GLenum target, GLenum pname, const GLint *params)
{
	GLfloat c[4];
	int i;

	if (pname == GL_TEXTURE_BORDER_COLOR)
	{
		for (i = 0; i < 4; i++)
			c[i] = (GLfloat)params[i] / 2147483647.0f;
		tex_SetBorder(context, target, c);
		return;
	}
	GLTexParameteri(context, target, pname, params[0]);
}

/* The GL name of a V3D_TEXFILTER_* and its mip filter, as glTexParameteri
 * was given it (tex_GLFilter2V3D and tex_GLMipFilterNearest in reverse). */
static GLint tex_V3DFilter2GL(v3d_u8 filter, v3d_u8 mip_nearest)
{
	switch (filter)
	{
		case V3D_TEXFILTER_LINEAR:         return GL_LINEAR;
		case V3D_TEXFILTER_NEAREST_MIPMAP:
			return mip_nearest ? GL_NEAREST_MIPMAP_NEAREST : GL_NEAREST_MIPMAP_LINEAR;
		case V3D_TEXFILTER_LINEAR_MIPMAP:
			return mip_nearest ? GL_LINEAR_MIPMAP_NEAREST : GL_LINEAR_MIPMAP_LINEAR;
	}
	return GL_NEAREST;
}

static GLint tex_V3DWrap2GL(v3d_u8 wrap, int gl_clamp)
{
	switch (wrap)
	{
		case V3D_TEXWRAP_CLAMP:  return gl_clamp ? GL_CLAMP : GL_CLAMP_TO_EDGE;
		case V3D_TEXWRAP_BORDER: return GL_CLAMP_TO_BORDER;
		case V3D_TEXWRAP_MIRROR: return GL_MIRRORED_REPEAT;
	}
	return GL_REPEAT;
}

static void tex_SetDefaults(V3DTexture *tex);

/*
 * glGetTexParameter: the state of the texture bound at the active unit for
 * GL_TEXTURE_2D or GL_TEXTURE_CUBE_MAP, or of a new texture where there is
 * no object yet. Every value but the border colour is a whole number, so the one
 * answer below serves both getters. GL_SGIS_texture_lod's values come back as
 * the texture holds them: whole levels, and GL's 1000 and -1000 for the
 * values it keeps as "no limit". GL_TEXTURE_PRIORITY and GL_TEXTURE_RESIDENT
 * are not answered (GL_INVALID_ENUM): no priority is kept (see
 * GLPrioritizeTextures) and the residence name is not in <mgl/gl.h>.
 *
 * Returns the texture, or NULL with the error flagged.
 */
static V3DTexture *tex_Queried(GLcontext context, GLenum target, V3DTexture *def)
{
	V3DTexture *tex;

	if (target != GL_TEXTURE_2D && target != GL_TEXTURE_CUBE_MAP && target != GL_TEXTURE_3D)
	{
		GLFlagError(context, 1, GL_INVALID_ENUM);
		return NULL;
	}
	tex = tex_ForTarget(context, target);
	if (!tex)
	{
		tex_SetDefaults(def);
		tex = def;
	}
	return tex;
}

static int tex_QueryWhole(const V3DTexture *tex, GLenum pname, GLint *v)
{
	switch (pname)
	{
		case GL_TEXTURE_MIN_FILTER:
			*v = tex_V3DFilter2GL(tex->min_filter, tex->mip_filter_nearest);
			return 1;
		case GL_TEXTURE_MAG_FILTER:
			*v = (tex->mag_filter == V3D_TEXFILTER_LINEAR ||
			      tex->mag_filter == V3D_TEXFILTER_LINEAR_MIPMAP) ? GL_LINEAR : GL_NEAREST;
			return 1;
		case GL_TEXTURE_WRAP_S: *v = tex_V3DWrap2GL(tex->wrap_s, tex->wrap_clamp_gl & 1); return 1;
		case GL_TEXTURE_WRAP_T: *v = tex_V3DWrap2GL(tex->wrap_t, tex->wrap_clamp_gl & 2); return 1;
		case GL_TEXTURE_WRAP_R: *v = tex_V3DWrap2GL(tex->wrap_r, tex->wrap_clamp_gl & 4); return 1;
		case GL_TEXTURE_MAX_ANISOTROPY_EXT:
			*v = (tex->max_aniso > 1) ? (GLint)tex->max_aniso : 1;
			return 1;
		case GL_TEXTURE_BASE_LEVEL: *v = (GLint)tex->base_level; return 1;
		case GL_TEXTURE_MAX_LEVEL:
			*v = (tex->max_level_gl == 255) ? 1000 : (GLint)tex->max_level_gl;
			return 1;
		case GL_TEXTURE_MIN_LOD:
			*v = (tex->min_lod == -128) ? -1000 : (GLint)tex->min_lod;
			return 1;
		case GL_TEXTURE_MAX_LOD:
			*v = (tex->max_lod == 127) ? 1000 : (GLint)tex->max_lod;
			return 1;
	}
	return 0;
}

/* An 8-bit colour component as GL's integer form of a colour: 1.0 is
 * 2^31-1, rounded to nearest, in integers (2^31-1 = 255 * 8421504 + 127). */
static GLint tex_ByteToInt(v3d_u8 b)
{
	return (GLint)((ULONG)b * 8421504UL + ((ULONG)b * 127UL + 127UL) / 255UL);
}

/* Both getters: into iv or fv, whichever is not NULL. Out of line so the
 * two do not each carry a copy (-finline-functions). */
static __attribute__((noinline)) void tex_GetParameter(GLcontext context, GLenum target, GLenum pname,
                                                       GLint *iv, GLfloat *fv)
{
	V3DTexture  def;
	V3DTexture *tex = tex_Queried(context, target, &def);
	v3d_u8      c[4];
	GLint       v;
	int         i;

	if (tex && pname == GL_TEXTURE_BORDER_COLOR)
	{
		c[0] = tex->border_r;
		c[1] = tex->border_g;
		c[2] = tex->border_b;
		c[3] = tex->border_a;
		for (i = 0; i < 4; i++)
		{
			if (iv) iv[i] = tex_ByteToInt(c[i]);
			else    fv[i] = (GLfloat)c[i] / 255.0f;
		}
		return;
	}
	if (!tex || !tex_QueryWhole(tex, pname, &v))
	{
		/* Deterministic, as in the glGet* getters (others.c). */
		v = 0;
		if (tex)
			GLFlagError(context, 1, GL_INVALID_ENUM);
	}
	if (iv) iv[0] = v;
	else    fv[0] = (GLfloat)v;
}

void GLGetTexParameterfv(GLcontext context, GLenum target, GLenum pname, GLfloat *params)
{
	tex_GetParameter(context, target, pname, NULL, params);
}

void GLGetTexParameteriv(GLcontext context, GLenum target, GLenum pname, GLint *params)
{
	tex_GetParameter(context, target, pname, params, NULL);
}

/*
 * The alignments, row lengths and skips are validated before they are stored.
 * The skips MOVE THE READ POINTER in tex_ConvertToRGBA8, so a negative one
 * would read in front of the caller's buffer; an alignment of 0 or a negative
 * would be worse still, since it feeds the row-padding arithmetic.
 *
 * GL's own rules, so this rejects nothing a conforming program does: the two
 * alignments accept 1, 2, 4 or 8, and the row length and both skips must not
 * be negative. A rejected value leaves the old one in place.
 *
 * Every GL 1.1 and 1.2 name is stored; the default arm records nothing for
 * a name it does not know. GL_UNPACK_LSB_FIRST is glBitmap's bit order
 * (others.c), the image height and skip the 3D uploads'. GL_UNPACK_SWAP_BYTES is kept for the
 * multi-byte component types (tex_WideToByte) and the packed 8-8-8-8 ones
 * (tex_UnpackType). The packed 16-bit types do not swap.
 *
 * The pack row length, skips and byte order are stored because GLReadPixels
 * (others.c) packs its result with them, with the same validation as the
 * unpack side. GL_PACK_LSB_FIRST is stored and answered only -- it applies to
 * GL_BITMAP, which this driver never reads.
 */
void GLPixelStorei(GLcontext context, GLenum pname, GLint param)
{
	switch(pname)
	{
		case GL_PACK_ALIGNMENT:
		case GL_UNPACK_ALIGNMENT:
			if (param != 1 && param != 2 && param != 4 && param != 8)
			{
				GLFlagError(context, 1, GL_INVALID_VALUE);
				return;
			}
			if (pname == GL_PACK_ALIGNMENT) context->PackAlign   = param;
			else                            context->UnpackAlign = param;
			break;

		case GL_UNPACK_ROW_LENGTH:
		case GL_UNPACK_SKIP_PIXELS:
		case GL_UNPACK_SKIP_ROWS:
			if (param < 0)
			{
				GLFlagError(context, 1, GL_INVALID_VALUE);
				return;
			}
			if      (pname == GL_UNPACK_ROW_LENGTH)  context->CurUnpackRowLength  = param;
			else if (pname == GL_UNPACK_SKIP_PIXELS) context->CurUnpackSkipPixels = param;
			else                                     context->CurUnpackSkipRows   = param;
			break;

		case GL_PACK_ROW_LENGTH:
		case GL_PACK_SKIP_PIXELS:
		case GL_PACK_SKIP_ROWS:
			if (param < 0)
			{
				GLFlagError(context, 1, GL_INVALID_VALUE);
				return;
			}
			if      (pname == GL_PACK_ROW_LENGTH)  context->PackRowLength  = param;
			else if (pname == GL_PACK_SKIP_PIXELS) context->PackSkipPixels = param;
			else                                   context->PackSkipRows   = param;
			break;

		case GL_PACK_SWAP_BYTES:
			context->PackSwapBytes = (param != 0) ? GL_TRUE : GL_FALSE;
			break;
		case GL_PACK_LSB_FIRST:
			context->PackLsbFirst  = (param != 0) ? GL_TRUE : GL_FALSE;
			break;
		case GL_UNPACK_SWAP_BYTES:
			context->UnpackSwapBytes = (param != 0) ? GL_TRUE : GL_FALSE;
			break;
		case GL_UNPACK_LSB_FIRST:   /* glBitmap's bit order (others.c) */
			context->UnpackLsbFirst = (param != 0) ? GL_TRUE : GL_FALSE;
			break;
		/* GL 1.2: a 3D image's rows per slice and slices skipped. */
		case GL_UNPACK_IMAGE_HEIGHT:
		case GL_UNPACK_SKIP_IMAGES:
		case GL_PACK_IMAGE_HEIGHT:
		case GL_PACK_SKIP_IMAGES:
			if (param < 0)
			{
				GLFlagError(context, 1, GL_INVALID_VALUE);
				return;
			}
			if      (pname == GL_UNPACK_IMAGE_HEIGHT) context->UnpackImageHeight = param;
			else if (pname == GL_UNPACK_SKIP_IMAGES)  context->UnpackSkipImages  = param;
			else if (pname == GL_PACK_IMAGE_HEIGHT)   context->PackImageHeight   = param;
			else                                      context->PackSkipImages    = param;
			break;

		default:
			break;
	}
}

/*
 * A texture object with no image yet. GL 1.1 3.8.8 creates one the first time a
 * name is bound, with the default state below, and it stays INCOMPLETE until
 * glTexImage2D gives it a level 0 -- which is what width == 0 records here.
 * draw.c treats an incomplete texture as no texture at all, so binding a fresh
 * name disables texturing rather than sampling memory that was never allocated.
 *
 * These defaults live here, at creation, and nowhere else. glTexImage2D must not
 * reapply them when it (re)allocates: that silently discards any
 * glTexParameteri the application made between the bind and the upload --
 * the ordering every Quake engine's lightmap setup uses.
 */
static void tex_SetDefaults(V3DTexture *tex)
{
	memset(tex, 0, sizeof(V3DTexture));
	tex->min_filter         = tex_GLFilter2V3D(GL_NEAREST);
	tex->mag_filter         = tex_GLFilter2V3D(GL_LINEAR);
	tex->mip_filter_nearest = tex_GLMipFilterNearest(GL_NEAREST);
	tex->wrap_s             = V3D_TEXWRAP_REPEAT;
	tex->wrap_t             = V3D_TEXWRAP_REPEAT;
	tex->texenv_mode        = V3D_TEXENV_MODULATE;
	tex->max_level_gl       = 255;      /* GL_TEXTURE_MAX_LEVEL 1000 */
	tex->min_lod            = -128;     /* GL_TEXTURE_MIN_LOD -1000 */
	tex->max_lod            = 127;      /* GL_TEXTURE_MAX_LOD 1000 */
	tex->lod_key            = V3D_TEX_LOD_KEY(tex);
	tex->max_aniso          = 1;        /* GL_TEXTURE_MAX_ANISOTROPY_EXT 1, off */
	/* GL_TEXTURE_BORDER_COLOR (0,0,0,0): the memset's zeros. */
	tex->border_key         = V3D_TEX_BORDER_KEY(tex);
}

static V3DTexture *tex_NewObject(GLcontext context, GLuint name)
{
	V3DTexture *tex = (V3DTexture *)malloc(sizeof(V3DTexture));

	if (!tex)
		return NULL;

	tex_SetDefaults(tex);

	context->textureObjects[name] = tex;
	return tex;
}

extern int       g_mglv3d_dl_record;   /* dlist.c */
extern void      dl_RecordBindTexture(GLcontext context, GLenum target, GLuint texture);

/*
 * glBindTexture(GL_TEXTURE_CUBE_MAP) (GL_ARB_texture_cube_map): the active
 * unit's cube map binding, a separate one from its 2D binding, as GL has it.
 * The first bind of an unused name makes a cube map object (V3DTexture.cube)
 * -- as for GL_TEXTURE_2D, so the faces' glTexImage2D and glTexParameteri
 * have an object to reach; a name already made for GL_TEXTURE_2D is refused
 * with GL_INVALID_OPERATION, as GLBindTexture refuses a cube map on the 2D
 * target. Name 0, the default cube map, binds nothing: this driver has no
 * default cube map, and a unit with it samples nothing. The backend caches no
 * pointer: the extended draw resolves the name at each draw (drawext.c).
 */
static void tex_BindCube(GLcontext context, GLuint texture)
{
	V3DTexture *tex;

	if (texture != 0 && !tex_NameInRange(context, texture))
	{
		GLFlagError(context, 1, GL_INVALID_VALUE);
		return;
	}
	if (context->textureObjects == NULL)
		return;
	if (texture != 0)
	{
		tex = context->textureObjects[texture];
		if (tex == NULL)
		{
			tex = tex_NewObject(context, texture);
			if (tex != NULL)
				tex->cube = 1;
		}
		else if (!tex->cube)
		{
			GLFlagError(context, 1, GL_INVALID_OPERATION);
			return;
		}
	}
	context->TexUnit[context->ActiveTexture].CubeBinding = (GLint)texture;
}

/* glBindTexture(GL_TEXTURE_3D), as tex_BindCube: its own binding per unit,
 * the first bind of an unused name makes a 3D object (V3DTexture.dim3), a
 * name made for another target is refused, and name 0 binds nothing. */
static void tex_Bind3D(GLcontext context, GLuint texture)
{
	V3DTexture *tex;

	if (texture != 0 && !tex_NameInRange(context, texture))
	{
		GLFlagError(context, 1, GL_INVALID_VALUE);
		return;
	}
	if (context->textureObjects == NULL)
		return;
	if (texture != 0)
	{
		tex = context->textureObjects[texture];
		if (tex == NULL)
		{
			tex = tex_NewObject(context, texture);
			if (tex != NULL)
				tex->dim3 = 1;
		}
		else if (!tex->dim3)
		{
			GLFlagError(context, 1, GL_INVALID_OPERATION);
			return;
		}
	}
	context->TexUnit[context->ActiveTexture].Binding3D = (GLint)texture;
}

void GLBindTexture(GLcontext context, GLenum target, GLuint texture)
{
   int active;

	/* While a display list is compiled the bind is recorded in it, and done
	 * now as well (dlist.c, dl_RecordBindTexture). */
	if (g_mglv3d_dl_record)
		dl_RecordBindTexture(context, target, texture);

	/* GL_TEXTURE_2D in one compare; GL_TEXTURE_CUBE_MAP and GL_TEXTURE_3D
	 * bind the active unit's binding for their target, and any
	 * other target is refused with the binding left alone. */
	if (target != GL_TEXTURE_2D)
	{
		if (target == GL_TEXTURE_CUBE_MAP)
			tex_BindCube(context, texture);
		else if (target == GL_TEXTURE_3D)
			tex_Bind3D(context, texture);
		else
			GLFlagError(context, 1, GL_INVALID_ENUM);
		return;
	}

	/* A name past the end of the tables is refused, not indexed.
	 *
	 * Strict GL 1.1 has no error here: any unsigned integer is a legal
	 * texture name, and binding an unused one creates the object. This driver
	 * cannot do that -- the tables are a fixed textureObjectCount, sized at
	 * context creation -- so the honest failure is GL_INVALID_VALUE and no
	 * state change. A client that genuinely needs higher names needs a bigger
	 * table (mglChooseTextureBufferSize), not a silent wrong binding.
	 *
	 * Name 0 is the default texture and stays legal; the NULL-table case is
	 * covered too, since tex_NameInRange tests both arrays. */
	if (texture != 0 && !tex_NameInRange(context, texture))
	{
		D(("[texture] GLBindTexture OUT OF BOUNDS: texture=%ld textureObjectCount=%ld\n",
			(LONG)texture, (LONG)context->textureObjectCount));
		GLFlagError(context, 1, GL_INVALID_VALUE);
		return;
	}
	if (context->textureObjects == NULL)
		return;

	/* GL 1.1 3.8.8: the first bind of an unused name CREATES the object, so a
	 * glTexParameteri before any glTexImage2D has an object to reach. Name 0 is
	 * the default texture and is never created here. A failed allocation leaves
	 * the slot NULL, which the draw path treats as no texture. */
	if (texture != 0 && context->textureObjects[texture] == NULL)
		(void)tex_NewObject(context, texture);

	/* A name made for the cube map or the 3D target is not a 2D texture
	 * (GL 1.3 3.8.12: GL_INVALID_OPERATION, the binding left alone). */
	if (texture != 0 && context->textureObjects[texture] != NULL &&
	    (context->textureObjects[texture]->cube || context->textureObjects[texture]->dim3))
	{
		GLFlagError(context, 1, GL_INVALID_OPERATION);
		return;
	}

   active = context->ActiveTexture;

   /* Unit 0 first: one test for the common bind. */
   if (active == 0)
   {
	context->CurrentBinding = texture;
	/* The backend's own per-unit binding (context.h), resolved through
	 * CurrentBinding exactly as the GL-side state around it is. */
	context->backend.bound_texture[0] = context->textureObjects[context->CurrentBinding];

	/* BINDING CHANGES NO ENVIRONMENT. GL 1.1 3.8.9 makes the environment
	 * per UNIT, so a unit set to GL_REPLACE stays GL_REPLACE whatever texture
	 * arrives on it. Filter and wrap are untouched for the matching reason --
	 * see the unit-1 branch below. */
   }
   else if (active < MAX_TEXUNIT)
   {
	context->VirtualBinding = texture;
	/* See the bound_texture[0] comment in the unit-0 branch above. */
	context->backend.bound_texture[1] = context->textureObjects[context->VirtualBinding];

	/* A BIND CHANGES NO FILTER OR WRAP. Both are per-object state living on
	 * the texture object, so there is nothing context-wide for a bind to
	 * reset -- and resetting one would change the filtering a later
	 * glTexParameteri hands the NEXT texture. */
   }
   else
   {
	/* Units 2 and 3: the name only. The backend caches no pointer for them --
	 * the extended draw resolves their names at each draw (drawext.c). */
	context->TexUnit[active].Binding = texture;
   }
}

/* GL (format, type) -> V3D_SRCFMT_* -- internalformat is applied separately,
 * see tex_InternalFormatNoAlpha. See this file's header comment for the
 * mappings.
 *
 * The packed 16-bit formats are accepted in `format` as well as in `type`,
 * because an application may name them either way -- a lightmap uploaded with
 * `type` GL_UNSIGNED_BYTE and the packed format in `format` reaches here.
 *
 * Returns -1 for a combination with no source format here; the callers must
 * bail out on that rather than upload. */
/* GL_COLOR_INDEX.
 *
 * Paletted textures are not a V3D source format and never can be: the V3D
 * TMU has no palette hardware, so an indexed image has to be expanded to
 * RGBA8 on the CPU during upload. That makes this a GL-side concern, not a
 * backend one -- the palette lives in the GL context (GLColorTable fills
 * context->PaletteData) and no V3D_SRCFMT_* is appropriate. Rather than
 * invent a backend enum value the hardware cannot mean, GL_COLOR_INDEX gets
 * a pseudo source format understood only inside this file, deliberately far
 * outside the V3D_SRCFMT_* range so it can never be mistaken for one if it
 * escapes into a backend call.
 */
#define TEX_SRCFMT_COLOR_INDEX8 0x100

/* The expanded palette, in final destination form -- see tex_BuildPaletteLUT.
 * File-static rather than a local: 1KB is more stack than an AmigaOS program
 * should take for granted, and this driver is single-context by construction,
 * so there is no second consumer to race with. Rebuilt per upload, since the
 * application may call glColorTable between uploads. */
static v3d_u32 g_tex_palette_lut[256];

/* The palette an upload expands through when it is a texture's own
 * (tex_PalSelect); NULL: the shared one, context->PaletteData. */
static const GLubyte *s_upload_pal;
static GLint s_upload_pal_size;

/* Expands context->PaletteData into g_tex_palette_lut. Returns 0 on success,
 * -1 if no palette has been supplied.
 *
 * DESTINATION BYTE ORDER, derived from v3d_texture_convert_row's own RGBA8
 * case rather than guessed. That case reads source bytes R,G,B,A and stores
 *
 *     LE32((a << 24) | (b << 16) | (g << 8) | r)
 *
 * i.e. it builds the value as the GPU sees it (little-endian ABGR8888) and
 * then byteswaps host->GPU. LE32 is a real swap on this target -- three m68k
 * instructions, rol.w/swap/rol.w (v3d_types.h) -- so on this big-endian host
 * the two steps cancel and the bytes that actually land in memory are simply
 * R,G,B,A. Writing that directly, as below, is the same result with no swap.
 *
 * Doing it here, once per palette entry, is the point of the LUT: the colour
 * maths runs at most 256 times per upload instead of once per texel, and the
 * per-pixel loop reduces to one indexed load and one store. For a 256x256
 * paletted texture that is 256 conversions rather than 65,536.
 *
 * Entries beyond PaletteSize are filled with opaque black. GL leaves an
 * out-of-range index undefined; opaque black is the least surprising choice
 * and, unlike transparent, cannot interact oddly with alpha test or blending.
 */
static int tex_BuildPaletteLUT(GLcontext context, int opaque)
{
	const GLubyte *pal = s_upload_pal ? s_upload_pal : (const GLubyte *)context->PaletteData;
	int entries = s_upload_pal ? (int)s_upload_pal_size : (int)context->PaletteSize;
	int i;

	if (pal == NULL || entries <= 0)
		return -1;

	if (entries > 256)
		entries = 256;

	/* GLColorTable stores every entry as four bytes R,G,B,A, already
	 * converted from the caller's format, type and internalformat (see its
	 * header comment), so there is one layout to read here. */
	for (i = 0; i < entries; i++)
	{
		const GLubyte *e = pal + (i * 4);
		v3d_u32 r = e[0], g = e[1], b = e[2], a = e[3];

		/* An RGB internalformat stores no alpha: forced here, once per
		 * entry, so the per-texel loop stays one load and one store. */
		if (opaque) a = 0xff;

		g_tex_palette_lut[i] = (r << 24) | (g << 16) | (b << 8) | a;
	}

	for (; i < 256; i++)
		g_tex_palette_lut[i] = 0x000000ffUL; /* opaque black */

	return 0;
}

static int tex_GLFormatToSrcFmt(GLenum format, GLenum type)
{
	/* GL_EXT_bgra, and GL 1.2's packed 32-bit types. A packed GLuint lies in
	 * memory most significant byte first on the 68k, so GL_BGRA with
	 * GL_UNSIGNED_INT_8_8_8_8_REV (A in the top byte) is A,R,G,B in memory,
	 * GL_BGRA with GL_UNSIGNED_INT_8_8_8_8 the same B,G,R,A as GL_BGRA bytes,
	 * and GL_RGBA with GL_UNSIGNED_INT_8_8_8_8 the same as GL_RGBA bytes. */
	if (format == GL_BGRA)
		return (type == GL_UNSIGNED_INT_8_8_8_8_REV) ? V3D_SRCFMT_ARGB8 :
		       (type == GL_UNSIGNED_BYTE || type == GL_UNSIGNED_INT_8_8_8_8) ? V3D_SRCFMT_BGRA8 : -1;
	if (format == GL_BGR)
		return (type == GL_UNSIGNED_BYTE) ? V3D_SRCFMT_BGR8 : -1;
	if (format == GL_RGBA && type == GL_UNSIGNED_INT_8_8_8_8_REV)
		return V3D_SRCFMT_ABGR8;

	if (type == MGL_UNSIGNED_SHORT_5_6_5 || format == MGL_UNSIGNED_SHORT_5_6_5)
		return V3D_SRCFMT_RGB565;
	if (type == MGL_UNSIGNED_SHORT_4_4_4_4 || format == MGL_UNSIGNED_SHORT_4_4_4_4)
		return V3D_SRCFMT_ARGB4;

	switch (format)
	{
		case GL_RGBA: return V3D_SRCFMT_RGBA8;
		case GL_RGB:  return V3D_SRCFMT_RGB8;
		case 4:       return V3D_SRCFMT_RGBA8;
		case 3:       return V3D_SRCFMT_RGB8;
		case GL_LUMINANCE_ALPHA: return V3D_SRCFMT_LA8;
		case 2:       return V3D_SRCFMT_LA8;
		/* One byte per texel, expanded by the backend to (L,L,L,1) and
		 * (1,1,1,A).
		 *
		 * 1 AND 2 ARE GL'S COMPONENT COUNTS, meaning luminance and
		 * luminance-alpha. They are accepted for the same reason 3 and 4 above
		 * are, and with the same looseness: GL 1.1 allows the counts only as an
		 * INTERNALFORMAT, and this switch sees the pixel-data `format`, so all
		 * four numeric cases are an extension rather than conformance. The
		 * tokens carry their real GL values (GL_ALPHA is 0x1906), and nothing
		 * gl.h defines with the value 1 or 2 is a pixel format, so the two
		 * cannot be confused.
		 *
		 * ONE DIVERGENCE FROM BASE MiniGL, deliberately: there literal 1 WAS
		 * GL_ALPHA under that positional enum, so a 1 meant A8. GL's meaning is
		 * luminance, and that is what it maps to here. */
		case GL_LUMINANCE: return V3D_SRCFMT_L8;
		case 1:            return V3D_SRCFMT_L8;
		case GL_ALPHA:     return V3D_SRCFMT_A8;

		/* Expanded through the palette to RGBA8 on the CPU -- see
		 * TEX_SRCFMT_COLOR_INDEX8 above for why this cannot be a backend
		 * format. Only an 8-bit index is accepted: GL also allows GL_BITMAP
		 * and the wider index types, but the callers here already reject
		 * every `type` except GL_UNSIGNED_BYTE and the two packed 16-bit
		 * ones. */
		case GL_COLOR_INDEX:
			return (type == GL_UNSIGNED_BYTE) ? TEX_SRCFMT_COLOR_INDEX8 : -1;
	}
	/* Anything else (GL_INTENSITY, GL_BITMAP types, ...) has no source format
	 * here. Returns -1; both callers bail out on a negative result instead of
	 * silently uploading uninitialized memory -- see GLTexImage2DNoMIP/
	 * GLTexSubImage2DNoMIP's own srcfmt<0 checks. */
	return -1;
}

static int tex_SrcBytesPerPixel(int srcfmt)
{
	switch (srcfmt)
	{
		case V3D_SRCFMT_RGBA8: case V3D_SRCFMT_ARGB8: return 4;
		case V3D_SRCFMT_BGRA8: case V3D_SRCFMT_ABGR8: return 4;
		case V3D_SRCFMT_RGB8: case V3D_SRCFMT_BGR8: return 3;
		case TEX_SRCFMT_COLOR_INDEX8: return 1; /* one index byte per texel */
		case V3D_SRCFMT_L8: case V3D_SRCFMT_A8: return 1;
		default: return 2; /* ARGB4/ARGB1555/RGB565/LA8 */
	}
}

/* INTERNALFORMAT WITHOUT ALPHA.
 *
 * Base MiniGL chose the STORED format from internalformat (MGLConvert,
 * MiniGL/src/texture.c:926): internalformat 3 or GL_RGB stored an RGBA,
 * 4-4-4-4 or paletted source through RGBA_RGB / SHORT4444_565 / INDEX_RGB,
 * i.e. without its alpha, while 4 or GL_RGBA kept it. That is also the GL
 * rule -- an RGB base internal format has no alpha, so the texture reads as
 * alpha 1 whatever the pixel data held.
 *
 * Done on the DATA, at upload, so drawing costs nothing: no shader variant,
 * no per-draw term. Beyond base's own list this also covers GL_RGB5 and
 * GL_RGB8 (base fell off its switch for both) and the 5-6-5 internal format
 * base accepted. The literal 3 is safe to test: in this header's positional
 * enum 3 is GL_ALPHA_BITS, not a texture format, and the compiler rejects a
 * duplicate case label should that ever change. A compressed internalformat
 * given to glTexImage2D/3D (the ARB generic ones, S3TC) takes its base
 * format's row; its texels are stored uncompressed.
 *
 * One deliberate simplification: GL would turn a GL_ALPHA source stored as
 * RGB into opaque BLACK (an ALPHA pixel group is (0,0,0,A)); this gives
 * opaque white, because the A8 expansion is (1,1,1,A). */
static int tex_InternalFormatNoAlpha(GLint internalformat)
{
	switch (internalformat)
	{
		case 3:
		case GL_RGB:
		case GL_RGB5:
		case GL_RGB8:
		case MGL_UNSIGNED_SHORT_5_6_5:
		case GL_COMPRESSED_RGB_ARB:
		case GL_COMPRESSED_RGB_S3TC_DXT1_EXT:
			return V3D_TEXBASE_NOALPHA;
		case GL_LUMINANCE:
		case 0x803F:                 /* GL_LUMINANCE4 */
		case GL_LUMINANCE8:
		case 0x8041:                 /* GL_LUMINANCE12 */
		case 0x8042:                 /* GL_LUMINANCE16 */
		case GL_COMPRESSED_LUMINANCE_ARB:
			return V3D_TEXBASE_LUMINANCE;
		case GL_LUMINANCE_ALPHA:
		case 0x8043:                 /* GL_LUMINANCE4_ALPHA4 */
		case 0x8044:                 /* GL_LUMINANCE6_ALPHA2 */
		case GL_LUMINANCE8_ALPHA8:
		case 0x8046:                 /* GL_LUMINANCE12_ALPHA4 */
		case 0x8047:                 /* GL_LUMINANCE12_ALPHA12 */
		case 0x8048:                 /* GL_LUMINANCE16_ALPHA16 */
		case GL_COMPRESSED_LUMINANCE_ALPHA_ARB:
			return V3D_TEXBASE_LUMINANCE_ALPHA;
		case GL_INTENSITY:
		case 0x804A:                 /* GL_INTENSITY4 */
		case GL_INTENSITY8:
		case 0x804C:                 /* GL_INTENSITY12 */
		case 0x804D:                 /* GL_INTENSITY16 */
		case GL_COMPRESSED_INTENSITY_ARB:
			return V3D_TEXBASE_INTENSITY;
		case GL_ALPHA:
		case 0x803B:                 /* GL_ALPHA4 */
		case GL_ALPHA8:
		case 0x803D:                 /* GL_ALPHA12 */
		case 0x803E:                 /* GL_ALPHA16 */
		case GL_COMPRESSED_ALPHA_ARB:
			return V3D_TEXBASE_ALPHA;
	}
	/* 1 and 2 stay RGBA: base MiniGL's enum gives them to GL_ALPHA and
	 * GL_ALPHA8 (see tex_GLFormatToSrcFmt), so their meaning is not safe to
	 * guess. */
	return V3D_TEXBASE_RGBA;
}

/* An RGB or RGBA base internalformat, which EXT_framebuffer_object calls
 * colour-renderable: GL 1.1's RGB and RGBA names, 3 and 4, and the packed
 * 16-bit formats this driver accepts as an internalformat. */
static int tex_InternalFormatRenderable(GLint internalformat)
{
	switch (internalformat)
	{
		case 3: case 4: case GL_RGB: case GL_RGBA:
		case 0x2A10:                                       /* GL_R3_G3_B2 */
		case 0x804F: case 0x8050: case 0x8051: case 0x8052: case 0x8053:
		case 0x8054: case 0x8055: case 0x8056: case 0x8057: case 0x8058:
		case 0x8059: case 0x805A: case 0x805B:             /* GL_RGB4 .. GL_RGBA16 */
		case MGL_UNSIGNED_SHORT_5_6_5:
		case MGL_UNSIGNED_SHORT_4_4_4_4:
			return 1;
	}
	return 0;
}

/* Source formats whose conversion can produce alpha below 255 -- the only
 * ones an RGB internalformat has anything to strip from. */
static int tex_SrcCarriesAlpha(int srcfmt)
{
	switch (srcfmt)
	{
		case V3D_SRCFMT_RGB8:
		case V3D_SRCFMT_BGR8:
		case V3D_SRCFMT_RGB565:
		case V3D_SRCFMT_L8:
			return 0;
	}
	return 1;
}

/* Converts `width`x`height` pixels of `srcfmt` data into a freshly
 * tex_Alloc'd RGBA8 scratch buffer (caller must tex_Free it), honoring
 * GL_UNPACK_ROW_LENGTH and GL_UNPACK_ALIGNMENT for the SOURCE row stride.
 * Row padding is computed as a straightforward "row bytes rounded up to
 * UnpackAlign" -- NOT the original's `CORRECT_ALIGN` macro, which tested
 * the ACCUMULATED POINTER's absolute address modulo `PackAlign` (the
 * wrong field for an unpack operation, and only "worked" because it
 * implicitly assumed the source buffer's base address was itself aligned
 * to the same boundary). */
/*
 * Is the unpack state asking for exactly "the caller's buffer, tightly packed,
 * starting at pixel zero"?
 *
 * Both RGBA8 fast paths below hand `pixels` straight to the backend with a
 * hardcoded width*4 stride, skipping tex_ConvertToRGBA8 entirely -- and with
 * it every unpack parameter, so they are only correct for such a buffer. The
 * fast path therefore stays for the common case of a tightly packed upload;
 * anything else goes the long way round.
 */
static int tex_UnpackIsTrivial(GLcontext context, int width)
{
	int rowLen = (context->CurUnpackRowLength > 0) ? context->CurUnpackRowLength : width;
	int rowBytes = rowLen * 4;                       /* the fast path is RGBA8 only */
	int align = context->UnpackAlign;

	if (context->CurUnpackSkipPixels != 0 || context->CurUnpackSkipRows != 0)
		return 0;

	if (align > 1 && (rowBytes % align))
		rowBytes += align - (rowBytes % align);

	return (rowBytes == width * 4);
}

static void *tex_ConvertToRGBA8(GLcontext context, const GLubyte *pixels, int width, int height, int srcfmt, int no_alpha)
{
	int bpp = tex_SrcBytesPerPixel(srcfmt);
	int rowLen = (context->CurUnpackRowLength > 0) ? context->CurUnpackRowLength : width;
	int srcRowBytes = rowLen * bpp;
	int align = context->UnpackAlign;
	int skipPixels = context->CurUnpackSkipPixels;
	int skipRows   = context->CurUnpackSkipRows;
	/* Strip alpha only where there is any to strip -- see
	 * tex_InternalFormatNoAlpha. */
	int opaque = (no_alpha == V3D_TEXBASE_NOALPHA && tex_SrcCarriesAlpha(srcfmt)) ? 1 : 0;
	v3d_u32 *scratch;
	const GLubyte *src;
	int y;

	if (align > 1 && (srcRowBytes % align))
		srcRowBytes += align - (srcRowBytes % align);

	/* Paletted sources are expanded here rather than in the backend row
	 * converter, which has no access to the palette and no business knowing
	 * about one. Build the lookup first so a missing palette fails before
	 * any allocation. */
	if (srcfmt == TEX_SRCFMT_COLOR_INDEX8 && tex_BuildPaletteLUT(context, opaque) < 0)
	{
		/* GL_COLOR_INDEX upload with no glColorTable ever supplied. GL
		 * leaves this undefined; refusing is better than expanding through
		 * a malloc'd-but-never-written palette buffer, which would upload
		 * heap garbage as texture content -- the exact failure mode the
		 * srcfmt<0 bail-outs exist to stop. */
		GLFlagError(context, 1, GL_INVALID_OPERATION);
		return NULL;
	}

	scratch = (v3d_u32 *)tex_Alloc((ULONG)(width * height * 4));
	if (!scratch) return NULL;

	/* GL_UNPACK_SKIP_ROWS / GL_UNPACK_SKIP_PIXELS select the window of the
	 * caller's buffer to upload.
	 *
	 * GL addresses the first element as
	 *     p + rowBytes * SKIP_ROWS + bpp * SKIP_PIXELS
	 * with rowBytes the padded stride already computed above, which is why
	 * this offset is applied after the alignment padding rather than before.
	 * Negative values cannot arrive: glPixelStorei rejects them, so this can
	 * only ever move the pointer forward. */
	src = pixels + (skipRows * srcRowBytes) + (skipPixels * bpp);
	for (y = 0; y < height; y++)
	{
		if (srcfmt == TEX_SRCFMT_COLOR_INDEX8)
		{
			v3d_u32 *d = scratch + (y * width);
			const GLubyte *s = src;
			int n = width;

			/* One indexed load and one store per texel: every colour
			 * conversion already happened, once per palette entry, in
			 * tex_BuildPaletteLUT. */
			while (n--)
				*d++ = g_tex_palette_lut[*s++];
		}
		else
		{
			v3d_texture_convert_row(scratch + (y * width), src, (v3d_u32)width, (v3d_u8)srcfmt);

			/* RGB internalformat: set alpha to 255 while the row is still
			 * hot. The scratch words' bytes in memory are R,G,B,A (see
			 * tex_BuildPaletteLUT's derivation from convert_row's RGBA8
			 * case), so on this big-endian host A is the low byte of each
			 * word and OR-ing 0xFF sets it without touching R, G or B. The
			 * paletted branch above already got its alpha from the LUT. */
			if (opaque)
			{
				v3d_u32 *d = scratch + (y * width);
				int n = width;

				while (n--)
					*d++ |= 0x000000ffUL;
			}
		}

		/* INTENSITY and LUMINANCE take I or L from the source's red (GL 1.1
		 * table 3.15), the high byte of each word here. ALPHA keeps A with R,
		 * G and B white, as the A8 expansion stores them. After both
		 * branches, so a paletted source is stored the same way. */
		if (no_alpha >= V3D_TEXBASE_INTENSITY)
		{
			v3d_u32 *d = scratch + (y * width);
			int n = width;

			switch (no_alpha)
			{
				case V3D_TEXBASE_INTENSITY:
					for (; n--; d++) *d = (*d >> 24) * 0x01010101UL;
					break;
				case V3D_TEXBASE_ALPHA:
					for (; n--; d++) *d |= 0xffffff00UL;
					break;
				case V3D_TEXBASE_LUMINANCE:
					for (; n--; d++) *d = ((*d >> 24) * 0x01010100UL) | 0xffUL;
					break;
				case V3D_TEXBASE_LUMINANCE_ALPHA:
					for (; n--; d++) *d = ((*d >> 24) * 0x01010100UL) | (*d & 0xffUL);
					break;
			}
		}
		src += srcRowBytes;
	}

	return scratch;
}

/*
 * MID-FRAME TEXTURE REUSE HAZARD.
 *
 * THE HAZARD. This is a tile renderer. A draw call is BINNED carrying the
 * texture's address, and the texels are not read until the pass actually
 * renders, at present time. So overwriting a texture between two draws of the
 * same pass retroactively changes what the EARLIER draw samples:
 *
 *     bind T; TexSubImage(A); draw left;  TexSubImage(B); draw right; present
 *
 * renders B on BOTH sides.
 *
 * A glFinish issued by the application (GLFinish, vertexbuffer_min.c) is no
 * substitute for this check: an application may use no barrier at all and must
 * still come out right.
 *
 * THE RENAME. Give the texture a fresh allocation and park the old one before the
 * new texels land, so the already-binned draws still sample the OLD contents
 * (see the rename below). If that fails, split the render pass instead, which
 * renders those draws before the overwrite. The split machinery is
 * load-bearing for two other features -- a mid-frame glClear and glReadPixels
 * (MGLReadbackBegin, context.c) both do exactly this. It finalizes the
 * in-progress pass into scratch_color_mem and composites it back on the next
 * pass's tile load, so nothing is lost and the screen never flickers.
 *
 * THE STAMP, and why it exists at all. Acting on EVERY
 * mid-frame upload would punish an application that uploads lightmaps
 * mid-frame, every frame. This therefore fires only when the texture about to
 * be modified was ALREADY DRAWN in the current bin generation: an upload that
 * precedes every draw of that texture in the frame never trips it, while
 * overwriting one already drawn does.
 * A texture uploaded with unit 1 active resolves through VirtualBinding
 * -- the callers already do that, and the stamp in draw.c covers both units,
 * so the two halves agree.
 *
 * CALLED BEFORE ANY ALLOCATION OR UPLOAD WORK, which matters for more than
 * tidiness: glTexImage2D at a NEW SIZE frees the old block outright
 * (`v3d_texture_free` before `v3d_texture_alloc`), and the mip-chain promotion
 * moves level 0 into a fresh allocation and parks the old block -- freeing it
 * outright if the park list is full. Either way a binned draw can be left
 * pointing at memory already returned to the system pool -- the freed-memory
 * variant of the same bug, and worse than reading stale texels. The new-size
 * path also runs v3d_texture_alloc's memset, which would WIPE the stamp before
 * it could be read. Checking first covers all three.
 *
 * The copy entry points need no call of their own: tex_UploadCopiedRect
 * deliberately re-enters the public GLTexImage2D/GLTexSubImage2D, so they
 * inherit this.
 */
static void tex_SyncRename(GLcontext context, V3DTexture *tex, int copy_old)
{
	V3DContext *backend = &context->backend;
	extern void gl_FrameBegin(GLcontext context);              /* context.c */
	extern void gl_InvalidateTexStateCache(V3DTexture *tex);   /* draw.c */
	extern int g_mglv3d_frame_number;                          /* draw.c */

	if (tex == NULL || tex->last_draw_frame == 0)
		return;

	/* draw_state_configured is this codebase's only "the current pass already
	 * holds geometry" proxy (set by gl_EnsureDrawState on a pass's first draw,
	 * reset by gl_FrameBegin) -- the same guard GLClear uses, and for the same
	 * reason: gl_FramePresent has no empty-bin test of its own, so a split with
	 * nothing binned still runs a full-screen store and reload through the GPU
	 * for no benefit. frame_active is checked because force_new_pass is cleared
	 * ONLY inside gl_FrameBegin's frame_active branch: setting it with no frame
	 * open would not split, and would leave the flag armed to fire a spurious
	 * split at the next draw. */
	if (!backend->frame_active || !backend->draw_state_configured)
		return;

	if (tex->last_draw_frame != (v3d_u32)g_mglv3d_frame_number)
		return;

	/* RENAME, not a pass split. Give the texture a fresh allocation and park
	 * the old one: the draws already binned keep naming the old address, which
	 * stays valid because nothing frees it until the GPU has finished with
	 * that command list.
	 *
	 * copy_old is 1 from tex_SyncBeforeModify, which runs BEFORE its callers'
	 * argument checks: a call that goes on to fail validation must not leave a
	 * texture pointing at fresh, unwritten memory. tex_PalExpand passes 0 when
	 * the write that follows covers the whole texture and cannot fail. */
	if (v3d_texture_rename(&context->device, tex, copy_old) == 0)
	{
		/* MANDATORY, and the rename is silently undone without it -- draw.c
		 * caches the emitted shader-state record on the V3DTexture POINTER,
		 * which the rename keeps. See gl_InvalidateTexStateCache's own
		 * comment. */
		gl_InvalidateTexStateCache(tex);
		return;
	}

	/* FALLBACK: out of memory, or the park list is full. Split the pass --
	 * slow (a full-screen store and reload plus two blocking GPU waits) but
	 * correct, and it renders the binned draws so the texels can then be
	 * overwritten in place. Reaching here at all means the machine is under
	 * real memory pressure, where being slow beats being wrong. */
	backend->force_new_pass = TRUE;
	gl_FrameBegin(context);
	tex->last_draw_frame = 0;
}

static void tex_SyncBeforeModify(GLcontext context, V3DTexture *tex)
{
	tex_SyncRename(context, tex, 1);
}

/* glDrawPixels' own texture, about to get a w x h tile: when that is its
 * size and level 0 is all it holds, the upload overwrites every byte, so a
 * rename copies nothing. A failed upload draws nothing either. */
void tex_SyncForOverwrite(GLcontext context, V3DTexture *tex, GLint w, GLint h)
{
	if (tex != NULL && tex->width == (v3d_u16)w && tex->height == (v3d_u16)h && !tex->cube &&
	    !tex->dim3 && !tex->block_bytes && tex->num_levels == 1 &&
	    tex->levels[0].padded_w == tex->width && tex->levels[0].padded_h == tex->height)
		tex_SyncRename(context, tex, 0);
}

/*
 * GL 1.1's OTHER COMPONENT TYPES (3.6.4, table 3.5): GL_FLOAT, GL_BYTE,
 * GL_SHORT, GL_INT and the unsigned 16/32-bit ones. The upload paths read
 * bytes only, so these are converted here to the bytes the byte path
 * expects -- GL's own conversion: floats clamped to [0,1], unsigned
 * c/(2^b-1), signed (2c+1)/(2^b-1) clamped at 0 -- honouring the unpack state
 * (row length, skips, and the alignment GL applies only to elements smaller
 * than it), and the result is uploaded with a tight unpack state.
 */
static int tex_IsWideType(GLenum type)
{
	return (type == GL_FLOAT || type == GL_BYTE || type == GL_SHORT || type == GL_INT
	     || type == GL_UNSIGNED_SHORT || type == GL_UNSIGNED_INT) ? 1 : 0;
}

static int tex_WideTypeSize(GLenum type)
{
	if (type == GL_BYTE)
		return 1;
	if (type == GL_SHORT || type == GL_UNSIGNED_SHORT)
		return 2;
	return 4;
}

/* Components per pixel of the formats the byte path takes, 0 for any other. */
static int tex_FormatComponents(GLenum format)
{
	switch (format)
	{
		case GL_RGBA: case 4:            return 4;
		case GL_RGB:  case 3:            return 3;
		case GL_BGRA:                    return 4;   /* converted as RGBA, then */
		case GL_BGR:                     return 3;   /* uploaded as BGRA/BGR bytes */
		case GL_LUMINANCE_ALPHA: case 2: return 2;
		case GL_LUMINANCE: case 1:       return 1;
		case GL_ALPHA:                   return 1;
	}
	return 0;
}

/* 0 when glTexImage2D/glTexSubImage2D can take this type with this format,
 * else the GL error: GL_INVALID_ENUM for a type it does not know, and
 * GL_INVALID_OPERATION for a packed 8-8-8-8 type with a format other than
 * GL_RGBA or GL_BGRA (GL 1.2 3.6.4). Ahead of everything else, because
 * tex_GLFormatToSrcFmt maps GL_RGBA and GL_RGB without looking at the type:
 * any other type would be uploaded as though it were bytes (the wide types
 * are converted to bytes first). The packed 16-bit formats may arrive in
 * `format` instead, which tex_GLFormatToSrcFmt accepts either way. */
static GLenum tex_TypeError(GLenum format, GLenum type)
{
	if (type == GL_UNSIGNED_INT_8_8_8_8 || type == GL_UNSIGNED_INT_8_8_8_8_REV)
		return (format == GL_RGBA || format == GL_BGRA) ? 0 : GL_INVALID_OPERATION;
	if (type == GL_UNSIGNED_BYTE || type == MGL_UNSIGNED_SHORT_5_6_5 || type == MGL_UNSIGNED_SHORT_4_4_4_4)
		return 0;
	if (tex_IsWideType(type) && tex_FormatComponents(format) != 0)
		return 0;
	return GL_INVALID_ENUM;
}

/* The client bytes of one pixel of format/type as glTexImage2D reads them,
 * and its element size in *elem (the unit GL's row alignment applies to);
 * 0, with the GL error in *err, for a pair glTexImage2D refuses. For
 * glDrawPixels (others.c) and its display-list copy (dlist.c). */
int tex_PixelBytes(GLenum format, GLenum type, int *elem, GLenum *err)
{
	int srcfmt;

	*err = tex_TypeError(format, type);
	if (*err != 0)
		return 0;
	if (tex_IsWideType(type))
	{
		*elem = tex_WideTypeSize(type);
		return tex_FormatComponents(format) * *elem;
	}
	srcfmt = tex_GLFormatToSrcFmt(format, type);
	if (srcfmt < 0)
	{
		*err = GL_INVALID_ENUM;
		return 0;
	}
	if (type == GL_UNSIGNED_INT_8_8_8_8 || type == GL_UNSIGNED_INT_8_8_8_8_REV)
		*elem = 4;
	else if (type == MGL_UNSIGNED_SHORT_5_6_5 || type == MGL_UNSIGNED_SHORT_4_4_4_4 ||
	         format == MGL_UNSIGNED_SHORT_5_6_5 || format == MGL_UNSIGNED_SHORT_4_4_4_4)
		*elem = 2;
	else
		*elem = 1;
	return tex_SrcBytesPerPixel(srcfmt);
}

/* GL_UNPACK_SWAP_BYTES reverses a packed GLuint's four bytes as one element
 * (GL 1.2 3.6.4), which reads it as the other packed 8-8-8-8 type. */
static GLenum tex_UnpackType(GLcontext context, GLenum type)
{
	if (context->UnpackSwapBytes)
	{
		if (type == GL_UNSIGNED_INT_8_8_8_8)
			return GL_UNSIGNED_INT_8_8_8_8_REV;
		if (type == GL_UNSIGNED_INT_8_8_8_8_REV)
			return GL_UNSIGNED_INT_8_8_8_8;
	}
	return type;
}

static GLubyte tex_WideToByte(const GLubyte *p, GLenum type, GLboolean swap)
{
	GLfloat f;
	union { GLubyte b[4]; GLuint u; } e;   /* the union aligns it */

	/* GL_UNPACK_SWAP_BYTES: the element's bytes in reverse -- little-endian
	 * data read on this big-endian host. A one-byte element has no order. */
	if (swap && type != GL_BYTE)
	{
		int n = tex_WideTypeSize(type), i;

		for (i = 0; i < n; i++)
			e.b[i] = p[n - 1 - i];
		p = e.b;
	}

	switch (type)
	{
		case GL_FLOAT:          f = *(const GLfloat *)p;                                      break;
		case GL_BYTE:           f = (2.0f * (GLfloat)*(const GLbyte *)p + 1.0f) / 255.0f;      break;
		case GL_SHORT:          f = (2.0f * (GLfloat)*(const GLshort *)p + 1.0f) / 65535.0f;   break;
		case GL_INT:            f = (GLfloat)((2.0 * (double)*(const GLint *)p + 1.0) / 4294967295.0); break;
		case GL_UNSIGNED_SHORT: f = (GLfloat)*(const GLushort *)p / 65535.0f;                  break;
		default:                f = (GLfloat)((double)*(const GLuint *)p / 4294967295.0);      break;
	}
	return tex_UnitToByte(f);
}

/* The client's texels as tightly packed bytes (tex_Alloc'd), or NULL. */
static GLubyte *tex_WideToBytes(GLcontext context, const GLvoid *pixels, int width, int height,
                                GLenum format, GLenum type)
{
	int     n     = tex_FormatComponents(format);
	int     sz    = tex_WideTypeSize(type);
	int     rowLen = (context->CurUnpackRowLength > 0) ? context->CurUnpackRowLength : width;
	int     align = context->UnpackAlign;
	ULONG   rowBytes = (ULONG)rowLen * (ULONG)n * (ULONG)sz;
	GLubyte *out, *d;
	const GLubyte *src;
	int     x, y;

	if (sz < align && (rowBytes % (ULONG)align))
		rowBytes += (ULONG)align - (rowBytes % (ULONG)align);

	out = (GLubyte *)tex_Alloc((ULONG)(width * height * n));
	if (!out)
		return NULL;

	src = (const GLubyte *)pixels + (ULONG)context->CurUnpackSkipRows * rowBytes
	                              + (ULONG)context->CurUnpackSkipPixels * (ULONG)(n * sz);
	d = out;
	for (y = 0; y < height; y++)
	{
		const GLubyte *sp = src + (ULONG)y * rowBytes;

		for (x = 0; x < width * n; x++)
		{
			*d++ = tex_WideToByte(sp, type, context->UnpackSwapBytes);
			sp += sz;
		}
	}
	return out;
}

typedef struct { GLint rowlen, skippix, skiprows, align; } tex_UnpackSave;

static void tex_TightUnpack(GLcontext context, tex_UnpackSave *sv)
{
	sv->rowlen   = context->CurUnpackRowLength;
	sv->skippix  = context->CurUnpackSkipPixels;
	sv->skiprows = context->CurUnpackSkipRows;
	sv->align    = context->UnpackAlign;
	context->CurUnpackRowLength  = 0;
	context->CurUnpackSkipPixels = 0;
	context->CurUnpackSkipRows   = 0;
	context->UnpackAlign         = 1;
}

static void tex_RestoreUnpack(GLcontext context, const tex_UnpackSave *sv)
{
	context->CurUnpackRowLength  = sv->rowlen;
	context->CurUnpackSkipPixels = sv->skippix;
	context->CurUnpackSkipRows   = sv->skiprows;
	context->UnpackAlign         = sv->align;
}

/* A cube map face's target as its index (GL's order, +X -X +Y -Y +Z -Z), or
 * -1 for any other target. */
static int tex_CubeFace(GLenum target)
{
	if (target >= GL_TEXTURE_CUBE_MAP_POSITIVE_X && target <= GL_TEXTURE_CUBE_MAP_NEGATIVE_Z)
		return (int)(target - GL_TEXTURE_CUBE_MAP_POSITIVE_X);
	return -1;
}

/* One level's texels into a 2D texture (face -1) or a cube map's face. */
static void tex_UploadLevel(GLcontext context, V3DTexture *tex, int face, GLint level,
                            const void *src, v3d_u32 stride)
{
	if (face < 0)
		v3d_texture_upload_rgba8_level(&context->device, tex, (v3d_u8)level, src, stride);
	else
		v3d_texture_upload_rgba8_face(&context->device, tex, (v3d_u8)face, (v3d_u8)level, src, stride);
}

/*
 * PER-TEXTURE PALETTES (GL_EXT_paletted_texture) UNDER THE SHARED ONE
 * (GL_EXT_shared_texture_palette). glColorTable(GL_TEXTURE_2D) with a texture
 * bound gives that texture its own palette; GL_COLOR_TABLE and
 * GL_SHARED_TEXTURE_PALETTE_EXT set the shared one, context->PaletteData. A
 * texture shows its own palette, or the shared one while
 * GL_SHARED_TEXTURE_PALETTE_EXT is enabled or when it has none of its own.
 *
 * The indices are expanded to RGBA8 at upload, so level 0's index image is
 * kept and expanded again whenever the palette in effect changes
 * (tex_PalExpand). A higher level keeps the palette it was uploaded with.
 */
typedef struct {
	GLubyte *own;        /* 256 entries R,G,B,A as GLColorTable stores them; NULL: none */
	GLint    own_size;
	GLenum   own_format;
	GLubyte *index;      /* level 0's indices, w x h, tightly packed; NULL: none */
	GLint    w, h;
	GLint    next, prev; /* the slots with indices, in a list headed by slot 0 */
} tex_PalSlot;

/* Slot 0 heads the list of slots holding indices (name 0 has no slot), so a
 * palette change visits those and not every texture name. */
static void tex_PalLink(tex_PalSlot *t, GLint name)
{
	t[name].prev = t[0].prev;
	t[name].next = 0;
	t[t[0].prev].next = name;
	t[0].prev = name;
}

static void tex_PalUnlink(tex_PalSlot *t, GLint name)
{
	t[t[name].prev].next = t[name].next;
	t[t[name].next].prev = t[name].prev;
	t[name].next = t[name].prev = 0;
}

/* Texture `name`'s slot, NULL for name 0 or none; `create` makes the table. */
static tex_PalSlot *tex_PalGet(GLcontext context, GLint name, int create)
{
	tex_PalSlot *t = (tex_PalSlot *)context->TexPalettes;

	if (name <= 0 || name > context->textureObjectCount)
		return NULL;
	if (t == NULL)
	{
		if (!create)
			return NULL;
		t = (tex_PalSlot *)calloc((size_t)context->textureObjectCount + 1, sizeof(tex_PalSlot));
		if (t == NULL)
			return NULL;
		context->TexPalettes = t;
	}
	return &t[name];
}

static void tex_PalDropIndex(GLcontext context, GLint name)
{
	tex_PalSlot *s = tex_PalGet(context, name, 0);

	if (s == NULL)
		return;
	if (s->index != NULL)
		tex_PalUnlink((tex_PalSlot *)context->TexPalettes, name);
	free(s->index);
	s->index = NULL;
	s->w = s->h = 0;
}

/* glDeleteTextures: the name's palette and indices go with it. */
static void tex_PalForget(GLcontext context, GLint name)
{
	tex_PalSlot *s = tex_PalGet(context, name, 0);

	if (s == NULL)
		return;
	free(s->own);
	s->own = NULL;
	s->own_size = 0;
	tex_PalDropIndex(context, name);
}

/* The context's end (tex_FreeTextures). */
static void tex_PalFreeAll(GLcontext context)
{
	GLint i;

	if (context->TexPalettes == NULL)
		return;
	for (i = 1; i <= context->textureObjectCount; i++)
		tex_PalForget(context, i);
	free(context->TexPalettes);
	context->TexPalettes = NULL;
}

static int tex_PalOwnInEffect(GLcontext context, const tex_PalSlot *s)
{
	return (s != NULL && s->own != NULL && !context->SharedTexturePalette_State) ? 1 : 0;
}

/* Which palette texture `name`'s next expansion reads (tex_BuildPaletteLUT).
 * Name 0 (or any texture without its own in effect) reads the shared one. */
static void tex_PalSelect(GLcontext context, GLint name)
{
	tex_PalSlot *s = tex_PalGet(context, name, 0);

	s_upload_pal      = tex_PalOwnInEffect(context, s) ? s->own : NULL;
	s_upload_pal_size = s_upload_pal ? s->own_size : 0;
}

/* Keeps a level 0 upload's indices, read with the unpack state
 * tex_ConvertToRGBA8 reads them with (one byte a pixel). */
static void tex_PalKeep(GLcontext context, GLint name, const GLubyte *pixels, int width, int height)
{
	tex_PalSlot *s = tex_PalGet(context, name, 1);
	int rowBytes = (context->CurUnpackRowLength > 0) ? context->CurUnpackRowLength : width;
	int align = context->UnpackAlign;
	const GLubyte *src;
	int y;

	if (s == NULL)
		return;
	tex_PalDropIndex(context, name);
	if (align > 1 && (rowBytes % align))
		rowBytes += align - (rowBytes % align);
	s->index = (GLubyte *)malloc((size_t)width * (size_t)height);
	if (s->index == NULL)
		return;
	src = pixels + context->CurUnpackSkipRows * rowBytes + context->CurUnpackSkipPixels;
	for (y = 0; y < height; y++)
		memcpy(s->index + (size_t)y * (size_t)width, src + y * rowBytes, (size_t)width);
	s->w = width;
	s->h = height;
	tex_PalLink((tex_PalSlot *)context->TexPalettes, name);
}

/* A level 0 sub-image: into the kept indices, or, from anything but indices,
 * the kept image no longer describes the texels and is dropped. */
static void tex_PalKeepSub(GLcontext context, GLint name, const GLubyte *pixels, int is_index,
                           int x, int y0, int width, int height)
{
	tex_PalSlot *s = tex_PalGet(context, name, 0);
	int rowBytes = (context->CurUnpackRowLength > 0) ? context->CurUnpackRowLength : width;
	int align = context->UnpackAlign;
	const GLubyte *src;
	int y;

	if (s == NULL || s->index == NULL)
		return;
	if (!is_index || x < 0 || y0 < 0 || x + width > s->w || y0 + height > s->h)
	{
		tex_PalDropIndex(context, name);
		return;
	}
	if (align > 1 && (rowBytes % align))
		rowBytes += align - (rowBytes % align);
	src = pixels + context->CurUnpackSkipRows * rowBytes + context->CurUnpackSkipPixels;
	for (y = 0; y < height; y++)
		memcpy(s->index + (size_t)(y0 + y) * (size_t)s->w + x, src + y * rowBytes, (size_t)width);
}

/* Texture `name`'s level 0 again, through the palette in effect now, from
 * the kept indices straight into the tiled block. Renamed first when a draw
 * binned this frame names its texels, so that draw keeps the colours it was
 * drawn with; the rename copies nothing when level 0 is the whole texture.
 * Nothing when there is no palette to read: no error may come of a palette
 * change. */
static void tex_PalExpand(GLcontext context, GLint name)
{
	tex_PalSlot *s = tex_PalGet(context, name, 0);
	V3DTexture *tex = s ? context->textureObjects[name] : NULL;
	int built;

	if (tex == NULL || s->index == NULL || tex->cube || tex->dim3 || tex->block_bytes ||
	    tex->width != (v3d_u16)s->w || tex->height != (v3d_u16)s->h)
		return;
	if (!tex_PalOwnInEffect(context, s) && (context->PaletteData == NULL || context->PaletteSize <= 0))
		return;

	tex_PalSelect(context, name);
	built = tex_BuildPaletteLUT(context, (tex->no_alpha == V3D_TEXBASE_NOALPHA &&
	                                     tex_SrcCarriesAlpha(TEX_SRCFMT_COLOR_INDEX8)) ? 1 : 0);
	s_upload_pal = NULL;
	if (built < 0)
		return;
	tex_SyncRename(context, tex, !(tex->num_levels == 1 && tex->levels[0].padded_w == tex->width &&
	                               tex->levels[0].padded_h == tex->height));
	v3d_texture_upload_lut8_level(&context->device, tex, 0, s->index, (v3d_u32)s->w, g_tex_palette_lut);
}

/* Every texture whose palette in effect is the shared one: after it changed. */
static void tex_PalExpandShared(GLcontext context)
{
	tex_PalSlot *t = (tex_PalSlot *)context->TexPalettes;
	GLint i;

	if (t == NULL)
		return;
	for (i = t[0].next; i != 0; i = t[i].next)
		if (!tex_PalOwnInEffect(context, &t[i]))
			tex_PalExpand(context, i);
}

/* GL_SHARED_TEXTURE_PALETTE_EXT switched (context.c): every texture with a
 * palette of its own changes between that and the shared one. */
void tex_PalSharedChanged(GLcontext context)
{
	tex_PalSlot *t = (tex_PalSlot *)context->TexPalettes;
	GLint i;

	if (t == NULL)
		return;
	for (i = t[0].next; i != 0; i = t[i].next)
		if (t[i].own != NULL)
			tex_PalExpand(context, i);
}

/*
 * A CUBE MAP'S FACE comes through here too, with its face target:
 * the texture is the one bound to the active unit's cube map binding, every
 * face square and of one size -- the first face's level 0 allocates all six
 * (v3d_texture_alloc_cube), one of another size allocates them again, at the
 * new size (GL calls a cube map with faces of two sizes incomplete; the faces
 * specified before are then undefined until respecified) -- and each level
 * lands in its face (v3d_texture_upload_rgba8_face). A level above 0 promotes
 * all six faces to a mip chain at once (v3d_texture_alloc_mipchain).
 */
void GLTexImage2DNoMIP(GLcontext context, GLenum gltarget, GLint level, GLint internalformat, GLsizei width, GLsizei height, GLint border, GLenum format, GLenum type, const GLvoid *pixels)
{
	int current;
	int srcfmt;
	void *rgba8;
	V3DTexture *tex;
	GLboolean was_new;
	/* GL-level sampler state, carried across v3d_texture_alloc (see below). */
	v3d_u8 save_min, save_mag, save_mipnear, save_wraps, save_wrapt, save_env;
	v3d_u8 save_base, save_maxlevel, save_wrapr;
	signed char save_minlod, save_maxlod;
	v3d_u8 save_border[4], save_aniso, save_clampgl;
	int face = tex_CubeFace(gltarget);

	current = (face >= 0) ? context->TexUnit[context->ActiveTexture].CubeBinding
	                      : *tex_UnitBinding(context, (int)context->ActiveTexture);

	/* Both refused before anything is touched (tex_TypeError). */
	{
		GLenum err = tex_TypeError(format, type);

		if (err != 0)
		{
			GLFlagError(context, 1, err);
			return;
		}
	}
	type = tex_UnpackType(context, type);
	if (gltarget != GL_TEXTURE_2D && face < 0) { GLFlagError(context, 1, GL_INVALID_ENUM); return; }

	/* GL 1.1 3.8.1 errors: a negative level, a size outside
	 * 0..MGL_MAX_TEXTURE_SIZE, or a border this driver cannot honour. Size
	 * matters most -- width and height are cast to v3d_u16 below, so an
	 * oversized or negative one wraps and the upload goes ahead against the
	 * wrong dimensions, or leaves the name with no object and no error. */
	if (level < 0 || border != 0 ||
	    width  < 0 || width  > MGL_MAX_TEXTURE_SIZE ||
	    height < 0 || height > MGL_MAX_TEXTURE_SIZE)
	{
		GLFlagError(context, 1, GL_INVALID_VALUE);
		return;
	}
	/* A cube map's faces are square (GL 1.3 3.8.1: GL_INVALID_VALUE); and
	 * name 0, the default cube map, is not here to take one. */
	if (face >= 0 && width != height)
	{
		GLFlagError(context, 1, GL_INVALID_VALUE);
		return;
	}
	if (face >= 0 && current == 0)
	{
		GLFlagError(context, 1, GL_INVALID_OPERATION);
		return;
	}
	/* The object must be of the target's kind: a face only into a cube map,
	 * GL_TEXTURE_2D only into a 2D texture. They can disagree: an allocation
	 * that fails frees the object and leaves its name bound, and a bind on
	 * the other target then makes one of that kind under the name. */
	if (context->textureObjects[current] != NULL &&
	    (context->textureObjects[current]->cube ? (face < 0) : (face >= 0)))
	{
		GLFlagError(context, 1, GL_INVALID_OPERATION);
		return;
	}
	/* Never into a 3D texture; and a compressed texture's levels above 0
	 * are glCompressedTexImage2D's -- level 0 here makes it RGBA8 again. */
	if (context->textureObjects[current] != NULL &&
	    (context->textureObjects[current]->dim3 ||
	     (level > 0 && context->textureObjects[current]->block_bytes)))
	{
		GLFlagError(context, 1, GL_INVALID_OPERATION);
		return;
	}

	/* Float, short, int ... texels: converted to bytes and uploaded through
	 * the byte path below (tex_WideToBytes). NULL pixels need no conversion
	 * and allocate as bytes would. */
	if (tex_IsWideType(type))
	{
		GLubyte *bytes;
		tex_UnpackSave sv;

		if (pixels == NULL)
		{
			GLTexImage2DNoMIP(context, gltarget, level, internalformat, width, height, border,
			                  format, GL_UNSIGNED_BYTE, NULL);
			return;
		}
		bytes = tex_WideToBytes(context, pixels, width, height, format, type);
		if (bytes == NULL)
		{
			GLFlagError(context, 1, GL_OUT_OF_MEMORY);
			return;
		}
		tex_TightUnpack(context, &sv);
		GLTexImage2DNoMIP(context, gltarget, level, internalformat, width, height, border,
		                  format, GL_UNSIGNED_BYTE, bytes);
		tex_RestoreUnpack(context, &sv);
		tex_Free(bytes);
		return;
	}

	/* Before anything allocates, frees or writes texels -- see
	 * tex_SyncBeforeModify. Covers all three of this function's destructive
	 * paths: the same-size level-0 re-upload (in place), the different-size
	 * branch (frees the old block), and the mip-chain promotion (reallocates).
	 * Both branches below re-resolve the same object from `current`. */
	/* An open framebuffer job drawing into it renders first, so the reuse
	 * check below sees that job's bin generation as finished. */
	fbo_TextureChanging(context, context->textureObjects[current]);
	tex_SyncBeforeModify(context, context->textureObjects[current]);

	if (type == MGL_UNSIGNED_SHORT_5_6_5 || type == MGL_UNSIGNED_SHORT_4_4_4_4)
	    format = type;

	/* MIP LEVELS.
	 *
	 * A level > 0 upload requires the texture to exist already. GL requires
	 * level 0 to define the texture, so a conforming chain defines it first;
	 * rejecting the out-of-order case is better than guessing a base size
	 * from level 3.
	 *
	 * The dimensions are checked rather than trusted. GL fixes level N's size
	 * at width>>N by height>>N, and an application that disagrees would
	 * otherwise have its data tiled against the wrong padding -- silent
	 * corruption rather than an error. */
	if (level != 0)
	{
		V3DTexture* mip = context->textureObjects[current];
		v3d_u32 want_w, want_h;
		v3d_u8 chain_levels;

		GLFlagError(context, mip == NULL, GL_INVALID_OPERATION);
		if (mip == NULL) return;

		want_w = (v3d_u32)mip->width  >> level; if (!want_w) want_w = 1;
		want_h = (v3d_u32)mip->height >> level; if (!want_h) want_h = 1;

		GLFlagError(context, (v3d_u32)width != want_w || (v3d_u32)height != want_h,
		            GL_INVALID_VALUE);
		if ((v3d_u32)width != want_w || (v3d_u32)height != want_h) return;

		/* Promote on first use. The whole chain is allocated at once so the
		 * layout is decided a single time and never has to move again --
		 * levels above what has been uploaded stay unreadable because
		 * max_level tracks uploads, not allocation. */
		chain_levels = 1;
		{
			v3d_u32 w = mip->width, h = mip->height;
			while (w > 1 || h > 1) { w >>= 1; if (!w) w = 1; h >>= 1; if (!h) h = 1; chain_levels++; }
		}
		if (mip->num_levels < chain_levels)
		{
			if (v3d_texture_alloc_mipchain(&context->device, mip, chain_levels) < 0)
				return;   /* out of memory -- stays unmipped and usable */
		}

		srcfmt = tex_GLFormatToSrcFmt(format, type);
		GLFlagError(context, srcfmt < 0, GL_INVALID_ENUM);
		if (srcfmt < 0) return;

		/* The level inherits the texture's no_alpha, set from level 0's
		 * internalformat: GL calls a chain with mismatched formats
		 * incomplete anyway. NULL pixels define the level without data. */
		if (pixels == NULL)
		{
			tex_UploadLevel(context, mip, face, level, NULL, 0);
		}
		else if (srcfmt == V3D_SRCFMT_RGBA8 && !mip->no_alpha
		    && tex_UnpackIsTrivial(context, width))
		{
			tex_UploadLevel(context, mip, face, level, pixels, (v3d_u32)(width * 4));
		}
		else
		{
			void *lvl;

			tex_PalSelect(context, (face >= 0) ? 0 : current);
			lvl = tex_ConvertToRGBA8(context, (const GLubyte *)pixels, width, height, srcfmt, mip->no_alpha);
			s_upload_pal = NULL;
			if (!lvl) return;
			tex_UploadLevel(context, mip, face, level, lvl, (v3d_u32)(width * 4));
			tex_Free(lvl);
		}
		return;
	}

	srcfmt = tex_GLFormatToSrcFmt(format, type);
	GLFlagError(context, srcfmt < 0, GL_INVALID_ENUM);
	/* GLFlagError records the error but does not return (gl.h) -- explicit
	 * bail-out needed here so a genuinely unsupported format can't fall through
	 * into uploading uninitialized scratch-buffer memory as texture content. */
	if (srcfmt < 0) return;

	tex = context->textureObjects[current];
	was_new = (tex == NULL) ? GL_TRUE : GL_FALSE;

	/* GL semantics require glTexImage2D to reallocate the backing store at
	 * the new size, so an existing texture name re-uploaded at a DIFFERENT
	 * size is treated the same as a brand-new name: free the old GPU
	 * allocation first (v3d_texture_alloc's own memset would otherwise leak
	 * it), then reallocate fresh at the new size. */
	/* A compressed texture is reallocated as RGBA8 at any size. */
	if (tex == NULL || (v3d_u16)width != tex->width || (v3d_u16)height != tex->height || tex->block_bytes)
	{
		if (tex == NULL)
		{
			/* Reached only when the name was never bound -- glBindTexture
			 * creates the object (GL 1.1 3.8.8), defaults and all. */
			tex = tex_NewObject(context, current);
			if (!tex) return;
			was_new = GL_TRUE;
			if (face >= 0)
				tex->cube = 1;
		}
		else
		{
			gl_InvalidateTexStateCache(tex);   /* its format may change too */
			v3d_texture_free(&context->device, tex);
		}

		/*
		 * v3d_texture_alloc OVERWRITES THE SAMPLER FIELDS -- of its own accord
		 * it sets min/mag to NEAREST and both wraps to V3D_TEXWRAP_BORDER
		 * (v3d_texture.c). Those are GL-level state here, so they are carried
		 * across the call and put back below. Losing them leaves every texture
		 * wrapping to a transparent-black border, and world geometry whose
		 * texcoords run far outside [0,1] then renders black.
		 */
		save_min     = tex->min_filter;
		save_mag     = tex->mag_filter;
		save_mipnear = tex->mip_filter_nearest;
		save_wraps   = tex->wrap_s;
		save_wrapt   = tex->wrap_t;
		save_wrapr   = tex->wrap_r;
		save_env     = tex->texenv_mode;
		save_base    = tex->base_level;
		save_maxlevel = tex->max_level_gl;
		save_minlod  = tex->min_lod;
		save_maxlod  = tex->max_lod;
		save_border[0] = tex->border_r;
		save_border[1] = tex->border_g;
		save_border[2] = tex->border_b;
		save_border[3] = tex->border_a;
		save_aniso   = tex->max_aniso;
		save_clampgl = tex->wrap_clamp_gl;

		if ((face >= 0) ? v3d_texture_alloc_cube(&context->device, tex, (v3d_u16)width) < 0
		                : v3d_texture_alloc(&context->device, tex, (v3d_u16)width, (v3d_u16)height) < 0)
		{
			/* GL 1.1 2.5: an allocation that cannot be satisfied is
			 * GL_OUT_OF_MEMORY. There is no fallback (see the slot
			 * clearing below); the D() is silent unless this file is
			 * built with -DDEBUG. */
			GLFlagError(context, 1, GL_OUT_OF_MEMORY);
			D(("[texture] v3d_texture_alloc FAILED: texnum=%ld %ldx%ld\n",
				(LONG)current, (LONG)width, (LONG)height));

			/* The same unbinding GLDeleteTextures does, and for the same
			 * reason: draw.c's state-record cache is keyed on the V3DTexture
			 * pointer and malloc can hand this address to the next texture,
			 * and bound_texture[] caches that pointer per unit. The BINDING is
			 * left alone -- the name is still bound, it just has no object. */
			gl_InvalidateTexStateCache(tex);
			if (context->backend.bound_texture[0] == tex)
				context->backend.bound_texture[0] = NULL;
			if (context->backend.bound_texture[1] == tex)
				context->backend.bound_texture[1] = NULL;

			free(tex);
			/* The slot points at the struct just freed, whichever way we got
			 * here: tex_NewObject fills it in the was_new case too, so an
			 * `if (!was_new)` guard would leave a dangling pointer. */
			context->textureObjects[current] = NULL;
			return;
		}

		/* Back to the application's state. It is set once by tex_NewObject and
		 * is the application's to change after that: a glTexParameteri between
		 * the bind and this upload must survive it, and a re-upload at a new
		 * size must not quietly reset a texture to defaults. */
		tex->min_filter         = save_min;
		tex->mag_filter         = save_mag;
		tex->mip_filter_nearest = save_mipnear;
		tex->wrap_s             = save_wraps;
		tex->wrap_t             = save_wrapt;
		tex->wrap_r             = save_wrapr;
		tex->texenv_mode        = save_env;
		tex->base_level         = save_base;
		tex->max_level_gl       = save_maxlevel;
		tex->min_lod            = save_minlod;
		tex->max_lod            = save_maxlod;
		tex->lod_key            = V3D_TEX_LOD_KEY(tex);
		tex->border_r           = save_border[0];
		tex->border_g           = save_border[1];
		tex->border_b           = save_border[2];
		tex->border_a           = save_border[3];
		tex->border_key         = V3D_TEX_BORDER_KEY(tex);
		tex->max_aniso          = save_aniso;
		tex->wrap_clamp_gl      = save_clampgl;

		context->textureObjects[current] = tex;
	}
	/* Else: re-uploading into an existing texture name at the SAME size
	 * -- no reallocation needed, tex is already correctly sized. */

	/* Level 0 defines the texture, so its internalformat decides no_alpha --
	 * on a brand-new texture, a reallocated one, and a same-size re-upload
	 * alike (the last may change internalformat without changing size).
	 * Must follow v3d_texture_alloc, whose memset clears the field. */
	tex->no_alpha = (v3d_u8)tex_InternalFormatNoAlpha(internalformat);
	tex->color_renderable = (v3d_u8)tex_InternalFormatRenderable(internalformat);
	/* And whether its texels are the white-plus-alpha of GL_ALPHA data --
	 * see V3DTexture.alpha_only. */
	tex->alpha_only = (v3d_u8)(srcfmt == V3D_SRCFMT_A8 || tex->no_alpha == V3D_TEXBASE_ALPHA);

	if (pixels == NULL)
	{
		/* No data: the storage a framebuffer object renders into. */
		tex_UploadLevel(context, tex, face, 0, NULL, 0);
	}
	else if (srcfmt == V3D_SRCFMT_RGBA8 && !tex->no_alpha
	    && tex_UnpackIsTrivial(context, width))
	{
		/* Already exactly what the backend wants -- no scratch buffer. */
		tex_UploadLevel(context, tex, face, 0, pixels, (v3d_u32)(width * 4));
	}
	else
	{
		/* Includes an RGBA8 source into an RGB internalformat: it needs its
		 * alpha set, which cannot be done in the caller's own buffer. */
		tex_PalSelect(context, (face >= 0) ? 0 : current);
		rgba8 = tex_ConvertToRGBA8(context, (const GLubyte *)pixels, width, height, srcfmt, tex->no_alpha);
		s_upload_pal = NULL;
		if (!rgba8) return;
		tex_UploadLevel(context, tex, face, 0, rgba8, (v3d_u32)(width * 4));
		tex_Free(rgba8);
	}

	/* A 2D texture's level 0 from indices is kept for the palette's sake;
	 * from anything else, or no data, any kept one is gone. */
	if (face < 0)
	{
		if (pixels != NULL && srcfmt == TEX_SRCFMT_COLOR_INDEX8)
			tex_PalKeep(context, current, (const GLubyte *)pixels, width, height);
		else
			tex_PalDropIndex(context, current);
	}

	tex->format = V3D_SRCFMT_RGBA8; /* always RGBA8 once resident, regardless of source format */

	/* A cube map: this face's level 0 is specified; the environment belongs
	 * to the unit's 2D texture's bookkeeping below, not to a face. */
	if (face >= 0)
	{
		tex->cube_faces |= (v3d_u8)(1 << face);
		return;
	}

	/* The ACTIVE unit's own cached env value, not unit 0's: tex_SetEnv writes
	 * whichever object is bound at the active unit (CurrentBinding/
	 * VirtualBinding), so feeding it unit 0's value while uploading to unit 1
	 * would stamp this texture's combine mode from the wrong unit. */
	tex_SetEnv(context, *tex_UnitEnv(context, (int)context->ActiveTexture));

	/* The bound framebuffer may draw into this texture, at its new size. */
	if (context->DrawFBO)
		fbo_SyncDrawTarget(context);
}

void GLTexImage2D(GLcontext context, GLenum gltarget, GLint level, GLint internalformat, GLsizei width, GLsizei height, GLint border, GLenum format, GLenum type, const GLvoid *pixels)
{
	/* A bare forward, with no mipmapping-allowed branch of its own:
	 * mglProhibitMipMapping(GL_FALSE) does NOT ask the driver to GENERATE a
	 * pyramid. Base MiniGL's own branch here generated nothing either: it
	 * sized one buffer for the whole chain, wrote each APP-SUPPLIED level
	 * into it at the right offset, and handed W3D_AllocTexObj a miparray[] of
	 * pointers. "Mipmapping allowed" means "assemble my levels into a real
	 * mipmapped texture object" -- which is what GLTexImage2DNoMIP does.
	 *
	 * ONE capability of base MiniGL's branch is deliberately not ported: it
	 * inferred the base size by up-scaling 2^level, so a first call at level 2
	 * could allocate the whole chain. That is not portable to the tiled layout
	 * here (the level offsets depend on the base dimensions, which a lone
	 * upper level pins only ambiguously for non-square textures -- base MiniGL's
	 * own comment admits the 8x4/4x2/2x1/1x1 case is unresolvable), and GL
	 * requires level 0 to define the texture anyway. */
	GLTexImage2DNoMIP(context, gltarget, level, internalformat, width, height, border, format, type, pixels);
}

/*
 * No CPU-side mirror is needed (see this file's header comment): a sub-image
 * update doesn't need to READ the texture's existing data, only WRITE a box
 * into it, and v3d_store_tiled_image (backend, through the
 * v3d_texture_upload_rgba8_subimage wrapper) supports an arbitrary
 * (x,y,width,height) sub-rectangle within a larger tiled image, not just the
 * (0,0)-origin full-image case GLTexImage2DNoMIP uses.
 * Same GL-format -> RGBA8 conversion path as GLTexImage2DNoMIP
 * (tex_GLFormatToSrcFmt/tex_ConvertToRGBA8), and the same RGBA8 fast path,
 * which hands the caller's own buffer to the backend and copies nothing.
 */
void GLTexSubImage2DNoMIP(GLcontext context, GLenum target, GLint level, GLint xoffset, GLint yoffset, GLsizei width, GLsizei height, GLenum format, GLenum type, GLvoid *pixels)
{
	int current;
	int srcfmt;
	void *rgba8;
	V3DTexture *tex;
	/* A cube map's face: the active unit's cube map, that face. */
	int face = tex_CubeFace(target);

	current = (face >= 0) ? context->TexUnit[context->ActiveTexture].CubeBinding
	                      : *tex_UnitBinding(context, (int)context->ActiveTexture);

	/* Refused, not uploaded -- see GLTexImage2DNoMIP. */
	if (target != GL_TEXTURE_2D && face < 0) { GLFlagError(context, 1, GL_INVALID_ENUM); return; }

	/* The type refusal GLTexImage2DNoMIP has (tex_TypeError). */
	{
		GLenum err = tex_TypeError(format, type);

		if (err != 0)
		{
			GLFlagError(context, 1, err);
			return;
		}
	}
	type = tex_UnpackType(context, type);

	/* Float, short, int ... texels: as in GLTexImage2DNoMIP. */
	if (tex_IsWideType(type))
	{
		GLubyte *bytes;
		tex_UnpackSave sv;

		/* The byte path's own errors, before anything is read: GL 1.1
		 * 3.8.2 makes a negative size GL_INVALID_VALUE, and a sub-image of
		 * a name with no texture GL_INVALID_OPERATION. */
		if (width < 0 || height < 0)
		{
			GLFlagError(context, 1, GL_INVALID_VALUE);
			return;
		}
		if (context->textureObjects[current] == NULL)
		{
			GLFlagError(context, 1, GL_INVALID_OPERATION);
			return;
		}
		if (pixels == NULL || width == 0 || height == 0)
			return;
		bytes = tex_WideToBytes(context, pixels, width, height, format, type);
		if (bytes == NULL)
		{
			GLFlagError(context, 1, GL_OUT_OF_MEMORY);
			return;
		}
		tex_TightUnpack(context, &sv);
		GLTexSubImage2DNoMIP(context, target, level, xoffset, yoffset, width, height,
		                     format, GL_UNSIGNED_BYTE, bytes);
		tex_RestoreUnpack(context, &sv);
		tex_Free(bytes);
		return;
	}

	tex = context->textureObjects[current];
	/* No cube map bound (name 0) has no faces to update; and the object must
	 * be of the target's kind (see GLTexImage2DNoMIP). */
	if (face >= 0 && current == 0)
		tex = NULL;
	if (tex != NULL && (tex->cube ? (face < 0) : (face >= 0)))
		tex = NULL;
	/* Nor into a 3D texture, nor into compressed blocks, which this driver
	 * does not compress from texels (glCompressedTexSubImage2D does). */
	if (tex != NULL && (tex->dim3 || tex->block_bytes))
		tex = NULL;
	GLFlagError(context, tex == NULL, GL_INVALID_OPERATION);
	/* GLFlagError records the error but does not return (gl.h) -- without
	 * this explicit bail-out, `tex` being NULL here would fall straight
	 * through to `tex->width` below, a real null-pointer dereference. */
	if (tex == NULL) return;

	/* This path always writes straight into the live allocation -- it never
	 * allocates and never frees -- so without this call every draw already
	 * binned against this texture this pass would silently switch to the new
	 * texels. See tex_SyncBeforeModify. */
	fbo_TextureChanging(context, tex);   /* first -- see GLTexImage2DNoMIP */
	tex_SyncBeforeModify(context, tex);

	/* A sub-rectangle update to a mip level is legal GL and is addressed here,
	 * as GLTexImage2DNoMIP addresses levels.
	 *
	 * Rejecting a level the texture does not have is deliberate: without a
	 * chain, num_levels is 1, so anything above level 0 is refused. It cannot
	 * promote the texture the way GLTexImage2DNoMIP does, because a
	 * sub-rectangle carries no information about the level's full size --
	 * there would be nothing to allocate the chain FROM. */
	GLFlagError(context, level < 0 || (v3d_u8)level >= tex->num_levels, GL_INVALID_VALUE);
	if (level < 0 || (v3d_u8)level >= tex->num_levels) return;

	/* A NEGATIVE SIZE IS REJECTED HERE, as GL 1.1 requires. It matters more
	 * than it looks: the offset test below compares xoffset + width, which a
	 * negative width passes, and the fast path further down performs no
	 * allocation, so nothing downstream would catch a mixed-sign box. */
	GLFlagError(context, (width < 0) || (height < 0), GL_INVALID_VALUE);
	if ((width < 0) || (height < 0)) return;

	if (type == MGL_UNSIGNED_SHORT_5_6_5 || type == MGL_UNSIGNED_SHORT_4_4_4_4)
	    format = type;

	srcfmt = tex_GLFormatToSrcFmt(format, type);
	GLFlagError(context, srcfmt < 0, GL_INVALID_ENUM);
	if (srcfmt < 0) return;

	/* Bounds are the LEVEL's dimensions, not the base texture's. GL fixes
	 * level N at width>>N by height>>N, so a box legal at level 0 is usually
	 * out of range further down the chain -- checking against tex->width here
	 * would let a level-2 update write past the end of level 2. */
	{
		GLint lvl_w = (GLint)(tex->width  >> level); if (lvl_w < 1) lvl_w = 1;
		GLint lvl_h = (GLint)(tex->height >> level); if (lvl_h < 1) lvl_h = 1;

		GLFlagError(context, (xoffset < 0) || (yoffset < 0) ||
		                     ((xoffset + width) > lvl_w) ||
		                     ((yoffset + height) > lvl_h), GL_INVALID_VALUE);
		if ((xoffset < 0) || (yoffset < 0) ||
		    ((xoffset + width) > lvl_w) || ((yoffset + height) > lvl_h)) return;
	}

	/* No source, nothing to write -- and no read from address 0, which is the
	 * Amiga's chip RAM, CIAs and custom-chip registers over the real bus
	 * (glTexImage2D's NULL case defines the level instead). */
	if (pixels == NULL) return;

	/* THE SAME THREE-TERM FAST PATH GLTexImage2DNoMIP HAS, and it needs all
	 * three terms. The uploader takes a const source with its own stride and
	 * addresses it from the box origin, so a tightly packed RGBA8 buffer is
	 * byte-for-byte what the scratch would have held; tex_UnpackIsTrivial is
	 * what rules out skip pixels, a row length and alignment padding, and
	 * !no_alpha is what keeps an RGBA8 source bound for an RGB internalformat
	 * on the converting path, since its alpha has to be forced and that cannot
	 * be done in the caller's own buffer. */
	/* Level 0's kept indices follow the sub-image (tex_PalKeepSub). */
	if (face < 0 && level == 0)
		tex_PalKeepSub(context, current, (const GLubyte *)pixels, srcfmt == TEX_SRCFMT_COLOR_INDEX8,
		               xoffset, yoffset, width, height);

	if (srcfmt == V3D_SRCFMT_RGBA8 && !tex->no_alpha
	    && tex_UnpackIsTrivial(context, width))
	{
		if (face >= 0)
			v3d_texture_upload_rgba8_face_subimage(&context->device, tex, (v3d_u8)face, (v3d_u8)level,
			                                       pixels, (v3d_u32)(width * 4),
			                                       xoffset, yoffset, width, height);
		else
			v3d_texture_upload_rgba8_subimage(&context->device, tex, (v3d_u8)level,
			                                  pixels, (v3d_u32)(width * 4),
			                                  xoffset, yoffset, width, height);
		return;
	}

	/* A sub-image is stored in the texture's own internalformat, so an RGB
	 * texture keeps alpha 255 here too -- see tex_InternalFormatNoAlpha. */
	tex_PalSelect(context, (face >= 0) ? 0 : current);
	rgba8 = tex_ConvertToRGBA8(context, (const GLubyte *)pixels, width, height, srcfmt, tex->no_alpha);
	s_upload_pal = NULL;
	GLFlagError(context, rgba8 == NULL, GL_OUT_OF_MEMORY);
	/* A real bail-out is needed here too: GLFlagError does not return, so
	 * without it a conversion failure would upload from a NULL source
	 * pointer. */
	if (rgba8 == NULL) return;

	if (face >= 0)
		v3d_texture_upload_rgba8_face_subimage(&context->device, tex, (v3d_u8)face, (v3d_u8)level,
		                                       rgba8, (v3d_u32)(width * 4), xoffset, yoffset, width, height);
	else
		v3d_texture_upload_rgba8_subimage(&context->device, tex, (v3d_u8)level, rgba8, (v3d_u32)(width * 4),
		                                  xoffset, yoffset, width, height);

	tex_Free(rgba8);
}

void GLTexSubImage2D(GLcontext context, GLenum target, GLint level, GLint xoffset, GLint yoffset, GLsizei width, GLsizei height, GLenum format, GLenum type, const GLvoid *pixels)
{
	/* Same reasoning as GLTexImage2D just above -- see there for why
	 * "mipmapping allowed" never meant driver-side generation.
	 * GLTexSubImage2DNoMIP addresses mip levels, so it serves the
	 * mipmapping-allowed case exactly as well. */
	GLTexSubImage2DNoMIP(context, target, level, xoffset, yoffset, width, height, format, type, (GLvoid *)pixels);
}

/* ------------------------------------------------------------------------
 * COMPRESSED TEXTURES (GL_ARB_texture_compression, the four formats of
 * GL_EXT_texture_compression_s3tc) and 3D TEXTURES (GL 1.2). A compressed
 * texture keeps its blocks as they are, the TMU's BC1, BC2 or BC3; a 3D
 * texture is RGBA8 slices. Both lay out as MESA's v3d_setup_slices does
 * (V3DTexture.block_bytes, depth) and upload through v3d_texture_upload_box.
 * ------------------------------------------------------------------------ */

/* GL's size of a level: v >> level, never below 1. */
static GLint tex_Minify(GLint v, GLint level)
{
	v >>= level;
	return v ? v : 1;
}

/* The object `name` names, made if there is none, reallocated by
 * v3d_texture_alloc_3d (`depth` > 0) or v3d_texture_alloc_compressed, the
 * sampler state carried across the allocator's memset as GLTexImage2DNoMIP
 * carries it. NULL, with GL_OUT_OF_MEMORY and the slot emptied, if the
 * allocation fails. */
static V3DTexture *tex_Respecify(GLcontext context, GLint name, int width, int height, int depth,
                                 v3d_u8 block_bytes, v3d_u8 data_format)
{
	V3DTexture *tex = context->textureObjects[name];
	V3DTexture save;
	int r;

	if (tex == NULL)
	{
		tex = tex_NewObject(context, (GLuint)name);
		if (tex == NULL) { GLFlagError(context, 1, GL_OUT_OF_MEMORY); return NULL; }
	}
	else
	{
		fbo_TextureChanging(context, tex);
		tex_SyncBeforeModify(context, tex);
		gl_InvalidateTexStateCache(tex);
		v3d_texture_free(&context->device, tex);
	}
	tex_PalDropIndex(context, name);   /* compressed or 3D: no indices to keep */
	save = *tex;
	r = depth ? v3d_texture_alloc_3d(&context->device, tex, (v3d_u16)width, (v3d_u16)height, (v3d_u16)depth)
	          : v3d_texture_alloc_compressed(&context->device, tex, (v3d_u16)width, (v3d_u16)height,
	                                         block_bytes, data_format);
	if (r < 0)
	{
		GLFlagError(context, 1, GL_OUT_OF_MEMORY);
		gl_InvalidateTexStateCache(tex);
		if (context->backend.bound_texture[0] == tex) context->backend.bound_texture[0] = NULL;
		if (context->backend.bound_texture[1] == tex) context->backend.bound_texture[1] = NULL;
		free(tex);
		context->textureObjects[name] = NULL;
		return NULL;
	}
	tex->min_filter         = save.min_filter;
	tex->mag_filter         = save.mag_filter;
	tex->mip_filter_nearest = save.mip_filter_nearest;
	tex->wrap_s             = save.wrap_s;
	tex->wrap_t             = save.wrap_t;
	tex->wrap_r             = save.wrap_r;
	tex->texenv_mode        = save.texenv_mode;
	tex->base_level         = save.base_level;
	tex->max_level_gl       = save.max_level_gl;
	tex->min_lod            = save.min_lod;
	tex->max_lod            = save.max_lod;
	tex->lod_key            = V3D_TEX_LOD_KEY(tex);
	tex->border_r           = save.border_r;
	tex->border_g           = save.border_g;
	tex->border_b           = save.border_b;
	tex->border_a           = save.border_a;
	tex->border_key         = V3D_TEX_BORDER_KEY(tex);
	tex->max_aniso          = save.max_aniso;
	tex->wrap_clamp_gl      = save.wrap_clamp_gl;
	return tex;
}

/* The levels a chain from width x height x depth down to 1x1x1 has. */
static v3d_u8 tex_ChainLevels(v3d_u32 w, v3d_u32 h, v3d_u32 d)
{
	v3d_u8 n = 1;

	while (w > 1 || h > 1 || d > 1)
	{
		w = (w > 1) ? w >> 1 : 1; h = (h > 1) ? h >> 1 : 1; d = (d > 1) ? d >> 1 : 1;
		n++;
	}
	return n;
}

/* An S3TC internalformat's block bytes and BC format; 0 if it is none. */
static int tex_S3TC(GLenum internalformat, v3d_u8 *bytes, v3d_u8 *fmt)
{
	switch (internalformat)
	{
		case GL_COMPRESSED_RGB_S3TC_DXT1_EXT:
		case GL_COMPRESSED_RGBA_S3TC_DXT1_EXT: *bytes = 8;  *fmt = V3D_TEXDATA_BC1; return 1;
		case GL_COMPRESSED_RGBA_S3TC_DXT3_EXT: *bytes = 16; *fmt = V3D_TEXDATA_BC2; return 1;
		case GL_COMPRESSED_RGBA_S3TC_DXT5_EXT: *bytes = 16; *fmt = V3D_TEXDATA_BC3; return 1;
	}
	return 0;
}

/* Level 0 (re)defines the texture at the new size; a level above it must
 * have that level's size, and promotes the texture to a chain. The blocks
 * go in as they are; DXT1 RGB reads alpha 1 (the TMU's BC1 with alpha
 * swizzled to one, as MESA has it). GL_TEXTURE_2D only. */
void GLCompressedTexImage2D(GLcontext context, GLenum target, GLint level, GLenum internalformat,
                            GLsizei width, GLsizei height, GLint border, GLsizei imageSize, const GLvoid *data)
{
	GLint name = *tex_UnitBinding(context, (int)context->ActiveTexture);
	V3DTexture *tex;
	v3d_u8 bb, fmt;
	GLint bw = (width + 3) / 4, bh = (height + 3) / 4;

	if (target != GL_TEXTURE_2D || !tex_S3TC(internalformat, &bb, &fmt))
	{
		GLFlagError(context, 1, GL_INVALID_ENUM);
		return;
	}
	if (level < 0 || border != 0 || width < 0 || height < 0 ||
	    width > MGL_MAX_TEXTURE_SIZE || height > MGL_MAX_TEXTURE_SIZE || imageSize != bw * bh * bb)
	{
		GLFlagError(context, 1, GL_INVALID_VALUE);
		return;
	}
	tex = context->textureObjects[name];
	if (tex != NULL && (tex->cube || tex->dim3))
	{
		GLFlagError(context, 1, GL_INVALID_OPERATION);
		return;
	}

	if (level == 0)
	{
		tex = tex_Respecify(context, name, width, height, 0, bb, fmt);
		if (tex == NULL)
			return;
		tex->no_alpha = (v3d_u8)tex_InternalFormatNoAlpha(
			(internalformat == GL_COMPRESSED_RGB_S3TC_DXT1_EXT) ? GL_RGB : GL_RGBA);
		tex->color_renderable = 0;
		tex->alpha_only = 0;
	}
	else
	{
		v3d_u32 ww = (v3d_u32)tex_Minify(tex ? tex->width : 0, level), wh = (v3d_u32)tex_Minify(tex ? tex->height : 0, level);

		/* Into the chain of a compressed texture of the same format only. */
		if (tex == NULL || tex->width == 0 || tex->block_bytes != bb || tex->data_format != fmt)
		{
			GLFlagError(context, 1, GL_INVALID_OPERATION);
			return;
		}
		if ((v3d_u32)width != ww || (v3d_u32)height != wh)
		{
			GLFlagError(context, 1, GL_INVALID_VALUE);
			return;
		}
		fbo_TextureChanging(context, tex);
		tex_SyncBeforeModify(context, tex);
		if (tex->num_levels <= level &&
		    v3d_texture_alloc_mipchain(&context->device, tex, tex_ChainLevels(tex->width, tex->height, 1)) < 0)
			return;   /* out of memory: stays as it was */
		gl_InvalidateTexStateCache(tex);
	}
	v3d_texture_upload_box(&context->device, tex, (v3d_u8)level, 0, data, (v3d_u32)(bw * bb),
	                       0, 0, bw, bh, 1);
}

/* A 4x4-aligned box of whole blocks (or reaching the level's edge) of a
 * compressed texture of the same format, as GL_EXT_texture_compression_s3tc
 * requires; anything else is GL_INVALID_OPERATION. */
void GLCompressedTexSubImage2D(GLcontext context, GLenum target, GLint level, GLint xoffset, GLint yoffset,
                               GLsizei width, GLsizei height, GLenum format, GLsizei imageSize, const GLvoid *data)
{
	V3DTexture *tex = context->textureObjects[*tex_UnitBinding(context, (int)context->ActiveTexture)];
	v3d_u8 bb, fmt;
	GLint lw, lh, bw = (width + 3) / 4, bh = (height + 3) / 4;

	if (target != GL_TEXTURE_2D || !tex_S3TC(format, &bb, &fmt))
	{
		GLFlagError(context, 1, GL_INVALID_ENUM);
		return;
	}
	if (tex == NULL || tex->width == 0 || tex->block_bytes != bb || tex->data_format != fmt ||
	    level < 0 || level >= (GLint)tex->num_levels || level > (GLint)tex->max_level_uploaded ||
	    (tex->no_alpha == V3D_TEXBASE_NOALPHA) != (format == GL_COMPRESSED_RGB_S3TC_DXT1_EXT))
	{
		GLFlagError(context, 1, GL_INVALID_OPERATION);
		return;
	}
	lw = tex_Minify(tex->width, level);
	lh = tex_Minify(tex->height, level);
	if (xoffset < 0 || yoffset < 0 || width < 0 || height < 0 ||
	    xoffset + width > lw || yoffset + height > lh || imageSize != bw * bh * bb)
	{
		GLFlagError(context, 1, GL_INVALID_VALUE);
		return;
	}
	if ((xoffset & 3) || (yoffset & 3) || ((width & 3) && xoffset + width != lw) ||
	    ((height & 3) && yoffset + height != lh))
	{
		GLFlagError(context, 1, GL_INVALID_OPERATION);
		return;
	}
	if (data == NULL || width == 0 || height == 0)
		return;
	fbo_TextureChanging(context, tex);
	tex_SyncBeforeModify(context, tex);
	v3d_texture_upload_box(&context->device, tex, (v3d_u8)level, 0, data, (v3d_u32)(bw * bb),
	                       xoffset / 4, yoffset / 4, bw, bh, 0);
}

/* Slice z of a 3D image as RGBA8, converted as glTexImage2D converts a 2D
 * one: GL_UNPACK_IMAGE_HEIGHT rows a slice (the image's height when 0),
 * GL_UNPACK_SKIP_IMAGES slices skipped, folded into the row skip the 2D
 * conversion honours. NULL on GL_OUT_OF_MEMORY; free with tex_Free. */
static void *tex_Slice3D(GLcontext context, const GLvoid *pixels, int width, int height, int z,
                         GLenum format, GLenum type, int no_alpha)
{
	GLint skiprows = context->CurUnpackSkipRows;
	GLint ih = (context->UnpackImageHeight > 0) ? context->UnpackImageHeight : height;
	void *rgba = NULL;
	int srcfmt;

	context->CurUnpackSkipRows = skiprows + (context->UnpackSkipImages + z) * ih;
	if (tex_IsWideType(type))
	{
		GLubyte *bytes = tex_WideToBytes(context, pixels, width, height, format, type);

		if (bytes != NULL)
		{
			tex_UnpackSave sv;

			tex_TightUnpack(context, &sv);
			srcfmt = tex_GLFormatToSrcFmt(format, GL_UNSIGNED_BYTE);
			rgba = (srcfmt < 0) ? NULL : tex_ConvertToRGBA8(context, bytes, width, height, srcfmt, no_alpha);
			tex_RestoreUnpack(context, &sv);
			tex_Free(bytes);
		}
	}
	else
	{
		srcfmt = tex_GLFormatToSrcFmt((type == MGL_UNSIGNED_SHORT_5_6_5 || type == MGL_UNSIGNED_SHORT_4_4_4_4)
		                              ? type : format, type);
		if (srcfmt >= 0)
			rgba = tex_ConvertToRGBA8(context, (const GLubyte *)pixels, width, height, srcfmt, no_alpha);
	}
	context->CurUnpackSkipRows = skiprows;
	return rgba;
}

/* The format and type checks glTexImage2D makes, for the 3D calls: a code
 * to record, or 0. */
static GLenum tex_Check3D(GLcontext context, GLenum format, GLenum *type)
{
	GLenum err = tex_TypeError(format, *type);

	if (err != 0)
		return err;
	*type = tex_UnpackType(context, *type);
	if (!tex_IsWideType(*type) &&
	    tex_GLFormatToSrcFmt((*type == MGL_UNSIGNED_SHORT_5_6_5 || *type == MGL_UNSIGNED_SHORT_4_4_4_4)
	                         ? *type : format, *type) < 0)
		return GL_INVALID_ENUM;
	return 0;
}

/* Into the active unit's GL_TEXTURE_3D binding (name 0, the default 3D
 * texture, this driver does not have: GL_INVALID_OPERATION). Level 0
 * (re)defines it; a level above must have that level's size and promotes it
 * to a chain. Each side 0 to MGL_MAX_3D_TEXTURE_SIZE. */
void GLTexImage3D(GLcontext context, GLenum target, GLint level, GLint internalformat, GLsizei width,
                  GLsizei height, GLsizei depth, GLint border, GLenum format, GLenum type, const GLvoid *pixels)
{
	GLint name = context->TexUnit[context->ActiveTexture].Binding3D;
	V3DTexture *tex;
	GLenum err;
	int z;

	if (target != GL_TEXTURE_3D) { GLFlagError(context, 1, GL_INVALID_ENUM); return; }
	err = tex_Check3D(context, format, &type);
	if (err != 0) { GLFlagError(context, 1, err); return; }
	if (level < 0 || border != 0 || width < 0 || height < 0 || depth < 0 ||
	    width > MGL_MAX_3D_TEXTURE_SIZE || height > MGL_MAX_3D_TEXTURE_SIZE || depth > MGL_MAX_3D_TEXTURE_SIZE)
	{
		GLFlagError(context, 1, GL_INVALID_VALUE);
		return;
	}
	if (name == 0) { GLFlagError(context, 1, GL_INVALID_OPERATION); return; }
	tex = context->textureObjects[name];

	if (level == 0)
	{
		tex = tex_Respecify(context, name, width, height, depth, 0, 0);
		if (tex == NULL)
			return;
		tex->dim3 = 1;
		tex->no_alpha = (v3d_u8)tex_InternalFormatNoAlpha(internalformat);
		tex->color_renderable = 0;
		tex->alpha_only = (v3d_u8)(tex->no_alpha == V3D_TEXBASE_ALPHA);
	}
	else
	{
		if (tex == NULL || !tex->dim3 || tex->width == 0)
		{
			GLFlagError(context, 1, GL_INVALID_OPERATION);
			return;
		}
		if (width != tex_Minify(tex->width, level) || height != tex_Minify(tex->height, level) ||
		    depth != tex_Minify(tex->depth, level))
		{
			GLFlagError(context, 1, GL_INVALID_VALUE);
			return;
		}
		fbo_TextureChanging(context, tex);
		tex_SyncBeforeModify(context, tex);
		if (tex->num_levels <= level &&
		    v3d_texture_alloc_mipchain(&context->device, tex,
		                               tex_ChainLevels(tex->width, tex->height, tex->depth)) < 0)
			return;   /* out of memory: stays as it was */
		gl_InvalidateTexStateCache(tex);
	}

	for (z = 0; z < depth; z++)
	{
		void *rgba = NULL;

		if (pixels != NULL)
		{
			rgba = tex_Slice3D(context, pixels, width, height, z, format, type, tex->no_alpha);
			if (rgba == NULL) { GLFlagError(context, 1, GL_OUT_OF_MEMORY); return; }
		}
		v3d_texture_upload_box(&context->device, tex, (v3d_u8)level, (v3d_u32)z, rgba,
		                       (v3d_u32)(width * 4), 0, 0, width, height, 1);
		if (rgba != NULL)
			tex_Free(rgba);
	}
	if (depth == 0)
		v3d_texture_upload_box(&context->device, tex, (v3d_u8)level, 0, NULL, 0, 0, 0, 0, 0, 1);
}

void GLTexSubImage3D(GLcontext context, GLenum target, GLint level, GLint xoffset, GLint yoffset,
                     GLint zoffset, GLsizei width, GLsizei height, GLsizei depth, GLenum format,
                     GLenum type, const GLvoid *pixels)
{
	GLint name = context->TexUnit[context->ActiveTexture].Binding3D;
	V3DTexture *tex = (name != 0) ? context->textureObjects[name] : NULL;
	GLenum err;
	int z;

	if (target != GL_TEXTURE_3D) { GLFlagError(context, 1, GL_INVALID_ENUM); return; }
	err = tex_Check3D(context, format, &type);
	if (err != 0) { GLFlagError(context, 1, err); return; }
	if (tex == NULL || !tex->dim3 || tex->width == 0 || level < 0 ||
	    level >= (GLint)tex->num_levels || level > (GLint)tex->max_level_uploaded)
	{
		GLFlagError(context, 1, GL_INVALID_OPERATION);
		return;
	}
	if (xoffset < 0 || yoffset < 0 || zoffset < 0 || width < 0 || height < 0 || depth < 0 ||
	    xoffset + width > tex_Minify(tex->width, level) || yoffset + height > tex_Minify(tex->height, level) ||
	    zoffset + depth > tex_Minify(tex->depth, level))
	{
		GLFlagError(context, 1, GL_INVALID_VALUE);
		return;
	}
	if (pixels == NULL || width == 0 || height == 0)
		return;
	fbo_TextureChanging(context, tex);
	tex_SyncBeforeModify(context, tex);
	for (z = 0; z < depth; z++)
	{
		void *rgba = tex_Slice3D(context, pixels, width, height, z, format, type, tex->no_alpha);

		if (rgba == NULL) { GLFlagError(context, 1, GL_OUT_OF_MEMORY); return; }
		v3d_texture_upload_box(&context->device, tex, (v3d_u8)level, (v3d_u32)(zoffset + z), rgba,
		                       (v3d_u32)(width * 4), xoffset, yoffset, width, height, 0);
		tex_Free(rgba);
	}
}

/* Level l+1 from level l: each texel the rounded mean of a 2x2 box, a
 * one-texel edge reusing its row or column -- ogles2's box_down. */
static void tex_BoxDown(const GLubyte *src, int sw, int sh, GLubyte *dst, int dw, int dh)
{
	int x, y, c;

	for (y = 0; y < dh; y++)
		for (x = 0; x < dw; x++)
		{
			int x0 = x * 2, y0 = y * 2;
			int x1 = (x0 + 1 < sw) ? x0 + 1 : x0, y1 = (y0 + 1 < sh) ? y0 + 1 : y0;

			for (c = 0; c < 4; c++)
			{
				ULONG sum = (ULONG)src[(y0 * sw + x0) * 4 + c] + src[(y0 * sw + x1) * 4 + c] +
				            src[(y1 * sw + x0) * 4 + c] + src[(y1 * sw + x1) * 4 + c];
				dst[(y * dw + x) * 4 + c] = (GLubyte)((sum + 2) / 4);
			}
		}
}

/* glGenerateMipmapEXT: levels 1 and up from level 0, filtered on the CPU and
 * uploaded as glTexImage2D's levels are. Level 0 is read where it is, after a
 * framebuffer job drawing into it has rendered, so a rendered texture works
 * as an uploaded one does. */
void GLGenerateMipmap(GLcontext context, GLenum target)
{
	int current = *tex_UnitBinding(context, (int)context->ActiveTexture);
	V3DTexture *tex;
	GLubyte *src, *dst;
	int w, h, nw, nh, levels, l;

	if (context->CurrentPrimitive != GL_BASE)
	{
		GLFlagError(context, 1, GL_INVALID_OPERATION);
		return;
	}
	if (target != GL_TEXTURE_2D)
	{
		GLFlagError(context, 1, GL_INVALID_ENUM);
		return;
	}
	tex = context->textureObjects[current];
	/* Not of compressed blocks: the levels are made from RGBA8 texels. */
	if (!tex || !tex->texture_mem.hostptr || tex->block_bytes)
	{
		GLFlagError(context, 1, GL_INVALID_OPERATION);
		return;
	}

	fbo_TextureChanging(context, tex);   /* first -- see GLTexImage2DNoMIP */
	tex_SyncBeforeModify(context, tex);

	w = tex->width;
	h = tex->height;
	for (levels = 1, nw = w, nh = h; nw > 1 || nh > 1; levels++)
	{
		nw = (nw > 1) ? nw / 2 : 1;
		nh = (nh > 1) ? nh / 2 : 1;
	}
	if (levels > V3D_MAX_MIP_LEVELS)
		levels = V3D_MAX_MIP_LEVELS;
	if (levels < 2)
		return;   /* 1x1: level 0 is the whole chain */

	if (tex->num_levels < levels &&
	    v3d_texture_alloc_mipchain(&context->device, tex, (v3d_u8)levels) < 0)
	{
		GLFlagError(context, 1, GL_OUT_OF_MEMORY);
		return;
	}

	src = (GLubyte *)tex_Alloc((ULONG)w * h * 4);
	if (!src)
	{
		GLFlagError(context, 1, GL_OUT_OF_MEMORY);
		return;
	}
	v3d_texture_load_rgba8_level0(tex, 0, 0, w, h, src, (v3d_u32)w * 4);

	for (l = 1; l < levels; l++)
	{
		nw = (w > 1) ? w / 2 : 1;
		nh = (h > 1) ? h / 2 : 1;
		dst = (GLubyte *)tex_Alloc((ULONG)nw * nh * 4);
		if (!dst)
		{
			GLFlagError(context, 1, GL_OUT_OF_MEMORY);
			break;
		}
		tex_BoxDown(src, w, h, dst, nw, nh);
		v3d_texture_upload_rgba8_level(&context->device, tex, (v3d_u8)l, dst, (v3d_u32)nw * 4);
		tex_Free(src);
		src = dst;
		w = nw;
		h = nh;
	}
	tex_Free(src);
}

/* GL_TEXTURE_GEN_MODE's real spec value. This header's own GL_TEXTURE_GEN_MODE
 * is a positional number, so a client built against REAL GL headers
 * passes 0x2500 instead and would otherwise have its call rejected. The two
 * mode VALUES this driver defines (GL_OBJECT_LINEAR, GL_EYE_LINEAR) carry their
 * real spec values already, so they need no such pairing -- see gl.h. */
#define MGL_TEXTURE_GEN_MODE_SPEC 0x2500

/*
 * glCopyTexSubImage2D. Without a path from the framebuffer into a texture,
 * reflections, refraction, portal and mirror views, motion-blur feedback and
 * render-to-texture UI are all unavailable -- there is no sequence of other
 * GL 1.1 calls that substitutes.
 *
 * Implemented as a CPU round trip: read the framebuffer rectangle back, then
 * hand it to the ordinary sub-image upload. Both halves already exist, and
 * neither the backend nor the CL has a framebuffer-to-texture copy to drive
 * instead. It is not fast -- a readback plus an upload per call -- but it is
 * correct.
 *
 * THREE THINGS THIS HAS TO GET RIGHT, none of them obvious:
 *
 * 1. The unpack state is LIVE. GL_UNPACK_ROW_LENGTH and the two skips really
 *    move the read pointer, so an application that left them set for its own
 *    atlas uploads would have this scratch buffer -- which is always tightly
 *    packed -- read at the wrong offset and stride. They are saved, defaulted
 *    and restored around the upload.
 *
 * 2. GL's x,y are BOTTOM-origin window coordinates. The readback
 *    (mgl_ReadPixelsTightRGBA, others.c -- GLReadPixels' own conversion with
 *    the caller's PACK state ignored, because this scratch is always tightly
 *    packed) takes them as GL does, so they pass straight through. The read
 *    also includes everything drawn so far this frame, like glReadPixels
 *    itself -- GL copies from the framebuffer as it stands.
 *
 * 3. A rectangle reaching outside the framebuffer leaves the readback's
 *    output untouched, so the scratch is cleared first: GL leaves those
 *    texels undefined, and undefined heap is worse than black.
 *
 * THE COPY CARRIES THE FRAMEBUFFER'S ALPHA. This framebuffer HAS an alpha
 * channel -- mgl_ReadColor takes it from the BGRA32 target's fourth byte -- so
 * GL requires the copy to use it. Reading GL_RGB instead fills alpha with 255,
 * which makes every render-to-texture copy opaque and puts the alpha beyond
 * reach of any internalformat that asks for it. An RGB
 * destination still comes out opaque, but that is decided by the
 * DESTINATION: glCopyTexImage2D's internalformat through
 * tex_InternalFormatNoAlpha, glCopyTexSubImage2D's through the texture's own
 * recorded tex->no_alpha, which GLTexSubImage2DNoMIP already honours.
 */
/* Shared by both copy entry points: the framebuffer rectangle as tightly
 * packed RGBA, or NULL. Caller frees. */
static GLubyte *tex_ReadFramebufferRGBA(GLcontext context, GLint x, GLint y,
                                        GLsizei width, GLsizei height)
{
	GLubyte *scratch;
	size_t n = (size_t)(width * height);
	size_t i;
	extern void mgl_ReadPixelsTightRGBA(GLcontext context, GLint x, GLint y, GLsizei width, GLsizei height, GLubyte *pixels);

	scratch = (GLubyte *)malloc(n * 4);
	if (!scratch)
	{
		GLFlagError(context, 1, GL_OUT_OF_MEMORY);
		return NULL;
	}

	/* A rectangle reaching outside the framebuffer leaves the readback's
	 * pixels untouched. GL leaves those texels undefined; undefined heap is
	 * worse than black. OPAQUE black, not transparent: a zero alpha would
	 * interact with alpha test and blending, which is the same reasoning
	 * tex_BuildPaletteLUT gives for its own out-of-range entries. */
	for (i = 0; i < n; i++)
	{
		scratch[i * 4 + 0] = 0;
		scratch[i * 4 + 1] = 0;
		scratch[i * 4 + 2] = 0;
		scratch[i * 4 + 3] = 255;
	}

	mgl_ReadPixelsTightRGBA(context, x, y, width, height, scratch);
	return scratch;
}

/* The scratch above is always tightly packed, so the caller's unpack state
 * must not be applied to it -- see the header comment. */
static void tex_UploadCopiedRect(GLcontext context, GLenum target, GLint level,
                                 GLint xoffset, GLint yoffset, GLint internalformat,
                                 GLsizei width, GLsizei height,
                                 const GLubyte *scratch, int defining)
{
	GLint save_rowlen = context->CurUnpackRowLength;
	GLint save_skipx  = context->CurUnpackSkipPixels;
	GLint save_skipy  = context->CurUnpackSkipRows;
	GLint save_align  = context->UnpackAlign;

	context->CurUnpackRowLength  = 0;
	context->CurUnpackSkipPixels = 0;
	context->CurUnpackSkipRows   = 0;
	context->UnpackAlign         = 1;

	/* Through the PUBLIC entry points, not the ...NoMIP ones they forward to.
	 * Both forwards are unconditional, so this is identical work -- but
	 * a copy is an upload, and anything ever added to glTexImage2D or
	 * glTexSubImage2D should apply to it rather than be skipped because the
	 * copy path reached past them. (Despite the "NoMIP" names, those two
	 * store mip chains.) */
	if (defining)
		GLTexImage2D(context, target, level, internalformat,
		             width, height, 0, GL_RGBA, GL_UNSIGNED_BYTE, scratch);
	else
		GLTexSubImage2D(context, target, level, xoffset, yoffset,
		                width, height, GL_RGBA, GL_UNSIGNED_BYTE, scratch);

	context->CurUnpackRowLength  = save_rowlen;
	context->CurUnpackSkipPixels = save_skipx;
	context->CurUnpackSkipRows   = save_skipy;
	context->UnpackAlign         = save_align;
}

static int tex_CopyArgsBad(GLcontext context, GLenum target,
                           GLsizei width, GLsizei height)
{
	/* A cube map's face too: the copy goes through
	 * glTexImage2D/glTexSubImage2D with the face's target. */
	if (target != GL_TEXTURE_2D &&
	    !(target >= GL_TEXTURE_CUBE_MAP_POSITIVE_X && target <= GL_TEXTURE_CUBE_MAP_NEGATIVE_Z))
	{
		GLFlagError(context, 1, GL_INVALID_ENUM);
		return 1;
	}
	if (width < 0 || height < 0)
	{
		GLFlagError(context, 1, GL_INVALID_VALUE);
		return 1;
	}
	return (width == 0 || height == 0);       /* legal, nothing to do */
}

void GLCopyTexSubImage2D(GLcontext context, GLenum target, GLint level,
                         GLint xoffset, GLint yoffset,
                         GLint x, GLint y, GLsizei width, GLsizei height)
{
	GLubyte *scratch;

	if (tex_CopyArgsBad(context, target, width, height))
		return;

	scratch = tex_ReadFramebufferRGBA(context, x, y, width, height);
	if (!scratch) return;

	tex_UploadCopiedRect(context, target, level, xoffset, yoffset, 0,
	                     width, height, scratch, 0);
	free(scratch);
}

/*
 * glCopyTexImage2D -- the DEFINING form, alongside the sub-image one.
 *
 * It needs nothing the sub-image form does not: the same readback, the same
 * unpack-state guard, and the defining upload instead of the updating one. An
 * application that wants a reflection texture sized from the viewport calls
 * THIS, and without it would have to do a dummy glTexImage2D first to conjure
 * the storage.
 *
 * `border` must be 0, which this driver could not honour anyway.
 */
void GLCopyTexImage2D(GLcontext context, GLenum target, GLint level,
                      GLenum internalformat, GLint x, GLint y,
                      GLsizei width, GLsizei height, GLint border)
{
	GLubyte *scratch;

	if (tex_CopyArgsBad(context, target, width, height))
		return;

	if (border != 0)
	{
		GLFlagError(context, 1, GL_INVALID_VALUE);
		return;
	}

	scratch = tex_ReadFramebufferRGBA(context, x, y, width, height);
	if (!scratch) return;

	tex_UploadCopiedRect(context, target, level, 0, 0, (GLint)internalformat,
	                     width, height, scratch, 1);
	free(scratch);
}

/*
 * glTexGeni. The mode is recorded per coordinate (TexGenModeS/TexGenModeT),
 * and v_GenTexCoords (draw.c) generates a coordinate only where the mode is
 * one this driver performs -- sphere map, object-linear or eye-linear. Any
 * other mode leaves that coordinate's texcoord exactly as the application
 * supplied it. glTexGeniv does not exist here; the two linear modes take their plane
 * equations through GLTexGenfv below.
 *
 * The mode VALUE is not checked here. draw.c accepts the spec value 0x2402
 * alongside this header's own GL_SPHERE_MAP, because a client using REAL GL
 * headers passes 0x2402 -- same distinction as GL_TEXTURE0_ARB in gl.h.
 *
 * THE DEFAULT IS GL_EYE_LINEAR, GL's own (context.c). Every texgen caller in the
 * six trees sets its mode in the same breath as the enable: Heretic II does it
 * at its model-draw sites, all six of glxsglut's scenes that use texgen call
 * glTexGeni (29 calls), and so does every gears demo. glquake, Quake 2 and
 * ioq3 use no texgen at all. The bare glEnable sites in glxsglut scene05
 * inherit that scene's OWN earlier GL_SPHERE_MAP, which is sticky state, not
 * this default. GL_EYE_LINEAR is itself a generated mode, so
 * the default does not take draw.c's CPU texgen path out of play.
 *
 * The parameter names are the original's: `mode` is GL's pname and `map` is
 * its value. They stay as they are because the prototype is published.
 */
/*
 * PER UNIT (GL 1.3, texcube.c): the ACTIVE unit's mode, for S, T and
 * -- for a cube map's r -- GL_R, whose GL_SPHERE_MAP GL refuses
 * (GL_INVALID_ENUM). Unit 0's S and T are the two fields above, which the
 * variant path's texgen reads; the rest are in TexUnit[] (texcube.c's
 * tex_GenMode). GL_REFLECTION_MAP and GL_NORMAL_MAP, and any mode on units
 * 1-3, are generated by the extended draw (drawext.c), which ExtTexDraw sends
 * the draw to. GL_Q is refused.
 */
extern GLenum    *tex_GenMode(GLcontext context, int u, int c);          /* texcube.c */
extern GLfloat   *tex_GenObjectPlane(GLcontext context, int u, int c);
extern GLfloat   *tex_GenEyePlane(GLcontext context, int u, int c);

void GLTexGeni(GLcontext context, GLenum coord, GLenum mode, GLenum map)
{
	int c;

	if (mode != GL_TEXTURE_GEN_MODE && mode != MGL_TEXTURE_GEN_MODE_SPEC)
	{
		GLFlagError(context, 1, GL_INVALID_ENUM);
		return;
	}

	if (coord == GL_S)
		c = 0;
	else if (coord == GL_T)
		c = 1;
	else if (coord == GL_R && map != GL_SPHERE_MAP)
		c = 2;
	else
	{
		GLFlagError(context, 1, GL_INVALID_ENUM);
		return;
	}
	{
		GLenum *gm = tex_GenMode(context, (int)context->ActiveTexture, c);

		if (*gm != map)
		{
			*gm = map;
			tex_UpdateExtended(context);
		}
	}
}

/*
 * glTexGenfv. This is what makes the two linear modes usable: they are
 * DEFINED by a plane equation, and without a way to supply one only the GL
 * default planes -- S = (1,0,0,0), T = (0,1,0,0), set at context creation --
 * would ever be used. S, T and R take planes, per unit; R is a cube map's
 * third coordinate, which only the extended draw reads (drawext.c,
 * texcube.c). GL_Q is refused: the hardware-facing vertex carries no q.
 *
 * GL_EYE_PLANE is transformed HERE, once, by the inverse of the modelview
 * that is current at this call -- p' = p * inverse(M) -- exactly as GL
 * specifies. Storing the raw plane and transforming per vertex would be both
 * slower and wrong: a later glRotate/glTranslate would drag the plane along
 * with the object instead of leaving it fixed in eye space. That equation is
 * also why eye-linear and object-linear agree while the modelview does not
 * change, since p' . (M . v) == p . v.
 */
void GLTexGenfv(GLcontext context, GLenum coord, GLenum pname, const GLfloat *params)
{
	GLfloat *dst;
	GLfloat inv[16];
	int i;

	if (params == NULL)
	{
		GLFlagError(context, 1, GL_INVALID_VALUE);
		return;
	}

	/* Both spellings of the mode pname, for the same reason GLTexGeni takes
	 * both: a client with real GL headers passes 0x2500. */
	if (pname == GL_TEXTURE_GEN_MODE || pname == MGL_TEXTURE_GEN_MODE_SPEC)
	{
		GLTexGeni(context, coord, GL_TEXTURE_GEN_MODE, (GLenum)params[0]);
		return;
	}

	/* S, T and R, the ACTIVE unit's (see GLTexGeni). */
	if (coord != GL_S && coord != GL_T && coord != GL_R)
	{
		GLFlagError(context, 1, GL_INVALID_ENUM);
		return;
	}

	if (pname == GL_OBJECT_PLANE)
	{
		dst = tex_GenObjectPlane(context, (int)context->ActiveTexture, (int)(coord - GL_S));
		for (i = 0; i < 4; i++)
			dst[i] = params[i];
		return;
	}

	if (pname == GL_EYE_PLANE)
	{
		dst = tex_GenEyePlane(context, (int)context->ActiveTexture, (int)(coord - GL_S));

		if (!m_Invert4(CurrentMV->v, inv))
		{
			/* Singular modelview: no inverse, so the identity stands in
			 * and the plane is stored as given, with no error (GL lists
			 * none), as Mesa does. */
			for (i = 0; i < 4; i++)
				dst[i] = params[i];
			return;
		}

		/* p' = p * inv, row vector times a column-major matrix: element
		 * (row r, col c) of inv lives at inv[c*4 + r] (matrix.h). */
		for (i = 0; i < 4; i++)
			dst[i] = params[0]*inv[i*4 + 0] + params[1]*inv[i*4 + 1]
			       + params[2]*inv[i*4 + 2] + params[3]*inv[i*4 + 3];
		return;
	}

	GLFlagError(context, 1, GL_INVALID_ENUM);
}

/* Colour-table component types: GL 1.1's integer and float spellings, each
 * converted the way GL converts colour components. GL_DOUBLE is not a
 * glColorTable type. */
static int tex_PaletteTypeAccepted(GLenum type)
{
	switch (type)
	{
		case GL_UNSIGNED_BYTE:  case GL_BYTE:
		case GL_UNSIGNED_SHORT: case GL_SHORT:
		case GL_UNSIGNED_INT:   case GL_INT:
		case GL_FLOAT:
			return 1;
	}
	return 0;
}

/* Source components per entry for a glColorTable `format`, 0 if refused. */
static int tex_PaletteSourceComponents(GLenum format)
{
	switch (format)
	{
		case GL_RED: case GL_GREEN: case GL_BLUE:
		case GL_ALPHA: case GL_LUMINANCE:
			return 1;
		case GL_LUMINANCE_ALPHA: return 2;
		case GL_RGB:             return 3;
		case GL_RGBA:            return 4;
	}
	return 0;
}

/* The base internal format of a colour table, returned as that GL name, or 0
 * if the internalformat is refused. The GL 1.x component counts 1 to 4 are
 * accepted. */
static GLenum tex_PaletteBaseFormat(GLint internalformat)
{
	switch (internalformat)
	{
		case GL_ALPHA: case GL_ALPHA8:                        return GL_ALPHA;
		/* 1 and 2 belong here for the same reason 3 and 4 already do, and here
		 * they are plain GL 1.1 rather than an extension: this argument really
		 * is an internalformat, which is where GL allows the component counts. */
		case 1: case GL_LUMINANCE: case GL_LUMINANCE8:        return GL_LUMINANCE;
		case 2: case GL_LUMINANCE_ALPHA:
		case GL_LUMINANCE8_ALPHA8:                            return GL_LUMINANCE_ALPHA;
		case GL_INTENSITY: case GL_INTENSITY8:                return GL_INTENSITY;
		case 3: case GL_RGB: case GL_RGB5: case GL_RGB8:      return GL_RGB;
		case 4: case GL_RGBA: case GL_RGB5_A1: case GL_RGBA8: return GL_RGBA;
	}
	return 0;
}

/* Component `n` of a colour-table source array as an 8-bit value. GL scales
 * an unsigned component c / (2^b - 1) and a signed one (2c + 1) / (2^b - 1),
 * clamped to [0,1]. Integer arithmetic, exact for the 8- and 16-bit types;
 * the 32-bit types round from their top 16 bits, which cannot move a result
 * by more than 0.004 of a step. A float truncates first and then adds what
 * is left, so no rounding tie is ever formed under the caller's FPCR. */
static GLubyte tex_PaletteComponent(const GLvoid *data, GLenum type, int n)
{
	switch (type)
	{
		case GL_UNSIGNED_BYTE:
			return ((const GLubyte *)data)[n];
		case GL_BYTE:
		{
			/* GLbyte is plain char here, so the sign is made explicit. */
			GLint c = 2 * (GLint)(signed char)((const GLubyte *)data)[n] + 1;
			return (GLubyte)(c <= 0 ? 0 : c);
		}
		case GL_UNSIGNED_SHORT:
			return (GLubyte)(((GLuint)((const GLushort *)data)[n] * 255u + 32767u) / 65535u);
		case GL_SHORT:
		{
			GLint c = 2 * (GLint)((const GLshort *)data)[n] + 1;
			return (GLubyte)(c <= 0 ? 0 : ((GLuint)c * 255u + 32767u) / 65535u);
		}
		case GL_UNSIGNED_INT:
			return (GLubyte)(((((const GLuint *)data)[n] >> 16) * 255u + 32767u) / 65535u);
		case GL_INT:
		{
			GLint c = ((const GLint *)data)[n];
			return (GLubyte)(c <= 0 ? 0 : ((((GLuint)c) >> 15) * 255u + 32767u) / 65535u);
		}
		case GL_FLOAT:
		{
			GLfloat f = ((const GLfloat *)data)[n];
			GLfloat v;
			GLint i;
			if (!(f > 0.0f)) return 0;      /* negative, zero and NaN */
			if (f >= 1.0f)   return 255;
			v = f * 255.0f;
			i = (GLint)v;                   /* fintrz: truncates under any FPCR */
			if (v - (GLfloat)i >= 0.5f) i++;
			return (GLubyte)i;
		}
	}
	return 0;
}

/* Converts `count` source entries into the stored layout at `where`, for
 * glColorTable and glColorSubTable -- the layout and the GL_RGBA order are
 * described at GLColorTable below. */
static void tex_PaletteStore(GLubyte *where, int count, const GLvoid *data, GLenum format,
                             GLenum type, GLenum base)
{
	int i, ncomp = tex_PaletteSourceComponents(format);

	for (i = 0; i < count; i++)
	{
		int k = i * ncomp;
		GLubyte r = 0, g = 0, b = 0, a = 255;

		switch (format)
		{
			case GL_RED:   r = tex_PaletteComponent(data, type, k); break;
			case GL_GREEN: g = tex_PaletteComponent(data, type, k); break;
			case GL_BLUE:  b = tex_PaletteComponent(data, type, k); break;
			case GL_ALPHA: a = tex_PaletteComponent(data, type, k); break;
			case GL_LUMINANCE:
				r = g = b = tex_PaletteComponent(data, type, k);
				break;
			case GL_LUMINANCE_ALPHA:
				r = g = b = tex_PaletteComponent(data, type, k);
				a = tex_PaletteComponent(data, type, k + 1);
				break;
			case GL_RGB:
				r = tex_PaletteComponent(data, type, k);
				g = tex_PaletteComponent(data, type, k + 1);
				b = tex_PaletteComponent(data, type, k + 2);
				break;
			case GL_RGBA:   /* A,R,G,B -- see the deviation note at GLColorTable */
				a = tex_PaletteComponent(data, type, k);
				r = tex_PaletteComponent(data, type, k + 1);
				g = tex_PaletteComponent(data, type, k + 2);
				b = tex_PaletteComponent(data, type, k + 3);
				break;
		}

		switch (base)
		{
			case GL_ALPHA:           r = g = b = 255;    break;
			case GL_LUMINANCE:       g = b = r; a = 255; break;
			case GL_LUMINANCE_ALPHA: g = b = r;          break;
			case GL_INTENSITY:       g = b = a = r;      break;
			case GL_RGB:             a = 255;            break;
		}

		*where++ = r;
		*where++ = g;
		*where++ = b;
		*where++ = a;
	}
}

/* Builds a palette GL_COLOR_INDEX texels expand through (tex_BuildPaletteLUT):
 * the bound texture's own for GL_TEXTURE_2D, else the shared one,
 * context->PaletteData (see tex_PalSlot). Either change re-expands the
 * textures it is in effect for.
 *
 * WHAT IS STORED: four bytes per entry, R,G,B,A, already in the form the
 * texel takes, so tex_BuildPaletteLUT has one layout to read. GL's two
 * conversions are applied here, once per entry:
 *  - the source group to RGBA, a missing component taking GL's default (R, G
 *    and B 0, A 1): GL_LUMINANCE is (L,L,L,1), GL_ALPHA (0,0,0,A), GL_RED
 *    (R,0,0,1), and so on;
 *  - RGBA to the base internal format: luminance and intensity keep R,
 *    alpha keeps A, RGB drops A.
 * The texel is then the form this driver's direct uploads give that base
 * format: luminance (L,L,L,1), luminance-alpha (L,L,L,A), intensity
 * (I,I,I,I), and alpha (1,1,1,A), as a GL_ALPHA upload expands.
 *
 * Every argument that selects a layout -- target, internalformat, format,
 * type and width -- is checked before PaletteData, PaletteFormat or
 * PaletteSize changes, so a refused call cannot leave the recorded format
 * and size describing bytes that were never written. PaletteFormat records the base
 * internal format.
 *
 * KNOWN DEVIATION FROM THE GL SPEC, deliberately left alone: for
 * `format` == GL_RGBA this reads the source as A,R,G,B, whereas GL defines
 * GL_RGBA as R,G,B,A. It is MiniGL's own convention -- the original reads a
 * GL_RGBA source as A,R,G,B too -- and changing it would silently alter the
 * meaning of existing callers' palettes rather than fix anything they
 * currently rely on. Worth revisiting only alongside a consumer that actually
 * needs spec behaviour. */
void GLColorTable(GLcontext context, GLenum target, GLenum internalformat, GLint width, GLenum format, GLenum type, GLvoid *data)
{
	GLubyte *where;
	GLenum base;
	int ncomp;

	/* The width, target and storage checks return explicitly, because a bare
	 * GLFlagError compiles to nothing under GL_NOERRORCHECK and would let a
	 * palette wider than the 256 entries PaletteData holds, a target that is
	 * not a palette, or a context with no palette storage reach the copy
	 * loops. A negative width is refused the same way. */
	if (width < 0 || width > 256) { GLFlagError(context, 1, GL_INVALID_VALUE); return; }
	/* THREE targets. GL_COLOR_TABLE is this header's own positional enum and
	 * GL_SHARED_TEXTURE_PALETTE_EXT the real 0x81FB value, both the shared
	 * palette; GL_TEXTURE_2D, EXT_paletted_texture's own, is the bound
	 * texture's palette, or the shared one with no texture bound. */
	if (target != GL_COLOR_TABLE && target != GL_SHARED_TEXTURE_PALETTE_EXT
	    && target != GL_TEXTURE_2D)
	{
		GLFlagError(context, 1, GL_INVALID_OPERATION);
		return;
	}

	base  = tex_PaletteBaseFormat((GLint)internalformat);
	ncomp = tex_PaletteSourceComponents(format);
	if (base == 0 || ncomp == 0 || !tex_PaletteTypeAccepted(type))
	{
		GLFlagError(context, 1, GL_INVALID_ENUM);
		return;
	}

	if (target == GL_TEXTURE_2D)
	{
		GLint name = *tex_UnitBinding(context, (int)context->ActiveTexture);
		tex_PalSlot *s = tex_PalGet(context, name, 1);

		if (s != NULL)
		{
			if (s->own == NULL && (s->own = (GLubyte *)malloc(256 * 4)) == NULL)
			{
				GLFlagError(context, 1, GL_OUT_OF_MEMORY);
				return;
			}
			tex_PaletteStore(s->own, width, data, format, type, base);
			s->own_format = base;
			s->own_size   = width;
			if (tex_PalOwnInEffect(context, s))
				tex_PalExpand(context, name);
			return;
		}
	}

	where = (GLubyte *)context->PaletteData;
	if (where == NULL) { GLFlagError(context, 1, GL_INVALID_OPERATION); return; }

	tex_PaletteStore(where, width, data, format, type, base);
	context->PaletteFormat = base;
	context->PaletteSize   = width;
	tex_PalExpandShared(context);
}

/* The bound texture's slot when `target` is GL_TEXTURE_2D and that texture
 * has a palette of its own (its name in *name); else NULL, the shared one. */
static tex_PalSlot *tex_PalOwnFor(GLcontext context, GLenum target, GLint *name)
{
	tex_PalSlot *s;

	*name = *tex_UnitBinding(context, (int)context->ActiveTexture);
	if (target != GL_TEXTURE_2D)
		return NULL;
	s = tex_PalGet(context, *name, 0);
	return (s != NULL && s->own != NULL) ? s : NULL;
}

/* The colour-table targets the getters and glColorSubTable take: the same
 * three as glColorTable, all naming the one context palette. */
static int tex_PaletteTarget(GLenum target)
{
	return target == GL_COLOR_TABLE || target == GL_SHARED_TEXTURE_PALETTE_EXT ||
	       target == GL_TEXTURE_2D;
}

/* Replaces entries start .. start+count-1, converted as glColorTable converts
 * them, to the table's own base format, and re-expands as glColorTable does. */
void GLColorSubTable(GLcontext context, GLenum target, GLsizei start, GLsizei count, GLenum format, GLenum type, const GLvoid *data)
{
	GLint name;
	tex_PalSlot *s;
	GLubyte *pal;
	GLint size;

	if (!tex_PaletteTarget(target) || tex_PaletteSourceComponents(format) == 0 ||
	    !tex_PaletteTypeAccepted(type))
	{
		GLFlagError(context, 1, GL_INVALID_ENUM);
		return;
	}
	s    = tex_PalOwnFor(context, target, &name);
	pal  = s ? s->own : (GLubyte *)context->PaletteData;
	size = s ? s->own_size : context->PaletteSize;
	if (start < 0 || count < 0 || start + count > size)
	{
		GLFlagError(context, 1, GL_INVALID_VALUE);
		return;
	}
	if (pal == NULL) { GLFlagError(context, 1, GL_INVALID_OPERATION); return; }

	tex_PaletteStore(pal + 4 * start, count, data, format, type,
	                 s ? s->own_format : context->PaletteFormat);
	if (s == NULL)
		tex_PalExpandShared(context);
	else if (tex_PalOwnInEffect(context, s))
		tex_PalExpand(context, name);
}

/* One component, 0..255, written as `type` at element n, by GL's conversions:
 * unsigned c * (2^b - 1) / 255, signed rounded from ((2^b - 1) f - 1) / 2. */
static void tex_PalettePut(GLvoid *dst, GLenum type, int n, GLubyte c)
{
	switch (type)
	{
		case GL_UNSIGNED_BYTE:  ((GLubyte *)dst)[n]  = c;                                      break;
		case GL_BYTE:           ((GLubyte *)dst)[n]  = (GLubyte)(c >> 1);                      break;
		case GL_UNSIGNED_SHORT: ((GLushort *)dst)[n] = (GLushort)(c * 257u);                   break;
		case GL_SHORT:          ((GLshort *)dst)[n]  = (GLshort)((c * 257u) >> 1);             break;
		case GL_UNSIGNED_INT:   ((GLuint *)dst)[n]   = c * 16843009u;                          break;
		case GL_INT:            ((GLint *)dst)[n]    = (GLint)((c * 16843009u) >> 1);          break;
		case GL_FLOAT:          ((GLfloat *)dst)[n]  = (GLfloat)c / 255.0f;                    break;
	}
}

/* Reads the table back in `format`/`type`. Each entry is taken as GL's RGBA
 * for its base format, as glGetTexImage takes a texel: luminance and
 * intensity (L,0,0,1), luminance-alpha (L,0,0,A), alpha (0,0,0,A). A
 * GL_RGBA destination is written A,R,G,B, the order glColorTable reads. */
void GLGetColorTable(GLcontext context, GLenum target, GLenum format, GLenum type, GLvoid *table)
{
	const GLubyte *e;
	int ncomp = tex_PaletteSourceComponents(format);
	int i;
	GLint name, size;
	GLenum pfmt;
	tex_PalSlot *s;

	if (!tex_PaletteTarget(target) || ncomp == 0 || !tex_PaletteTypeAccepted(type))
	{
		GLFlagError(context, 1, GL_INVALID_ENUM);
		return;
	}
	s    = tex_PalOwnFor(context, target, &name);
	e    = s ? s->own : (const GLubyte *)context->PaletteData;
	size = s ? s->own_size : context->PaletteSize;
	pfmt = s ? s->own_format : context->PaletteFormat;
	if (e == NULL || table == NULL)
		return;

	for (i = 0; i < size; i++, e += 4)
	{
		GLubyte r = e[0], g = e[1], b = e[2], a = e[3];
		int k = i * ncomp;

		switch (pfmt)
		{
			case GL_ALPHA:           r = g = b = 0;      break;
			case GL_LUMINANCE:
			case GL_INTENSITY:       g = b = 0; a = 255; break;
			case GL_LUMINANCE_ALPHA: g = b = 0;          break;
		}

		switch (format)
		{
			case GL_RED:   case GL_LUMINANCE: tex_PalettePut(table, type, k, r); break;
			case GL_GREEN: tex_PalettePut(table, type, k, g); break;
			case GL_BLUE:  tex_PalettePut(table, type, k, b); break;
			case GL_ALPHA: tex_PalettePut(table, type, k, a); break;
			case GL_LUMINANCE_ALPHA:
				tex_PalettePut(table, type, k, r);
				tex_PalettePut(table, type, k + 1, a);
				break;
			case GL_RGB:
				tex_PalettePut(table, type, k, r);
				tex_PalettePut(table, type, k + 1, g);
				tex_PalettePut(table, type, k + 2, b);
				break;
			case GL_RGBA:
				tex_PalettePut(table, type, k, a);
				tex_PalettePut(table, type, k + 1, r);
				tex_PalettePut(table, type, k + 2, g);
				tex_PalettePut(table, type, k + 3, b);
				break;
		}
	}
}

/* GL_COLOR_TABLE_FORMAT, _WIDTH and the per-component sizes (8 bits each
 * component the base format has). With no table yet: GL_RGBA, 0 wide. */
static int tex_ColorTableParameter(GLcontext context, GLenum target, GLenum pname, GLint *params)
{
	GLint name;
	tex_PalSlot *s = tex_PalOwnFor(context, target, &name);
	GLint width = s ? s->own_size : context->PaletteSize;
	GLenum base = width ? (s ? s->own_format : (GLenum)context->PaletteFormat) : GL_RGBA;
	int rgb = 0, alpha = 0, lum = 0, inten = 0;

	if (!tex_PaletteTarget(target)) { GLFlagError(context, 1, GL_INVALID_ENUM); return 0; }

	if (width)
		switch (base)
		{
			case GL_ALPHA:           alpha = 8;          break;
			case GL_LUMINANCE:       lum = 8;            break;
			case GL_LUMINANCE_ALPHA: lum = 8; alpha = 8; break;
			case GL_INTENSITY:       inten = 8;          break;
			case GL_RGB:             rgb = 8;            break;
			default:                 rgb = 8; alpha = 8; break;
		}

	switch (pname)
	{
		case GL_COLOR_TABLE_FORMAT:         *params = (GLint)base;              return 1;
		case GL_COLOR_TABLE_WIDTH:          *params = width;                    return 1;
		case GL_COLOR_TABLE_RED_SIZE:
		case GL_COLOR_TABLE_GREEN_SIZE:
		case GL_COLOR_TABLE_BLUE_SIZE:      *params = rgb;                      return 1;
		case GL_COLOR_TABLE_ALPHA_SIZE:     *params = alpha;                    return 1;
		case GL_COLOR_TABLE_LUMINANCE_SIZE: *params = lum;                      return 1;
		case GL_COLOR_TABLE_INTENSITY_SIZE: *params = inten;                    return 1;
	}
	GLFlagError(context, 1, GL_INVALID_ENUM);
	return 0;
}

void GLGetColorTableParameteriv(GLcontext context, GLenum target, GLenum pname, GLint *params)
{
	(void)tex_ColorTableParameter(context, target, pname, params);
}

void GLGetColorTableParameterfv(GLcontext context, GLenum target, GLenum pname, GLfloat *params)
{
	GLint v;

	if (tex_ColorTableParameter(context, target, pname, &v))
		*params = (GLfloat)v;
}

/*
 * Out-of-range units are refused, explicitly rather than through a bare
 * GLFlagError, which compiles to nothing under GL_NOERRORCHECK and would
 * store ANY value. The bound is EXCLUSIVE and is MGL_TEXUNITS, the four units
 * GL_MAX_TEXTURE_UNITS_ARB answers: units 0 and 1's state is in the
 * MAX_TEXUNIT-entry arrays (Texture2D_State, TexEnv ...), units 2 and 3's in
 * TexUnit[], and everything that takes the active unit goes through the
 * tex_Unit* accessors, so no array is indexed past its end.
 */
void GLActiveTextureARB(GLcontext context, GLenum unit)
{
    if (unit < GL_TEXTURE0_ARB || unit >= GL_TEXTURE0_ARB + MGL_TEXUNITS)
    {
        GLFlagError(context, 1, GL_INVALID_ENUM);
        return;
    }

    context->ActiveTexture = unit - GL_TEXTURE0_ARB;
}
