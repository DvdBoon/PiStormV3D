/*
 * (C) 2026 Dennis van der Boon
 */

/*
 * Framebuffer objects (GL_EXT_framebuffer_object): names, binding,
 * attachments, completeness and queries, and what a render job needs to draw
 * into one (fbo_Target). The job itself is context.c's (gl_FramePresentFBO).
 *
 * - Colour: level 0 of an RGB or RGBA texture, or a colour renderbuffer,
 *   whose storage is a texture of its own. The job stores straight into the
 *   texture's own tiled layout, so the result is sampled as it is.
 * - Depth: a renderbuffer, laid out as the window's depth buffer and in its
 *   precision (mglChooseZBufferDepth). Only the GPU reads it. No stencil.
 * - No Y flip: GL's row 0 is the texture's row 0, which sampling expects.
 * - One job at a time, and it is waited for: binding another framebuffer, or
 *   changing an image the open job draws into, renders that job first.
 * - Names come from glGenFramebuffersEXT/glGenRenderbuffersEXT; binding any
 *   other is GL_INVALID_OPERATION, the rule buffer.c applies to buffers.
 */

#include "sysinc.h"
#include "../../backend/include/v3d_device.h"
#include "../../backend/include/v3d_context.h"
#include "../../backend/include/v3d_frame.h"
#include "../../backend/include/v3d_texture.h"
#include "../../backend/hw/v3d_hw.h"
#include "../../backend/hw/v3d_debug.h"
#include "fbo.h"
#include <stdlib.h>
#include <string.h>

typedef struct MGLRenderbuffer_t
{
	GLuint    name;
	GLboolean bound_once;     /* glIsRenderbufferEXT: an object once bound */
	GLenum    format;         /* as asked; GL_RGBA until storage is given */
	UWORD     w, h;
	UBYTE     depth_bits;     /* 16 or 32 for a depth format, else 0 */
	v3d_mem   mem;            /* depth storage, GPU only */
	ULONG     base;           /* the 4096-aligned image in mem */
	V3DTexture *color;        /* a colour format's storage, never sampled */
} MGLRenderbuffer;

typedef struct
{
	GLenum    type;           /* GL_NONE, GL_TEXTURE or GL_RENDERBUFFER_EXT */
	GLuint    name;
	GLint     level;
} MGLAttachment;

typedef struct MGLFramebuffer_t
{
	GLuint        name;
	GLboolean     bound_once;
	MGLAttachment color, depth, stencil;
	v3d_mem       pool_alloc, pool_state;  /* tile pools of its own, when */
	ULONG         pool_tiles;              /* it has more tiles than the window */
} MGLFramebuffer;

/* ---- names ---- */

static MGLFramebuffer *fb_Get(GLcontext context, GLuint name)
{
	if (name == 0 || name > context->FramebufferSlots)
		return NULL;
	return context->Framebuffers[name - 1];
}

static MGLRenderbuffer *rb_Get(GLcontext context, GLuint name)
{
	if (name == 0 || name > context->RenderbufferSlots)
		return NULL;
	return context->Renderbuffers[name - 1];
}

static V3DTexture *tx_Get(GLcontext context, GLuint name)
{
	if (name == 0 || (GLint)name >= context->textureObjectCount)
		return NULL;
	return context->textureObjects[name];
}

/* One free slot in a table of pointers that grows by doubling; its index, or
 * -1 out of memory. */
static int tab_FreeSlot(void ***tab, GLuint *slots)
{
	GLuint i, grow;
	void **nt;

	for (i = 0; i < *slots; i++)
		if (!(*tab)[i])
			return (int)i;

	grow = *slots ? *slots * 2 : 16;
	nt = (void **)malloc(sizeof(void *) * grow);
	if (!nt)
		return -1;
	memset(nt, 0, sizeof(void *) * grow);
	if (*tab)
	{
		memcpy(nt, *tab, sizeof(void *) * *slots);
		free(*tab);
	}
	*tab = nt;
	i = *slots;
	*slots = grow;
	return (int)i;
}

/* ---- images ---- */

static GLboolean att_IsColorTarget(GLenum attachment)
{
	return attachment == GL_COLOR_ATTACHMENT0_EXT;
}

/* The attachment point named, or NULL with the error flagged: a colour
 * attachment past the one this driver has is GL_INVALID_VALUE, anything else
 * that is not an attachment point GL_INVALID_ENUM. */
static MGLAttachment *att_Point(GLcontext context, MGLFramebuffer *fb, GLenum attachment)
{
	if (att_IsColorTarget(attachment))
		return &fb->color;
	if (attachment == GL_DEPTH_ATTACHMENT_EXT)
		return &fb->depth;
	if (attachment == GL_STENCIL_ATTACHMENT_EXT)
		return &fb->stencil;
	if (attachment > GL_COLOR_ATTACHMENT0_EXT && attachment <= GL_COLOR_ATTACHMENT0_EXT + 15)
		GLFlagError(context, 1, GL_INVALID_VALUE);
	else
		GLFlagError(context, 1, GL_INVALID_ENUM);
	return NULL;
}

/* An attachment's image size; FALSE if it has no image. */
static GLboolean att_Size(GLcontext context, const MGLAttachment *at, UWORD *w, UWORD *h)
{
	if (at->type == GL_TEXTURE)
	{
		V3DTexture *t = tx_Get(context, at->name);
		if (!t || !t->texture_mem.hostptr)
			return GL_FALSE;
		*w = t->width;
		*h = t->height;
		return GL_TRUE;
	}
	if (at->type == GL_RENDERBUFFER_EXT)
	{
		MGLRenderbuffer *r = rb_Get(context, at->name);
		if (!r)
			return GL_FALSE;
		*w = r->w;
		*h = r->h;
		return GL_TRUE;
	}
	return GL_FALSE;
}

/* The colour image's texture: the attached one, or a colour renderbuffer's. */
static V3DTexture *fb_ColorTexture(GLcontext context, MGLFramebuffer *fb)
{
	if (fb->color.type == GL_TEXTURE)
		return tx_Get(context, fb->color.name);
	if (fb->color.type == GL_RENDERBUFFER_EXT)
	{
		MGLRenderbuffer *r = rb_Get(context, fb->color.name);
		return r ? r->color : NULL;
	}
	return NULL;
}

static GLboolean rb_IsDepthFormat(GLenum f)
{
	return f == GL_DEPTH_COMPONENT || f == GL_DEPTH_COMPONENT16 ||
	       f == GL_DEPTH_COMPONENT24 || f == GL_DEPTH_COMPONENT32;
}

static GLboolean rb_IsStencilFormat(GLenum f)
{
	return f == 0x1901 /* GL_STENCIL_INDEX */ || f == GL_STENCIL_INDEX1_EXT ||
	       f == GL_STENCIL_INDEX4_EXT || f == GL_STENCIL_INDEX8_EXT ||
	       f == GL_STENCIL_INDEX16_EXT;
}

/* GL 1.1's colour internal formats with an RGB or RGBA base, which a colour
 * renderbuffer stores as RGBA8. */
static GLboolean rb_IsColorFormat(GLenum f)
{
	switch (f)
	{
		case GL_RGB: case GL_RGBA: case 0x2A10: /* GL_R3_G3_B2 */
		case 0x804F: case 0x8050: case 0x8051: case 0x8052: case 0x8053: case 0x8054:
		case 0x8055: case 0x8056: case 0x8057: case 0x8058: case 0x8059: case 0x805A:
		case 0x805B:   /* GL_RGB4 .. GL_RGBA16 */
			return GL_TRUE;
	}
	return GL_FALSE;
}

/* The RGBA ones of those: GL_RGBA and GL_RGBA2 .. GL_RGBA16. */
static GLboolean rb_HasAlpha(GLenum f)
{
	return f == GL_RGBA || (f >= 0x8055 && f <= 0x805B);
}

GLenum fbo_Status(GLcontext context, MGLFramebuffer *fb)
{
	UWORD w0 = 0, h0 = 0, w, h;
	int n = 0;

	if (fb->color.type == GL_NONE && fb->depth.type == GL_NONE && fb->stencil.type == GL_NONE)
		return GL_FRAMEBUFFER_INCOMPLETE_MISSING_ATTACHMENT_EXT;

	if (fb->color.type != GL_NONE)
	{
		if (!att_Size(context, &fb->color, &w, &h) || !w || !h)
			return GL_FRAMEBUFFER_INCOMPLETE_ATTACHMENT_EXT;
		if (fb->color.type == GL_TEXTURE)
		{
			if (!tx_Get(context, fb->color.name)->color_renderable)
				return GL_FRAMEBUFFER_INCOMPLETE_ATTACHMENT_EXT;
		}
		else if (!rb_IsColorFormat(rb_Get(context, fb->color.name)->format) ||
		         !fb_ColorTexture(context, fb))
			return GL_FRAMEBUFFER_INCOMPLETE_ATTACHMENT_EXT;
		w0 = w; h0 = h; n++;
	}
	if (fb->depth.type != GL_NONE)
	{
		if (!att_Size(context, &fb->depth, &w, &h) || !w || !h ||
		    fb->depth.type != GL_RENDERBUFFER_EXT ||
		    !rb_IsDepthFormat(rb_Get(context, fb->depth.name)->format))
			return GL_FRAMEBUFFER_INCOMPLETE_ATTACHMENT_EXT;
		if (n++ && (w != w0 || h != h0))
			return GL_FRAMEBUFFER_INCOMPLETE_DIMENSIONS_EXT;
		w0 = w; h0 = h;
	}
	if (fb->stencil.type != GL_NONE)
	{
		if (!att_Size(context, &fb->stencil, &w, &h) || !w || !h ||
		    fb->stencil.type != GL_RENDERBUFFER_EXT ||
		    !rb_IsStencilFormat(rb_Get(context, fb->stencil.name)->format))
			return GL_FRAMEBUFFER_INCOMPLETE_ATTACHMENT_EXT;
		if (n++ && (w != w0 || h != h0))
			return GL_FRAMEBUFFER_INCOMPLETE_DIMENSIONS_EXT;
	}

	/* The draw buffer of a framebuffer object is COLOR_ATTACHMENT0. */
	if (fb->color.type == GL_NONE)
		return GL_FRAMEBUFFER_INCOMPLETE_DRAW_BUFFER_EXT;

	/* Complete as GL defines it; what this driver cannot render: a mip level
	 * above 0, stencil. */
	if (fb->color.level != 0 || fb->stencil.type != GL_NONE)
		return GL_FRAMEBUFFER_UNSUPPORTED_EXT;

	return GL_FRAMEBUFFER_COMPLETE_EXT;
}

/* ---- the job's target ---- */

/* Tile pools for w x h: the context's if they hold as many tiles, else the
 * framebuffer's own. FBO jobs are waited for, so none is running on the old
 * pools when they are replaced. */
static GLboolean fb_Pools(GLcontext context, MGLFramebuffer *fb, MGLFboTarget *t)
{
	struct ExecBase* const SysBase = context->device.sysbase;
	V3DContext *b = &context->backend;
	ULONG tiles = (ULONG)((t->w + 63) / 64) * (ULONG)((t->h + 63) / 64);
	ULONG mine  = (ULONG)b->frame.tilesX * (ULONG)b->frame.tilesY;
	v3d_u32 zs, ts, ta, tx, ty;

	t->ta_addr = t->ta_size = t->ts_addr = 0;
	if (tiles <= mine)
		return GL_TRUE;

	if (fb->pool_tiles < tiles)
	{
		if (fb->pool_alloc.hostptr)
			v3d_mem_free(&context->device, &fb->pool_alloc);
		if (fb->pool_state.hostptr)
			v3d_mem_free(&context->device, &fb->pool_state);
		fb->pool_tiles = 0;

		v3d_frame_compute_pool_sizes(t->w, t->h, b->zbuffer_bits, &zs, &ts, &ta, &tx, &ty);
		if (v3d_mem_alloc(&context->device, &fb->pool_alloc, ta + 4096) < 0)
			return GL_FALSE;
		if (v3d_mem_alloc(&context->device, &fb->pool_state, ts + 4096) < 0)
		{
			v3d_mem_free(&context->device, &fb->pool_alloc);
			return GL_FALSE;
		}
		/* MEMF_CLEAR's dirty lines must not be evicted over what the binner
		 * writes; the CPU never touches either again. */
		{
			ULONG len = (ULONG)fb->pool_alloc.size;
			CachePreDMA(fb->pool_alloc.hostptr, &len, 0);
			len = (ULONG)fb->pool_state.size;
			CachePreDMA(fb->pool_state.hostptr, &len, 0);
		}
		fb->pool_tiles = tiles;
	}
	t->ta_addr = V3D_ALIGN_UP((ULONG)fb->pool_alloc.hostptr, 4096);
	t->ta_size = (ULONG)fb->pool_alloc.size - (t->ta_addr - (ULONG)fb->pool_alloc.hostptr);
	t->ts_addr = V3D_ALIGN_UP((ULONG)fb->pool_state.hostptr, 4096);
	return GL_TRUE;
}

GLboolean fbo_Target(GLcontext context, MGLFramebuffer *fb, MGLFboTarget *t)
{
	V3DTexture *tex;

	memset(t, 0, sizeof(*t));
	if (!fb || fbo_Status(context, fb) != GL_FRAMEBUFFER_COMPLETE_EXT)
		return GL_FALSE;

	tex = fb_ColorTexture(context, fb);
	t->w = tex->width;
	t->h = tex->height;

	/* Level 0 where the TMU reads it, with the TMU's UIF column height. */
	t->color_addr = V3D_ALIGN_UP((ULONG)tex->texture_mem.hostptr, 256) + tex->levels[0].offset;
	t->color_mf   = tex->levels[0].tiling_format;
	t->color_ub   = v3d_texture_level0_ub(tex);
	t->color_mem = tex->texture_mem.hostptr;
	t->color_len = (ULONG)tex->texture_mem.size;

	if (fb->depth.type == GL_RENDERBUFFER_EXT)
	{
		MGLRenderbuffer *r = rb_Get(context, fb->depth.name);
		if (!r->base)
			return GL_FALSE;
		t->has_depth  = GL_TRUE;
		t->depth_addr = r->base;
	}

	return fb_Pools(context, fb, t);
}

/* ---- the draw target ---- */

static GLboolean fb_HasDepth(GLcontext context, MGLFramebuffer *fb)
{
	MGLRenderbuffer *r;

	if (fb->depth.type != GL_RENDERBUFFER_EXT)
		return GL_FALSE;
	r = rb_Get(context, fb->depth.name);
	return (r && r->base) ? GL_TRUE : GL_FALSE;
}

/* The Draw* fields only (context.h), for a constructor that has just sized
 * the window's render target. */
void fbo_SyncDrawSize(GLcontext context)
{
	MGLFramebuffer *fb = context->DrawFBO;
	UWORD w = 0, h = 0;

	if (!fb)
	{
		context->DrawWidth    = context->backend.width;
		context->DrawHeight   = context->backend.height;
		context->DrawYScale   = 2.0f;
		context->DrawCPFace   = GL_CCW;
		context->DrawHasDepth = GL_TRUE;
		return;
	}

	if (!att_Size(context, &fb->color, &w, &h))
		att_Size(context, &fb->depth, &w, &h);
	context->DrawWidth    = w ? w : 1;
	context->DrawHeight   = h ? h : 1;
	context->DrawYScale   = -2.0f;
	context->DrawCPFace   = GL_CW;
	context->DrawHasDepth = fb_HasDepth(context, fb);
}

/* The Draw* fields and everything derived from them: the viewport and
 * scissor transforms, whose Y flip and height follow the target, and the
 * depth test as drawing applies it. */
void fbo_SyncDrawTarget(GLcontext context)
{
	fbo_SyncDrawSize(context);
	GLViewport(context, context->ViewportBox[0], context->ViewportBox[1],
	           (GLsizei)context->ViewportBox[2], (GLsizei)context->ViewportBox[3]);
	GLScissor(context, context->ScissorBox[0], context->ScissorBox[1],
	          (GLsizei)context->ScissorBox[2], (GLsizei)context->ScissorBox[3]);
	MGLSetState(context, GL_DEPTH_TEST, context->DepthTest_State);
}

/* Before an image changes: render the open job if it draws into fb. */
static void fb_Changing(GLcontext context, MGLFramebuffer *fb)
{
	if (context->JobFBO == fb)
		gl_FrameEndFBO(context);
}

void fbo_TextureChanging(GLcontext context, V3DTexture *tex)
{
	MGLFramebuffer *fb = context->JobFBO;

	if (!fb || !tex)
		return;
	if (fb->color.type == GL_TEXTURE && tx_Get(context, fb->color.name) == tex)
		gl_FrameEndFBO(context);
}

/* GL: a deleted texture is detached from the BOUND framebuffer only. */
void fbo_TextureDeleted(GLcontext context, GLuint name)
{
	MGLFramebuffer *fb = context->DrawFBO;

	if (!fb || fb->color.type != GL_TEXTURE || fb->color.name != name)
		return;
	fb_Changing(context, fb);
	memset(&fb->color, 0, sizeof(fb->color));
	fbo_SyncDrawTarget(context);
}

/* ---- framebuffers ---- */

void GLGenFramebuffers(GLcontext context, GLsizei n, GLuint *framebuffers)
{
	GLsizei i;

	if (n < 0)
	{
		GLFlagError(context, 1, GL_INVALID_VALUE);
		return;
	}
	if (!framebuffers)
		return;

	for (i = 0; i < n; i++)
	{
		int s = tab_FreeSlot((void ***)&context->Framebuffers, &context->FramebufferSlots);
		MGLFramebuffer *fb = (s < 0) ? NULL : (MGLFramebuffer *)malloc(sizeof(MGLFramebuffer));

		if (!fb)
		{
			GLFlagError(context, 1, GL_OUT_OF_MEMORY);
			while (i < n)
				framebuffers[i++] = 0;
			return;
		}
		memset(fb, 0, sizeof(*fb));
		fb->name = (GLuint)s + 1;
		context->Framebuffers[s] = fb;
		framebuffers[i] = fb->name;
	}
}

GLboolean GLIsFramebuffer(GLcontext context, GLuint framebuffer)
{
	MGLFramebuffer *fb = fb_Get(context, framebuffer);
	return (fb && fb->bound_once) ? GL_TRUE : GL_FALSE;
}

void GLBindFramebuffer(GLcontext context, GLenum target, GLuint framebuffer)
{
	MGLFramebuffer *fb = fb_Get(context, framebuffer);

	if (target != GL_FRAMEBUFFER_EXT)
	{
		GLFlagError(context, 1, GL_INVALID_ENUM);
		return;
	}
	if (context->CurrentPrimitive != GL_BASE || (framebuffer != 0 && !fb))
	{
		GLFlagError(context, 1, GL_INVALID_OPERATION);
		return;
	}
	if (fb)
		fb->bound_once = GL_TRUE;
	if (fb == context->DrawFBO)
		return;

	/* The open job draws into the old target: finish it first. */
	gl_FrameSuspend(context);

	context->DrawFBO = fb;
	context->FramebufferBinding = framebuffer;
	fbo_SyncDrawTarget(context);
}

void GLDeleteFramebuffers(GLcontext context, GLsizei n, const GLuint *framebuffers)
{
	GLsizei i;

	if (n < 0)
	{
		GLFlagError(context, 1, GL_INVALID_VALUE);
		return;
	}
	if (!framebuffers)
		return;

	for (i = 0; i < n; i++)
	{
		MGLFramebuffer *fb = fb_Get(context, framebuffers[i]);

		if (!fb)
			continue;   /* GL: unused names and 0 are silently ignored */
		if (fb == context->DrawFBO)
			GLBindFramebuffer(context, GL_FRAMEBUFFER_EXT, 0);
		if (fb->pool_alloc.hostptr)
			v3d_mem_free(&context->device, &fb->pool_alloc);
		if (fb->pool_state.hostptr)
			v3d_mem_free(&context->device, &fb->pool_state);
		context->Framebuffers[fb->name - 1] = NULL;
		free(fb);
	}
}

GLenum GLCheckFramebufferStatus(GLcontext context, GLenum target)
{
	if (target != GL_FRAMEBUFFER_EXT)
	{
		GLFlagError(context, 1, GL_INVALID_ENUM);
		return 0;
	}
	if (!context->DrawFBO)
		return GL_FRAMEBUFFER_COMPLETE_EXT;
	return fbo_Status(context, context->DrawFBO);
}

/* The checks every attach call shares: the bound framebuffer and its
 * attachment point, or NULL with the error flagged. */
static MGLAttachment *att_ForAttach(GLcontext context, GLenum target, GLenum attachment)
{
	if (target != GL_FRAMEBUFFER_EXT)
	{
		GLFlagError(context, 1, GL_INVALID_ENUM);
		return NULL;
	}
	if (!context->DrawFBO || context->CurrentPrimitive != GL_BASE)
	{
		GLFlagError(context, 1, GL_INVALID_OPERATION);
		return NULL;
	}
	return att_Point(context, context->DrawFBO, attachment);
}

static void att_Set(GLcontext context, MGLAttachment *at, GLenum type, GLuint name, GLint level)
{
	fb_Changing(context, context->DrawFBO);
	at->type  = name ? type : GL_NONE;
	at->name  = name;
	at->level = name ? level : 0;
	fbo_SyncDrawTarget(context);
}

void GLFramebufferTexture2D(GLcontext context, GLenum target, GLenum attachment,
                            GLenum textarget, GLuint texture, GLint level)
{
	MGLAttachment *at = att_ForAttach(context, target, attachment);

	if (!at)
		return;
	if (texture != 0)
	{
		if (textarget >= 0x8515 && textarget <= 0x851A)   /* the six cube faces */
		{
			GLFlagError(context, 1, GL_INVALID_OPERATION);   /* a cube face cannot be attached */
			return;
		}
		if (textarget != GL_TEXTURE_2D)
		{
			GLFlagError(context, 1, GL_INVALID_ENUM);
			return;
		}
		/* A cube map or a 3D texture (V3DTexture.cube, dim3) is not a
		 * GL_TEXTURE_2D texture, and compressed blocks cannot be rendered to. */
		if (!tx_Get(context, texture) || tx_Get(context, texture)->cube ||
		    tx_Get(context, texture)->dim3 || tx_Get(context, texture)->block_bytes)
		{
			GLFlagError(context, 1, GL_INVALID_OPERATION);
			return;
		}
		if (level < 0 || level >= V3D_MAX_MIP_LEVELS)
		{
			GLFlagError(context, 1, GL_INVALID_VALUE);
			return;
		}
	}
	att_Set(context, at, GL_TEXTURE, texture, level);
}

/* No 1D or 3D textures exist here, so the only legal call detaches. */
void GLFramebufferTexture1D(GLcontext context, GLenum target, GLenum attachment,
                            GLenum textarget, GLuint texture, GLint level)
{
	MGLAttachment *at = att_ForAttach(context, target, attachment);

	if (!at)
		return;
	if (texture != 0)
	{
		GLFlagError(context, 1, (textarget != GL_TEXTURE_1D) ? GL_INVALID_ENUM : GL_INVALID_OPERATION);
		return;
	}
	att_Set(context, at, GL_TEXTURE, 0, level);
}

void GLFramebufferTexture3D(GLcontext context, GLenum target, GLenum attachment,
                            GLenum textarget, GLuint texture, GLint level, GLint zoffset)
{
	MGLAttachment *at = att_ForAttach(context, target, attachment);

	(void)zoffset;
	if (!at)
		return;
	if (texture != 0)
	{
		GLFlagError(context, 1, (textarget != GL_TEXTURE_3D) ? GL_INVALID_ENUM : GL_INVALID_OPERATION);
		return;
	}
	att_Set(context, at, GL_TEXTURE, 0, level);
}

void GLFramebufferRenderbuffer(GLcontext context, GLenum target, GLenum attachment,
                               GLenum renderbuffertarget, GLuint renderbuffer)
{
	MGLAttachment *at = att_ForAttach(context, target, attachment);

	if (!at)
		return;
	if (renderbuffertarget != GL_RENDERBUFFER_EXT)
	{
		GLFlagError(context, 1, GL_INVALID_ENUM);
		return;
	}
	if (renderbuffer != 0 && !rb_Get(context, renderbuffer))
	{
		GLFlagError(context, 1, GL_INVALID_OPERATION);
		return;
	}
	att_Set(context, at, GL_RENDERBUFFER_EXT, renderbuffer, 0);
}

void GLGetFramebufferAttachmentParameteriv(GLcontext context, GLenum target, GLenum attachment,
                                           GLenum pname, GLint *params)
{
	MGLAttachment *at = att_ForAttach(context, target, attachment);

	if (!at || !params)
		return;
	if (pname == GL_FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE_EXT)
	{
		*params = (GLint)at->type;
		return;
	}
	if (at->type != GL_NONE && pname == GL_FRAMEBUFFER_ATTACHMENT_OBJECT_NAME_EXT)
	{
		*params = (GLint)at->name;
		return;
	}
	if (at->type == GL_TEXTURE)
	{
		switch (pname)
		{
			case GL_FRAMEBUFFER_ATTACHMENT_TEXTURE_LEVEL_EXT:
				*params = at->level;
				return;
			case GL_FRAMEBUFFER_ATTACHMENT_TEXTURE_CUBE_MAP_FACE_EXT:
			case GL_FRAMEBUFFER_ATTACHMENT_TEXTURE_3D_ZOFFSET_EXT:
				*params = 0;
				return;
		}
	}
	GLFlagError(context, 1, GL_INVALID_ENUM);
}

/* ---- renderbuffers ---- */

void GLGenRenderbuffers(GLcontext context, GLsizei n, GLuint *renderbuffers)
{
	GLsizei i;

	if (n < 0)
	{
		GLFlagError(context, 1, GL_INVALID_VALUE);
		return;
	}
	if (!renderbuffers)
		return;

	for (i = 0; i < n; i++)
	{
		int s = tab_FreeSlot((void ***)&context->Renderbuffers, &context->RenderbufferSlots);
		MGLRenderbuffer *rb = (s < 0) ? NULL : (MGLRenderbuffer *)malloc(sizeof(MGLRenderbuffer));

		if (!rb)
		{
			GLFlagError(context, 1, GL_OUT_OF_MEMORY);
			while (i < n)
				renderbuffers[i++] = 0;
			return;
		}
		memset(rb, 0, sizeof(*rb));
		rb->name = (GLuint)s + 1;
		rb->format = GL_RGBA;
		context->Renderbuffers[s] = rb;
		renderbuffers[i] = rb->name;
	}
}

GLboolean GLIsRenderbuffer(GLcontext context, GLuint renderbuffer)
{
	MGLRenderbuffer *rb = rb_Get(context, renderbuffer);
	return (rb && rb->bound_once) ? GL_TRUE : GL_FALSE;
}

void GLBindRenderbuffer(GLcontext context, GLenum target, GLuint renderbuffer)
{
	MGLRenderbuffer *rb = rb_Get(context, renderbuffer);

	if (target != GL_RENDERBUFFER_EXT)
	{
		GLFlagError(context, 1, GL_INVALID_ENUM);
		return;
	}
	if (renderbuffer != 0 && !rb)
	{
		GLFlagError(context, 1, GL_INVALID_OPERATION);
		return;
	}
	if (rb)
		rb->bound_once = GL_TRUE;
	context->RenderbufferBinding = renderbuffer;
}

/* Whether the bound framebuffer draws from this renderbuffer. */
static GLboolean rb_AttachedToBound(GLcontext context, GLuint name)
{
	MGLFramebuffer *fb = context->DrawFBO;

	if (!fb)
		return GL_FALSE;
	return (fb->color.type   == GL_RENDERBUFFER_EXT && fb->color.name   == name) ||
	       (fb->depth.type   == GL_RENDERBUFFER_EXT && fb->depth.name   == name) ||
	       (fb->stencil.type == GL_RENDERBUFFER_EXT && fb->stencil.name == name);
}

/* Whatever storage it has. Only a framebuffer job uses it, and those are
 * waited for, so it is freed at once. */
static void rb_FreeStorage(GLcontext context, MGLRenderbuffer *rb)
{
	if (rb->mem.hostptr)
		v3d_mem_free(&context->device, &rb->mem);
	if (rb->color)
	{
		v3d_texture_free(&context->device, rb->color);
		free(rb->color);
		rb->color = NULL;
	}
	rb->base = 0;
	rb->depth_bits = 0;
}

void GLDeleteRenderbuffers(GLcontext context, GLsizei n, const GLuint *renderbuffers)
{
	GLsizei i;

	if (n < 0)
	{
		GLFlagError(context, 1, GL_INVALID_VALUE);
		return;
	}
	if (!renderbuffers)
		return;

	for (i = 0; i < n; i++)
	{
		MGLRenderbuffer *rb = rb_Get(context, renderbuffers[i]);

		if (!rb)
			continue;

		/* GL: detached from the BOUND framebuffer only; another keeps the
		 * name, which then names nothing and makes it incomplete. */
		if (rb_AttachedToBound(context, rb->name))
		{
			MGLFramebuffer *fb = context->DrawFBO;

			fb_Changing(context, fb);
			if (fb->color.type == GL_RENDERBUFFER_EXT && fb->color.name == rb->name)
				memset(&fb->color, 0, sizeof(fb->color));
			if (fb->depth.type == GL_RENDERBUFFER_EXT && fb->depth.name == rb->name)
				memset(&fb->depth, 0, sizeof(fb->depth));
			if (fb->stencil.type == GL_RENDERBUFFER_EXT && fb->stencil.name == rb->name)
				memset(&fb->stencil, 0, sizeof(fb->stencil));
			fbo_SyncDrawTarget(context);
		}
		if (context->RenderbufferBinding == rb->name)
			context->RenderbufferBinding = 0;

		rb_FreeStorage(context, rb);
		context->Renderbuffers[rb->name - 1] = NULL;
		free(rb);
	}
}

void GLRenderbufferStorage(GLcontext context, GLenum target, GLenum internalformat,
                           GLsizei width, GLsizei height)
{
	struct ExecBase* const SysBase = context->device.sysbase;
	MGLRenderbuffer *rb = rb_Get(context, context->RenderbufferBinding);
	GLboolean depth = rb_IsDepthFormat(internalformat);

	if (target != GL_RENDERBUFFER_EXT)
	{
		GLFlagError(context, 1, GL_INVALID_ENUM);
		return;
	}
	if (!rb)
	{
		GLFlagError(context, 1, GL_INVALID_OPERATION);
		return;
	}
	if (!depth && !rb_IsStencilFormat(internalformat) && !rb_IsColorFormat(internalformat))
	{
		GLFlagError(context, 1, GL_INVALID_ENUM);
		return;
	}
	if (width < 0 || height < 0 || width > MGL_MAX_TEXTURE_SIZE || height > MGL_MAX_TEXTURE_SIZE)
	{
		GLFlagError(context, 1, GL_INVALID_VALUE);
		return;
	}

	/* The storage goes away under the open job if it draws into it. */
	if (context->JobFBO && rb_AttachedToBound(context, rb->name))
		gl_FrameEndFBO(context);

	rb_FreeStorage(context, rb);
	rb->format = internalformat;
	rb->w = (UWORD)width;
	rb->h = (UWORD)height;

	/* Colour: a texture of its own, RGBA8 as every texture is, an RGB format
	 * reading alpha 1 (no_alpha). Depth: the window's own layout and
	 * precision, which the job's load and store describe the same way
	 * (context.c). Stencil formats are accepted and hold nothing. */
	if (rb_IsColorFormat(internalformat) && width && height)
	{
		V3DTexture *c = (V3DTexture *)malloc(sizeof(V3DTexture));

		if (!c || v3d_texture_alloc(&context->device, c, (v3d_u16)width, (v3d_u16)height) < 0)
		{
			if (c)
				free(c);
			GLFlagError(context, 1, GL_OUT_OF_MEMORY);
			rb->w = rb->h = 0;
		}
		else
		{
			v3d_texture_upload_rgba8(&context->device, c, NULL, 0);
			c->no_alpha = rb_HasAlpha(internalformat) ? 0 : 1;
			c->color_renderable = 1;
			rb->color = c;
		}
	}
	else if (depth && width && height)
	{
		v3d_u32 zs, ts, ta, tx, ty;

		v3d_frame_compute_pool_sizes((v3d_u16)width, (v3d_u16)height, context->backend.zbuffer_bits,
		                             &zs, &ts, &ta, &tx, &ty);
		if (v3d_mem_alloc(&context->device, &rb->mem, zs + 4096) < 0)
		{
			GLFlagError(context, 1, GL_OUT_OF_MEMORY);
			rb->w = rb->h = 0;
		}
		else
		{
			ULONG len = (ULONG)rb->mem.size;
			CachePreDMA(rb->mem.hostptr, &len, 0);
			rb->base = V3D_ALIGN_UP((ULONG)rb->mem.hostptr, 4096);
			rb->depth_bits = (UBYTE)context->backend.zbuffer_bits;
		}
	}

	if (rb_AttachedToBound(context, rb->name))
		fbo_SyncDrawTarget(context);
}

void GLGetRenderbufferParameteriv(GLcontext context, GLenum target, GLenum pname, GLint *params)
{
	MGLRenderbuffer *rb = rb_Get(context, context->RenderbufferBinding);

	if (target != GL_RENDERBUFFER_EXT)
	{
		GLFlagError(context, 1, GL_INVALID_ENUM);
		return;
	}
	if (!rb)
	{
		GLFlagError(context, 1, GL_INVALID_OPERATION);
		return;
	}
	if (!params)
		return;

	switch (pname)
	{
		case GL_RENDERBUFFER_WIDTH_EXT:           *params = rb->w;      return;
		case GL_RENDERBUFFER_HEIGHT_EXT:          *params = rb->h;      return;
		case GL_RENDERBUFFER_INTERNAL_FORMAT_EXT: *params = (GLint)rb->format; return;
		case GL_RENDERBUFFER_RED_SIZE_EXT:
		case GL_RENDERBUFFER_GREEN_SIZE_EXT:
		case GL_RENDERBUFFER_BLUE_SIZE_EXT:       *params = rb->color ? 8 : 0; return;
		case GL_RENDERBUFFER_ALPHA_SIZE_EXT:      *params = (rb->color && !rb->color->no_alpha) ? 8 : 0; return;
		case GL_RENDERBUFFER_STENCIL_SIZE_EXT:    *params = 0;          return;
		case GL_RENDERBUFFER_DEPTH_SIZE_EXT:      *params = rb->depth_bits; return;
	}
	GLFlagError(context, 1, GL_INVALID_ENUM);
}

/* ---- reading the colour image (glReadPixels, glCopyTex*) ---- */

/* The rectangle x,y,w,h (inside the image) of the bound framebuffer's colour
 * image, untiled: RGBA bytes, row 0 = GL's row y. FALSE with the error
 * flagged if there is none to read. */
GLboolean fbo_ReadBegin(GLcontext context, GLint x, GLint y, GLsizei w, GLsizei h,
                        UBYTE **base, ULONG *stride)
{
	MGLFramebuffer *fb = context->DrawFBO;
	MGLFboTarget t;
	V3DTexture *tex;
	UBYTE *buf;

	*base = NULL;
	*stride = 0;
	if (!fb)
		return GL_FALSE;

	/* The open job renders first; it is waited for, and the CPU cache over
	 * the image is invalidated when it ends. */
	gl_FrameEndFBO(context);

	if (!fbo_Target(context, fb, &t))
	{
		GLFlagError(context, 1, GL_INVALID_FRAMEBUFFER_OPERATION_EXT);
		return GL_FALSE;
	}

	if (x < 0 || y < 0 || w <= 0 || h <= 0 || x + w > (GLint)t.w || y + h > (GLint)t.h)
		return GL_FALSE;

	tex = fb_ColorTexture(context, fb);
	buf = (UBYTE *)malloc((ULONG)w * (ULONG)h * 4);
	if (!buf)
	{
		GLFlagError(context, 1, GL_OUT_OF_MEMORY);
		return GL_FALSE;
	}

	/* The box only, from the start of buf, with the column height the store
	 * used. */
	v3d_texture_load_rgba8_level0(tex, (int)x, (int)y, (int)w, (int)h, buf, (v3d_u32)w * 4);

	/* An RGB image reads alpha 1, whatever the job stored. */
	if (tex->no_alpha == V3D_TEXBASE_NOALPHA)
	{
		ULONG i, n = (ULONG)w * (ULONG)h;
		for (i = 0; i < n; i++)
			buf[i * 4 + 3] = 255;
	}

	*base = buf;
	*stride = (ULONG)w * 4;
	return GL_TRUE;
}

void fbo_ReadEnd(GLcontext context, UBYTE *base)
{
	(void)context;
	if (base)
		free(base);
}

/* MGLDeleteContext: every object and both tables. Nothing is drawn any
 * more and every job has been waited for. */
void fbo_FreeAll(GLcontext context)
{
	GLuint i;

	for (i = 0; i < context->FramebufferSlots; i++)
	{
		MGLFramebuffer *fb = context->Framebuffers[i];
		if (!fb)
			continue;
		if (fb->pool_alloc.hostptr)
			v3d_mem_free(&context->device, &fb->pool_alloc);
		if (fb->pool_state.hostptr)
			v3d_mem_free(&context->device, &fb->pool_state);
		free(fb);
	}
	for (i = 0; i < context->RenderbufferSlots; i++)
	{
		MGLRenderbuffer *rb = context->Renderbuffers[i];
		if (!rb)
			continue;
		rb_FreeStorage(context, rb);
		free(rb);
	}
	if (context->Framebuffers)
		free(context->Framebuffers);
	if (context->Renderbuffers)
		free(context->Renderbuffers);
	context->Framebuffers = NULL;
	context->Renderbuffers = NULL;
	context->FramebufferSlots = 0;
	context->RenderbufferSlots = 0;
	context->FramebufferBinding = 0;
	context->RenderbufferBinding = 0;
	context->DrawFBO = NULL;
	context->JobFBO = NULL;
}
