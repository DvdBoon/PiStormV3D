/*
 * (C) 2026 Dennis van der Boon
 */

/*
 * Framebuffer objects, between gl/src/fbo.c (objects, attachments,
 * completeness) and the render job that draws into one (context.c).
 * Driver-internal: nothing here is reachable from a library client.
 */

#ifndef MGL_FBO_H
#define MGL_FBO_H

/* What a job needs to draw into a framebuffer object: its size, where the
 * colour and depth images live and how they are tiled, and the tile pools to
 * bin with (0: the context's own, which hold enough tiles). */
typedef struct MGLFboTarget
{
	UWORD     w, h;
	ULONG     color_addr;    /* level 0 of the colour texture */
	UBYTE     color_mf;      /* V3D_MEMORY_FORMAT_* */
	ULONG     color_ub;      /* UIF column height in UIF blocks, else 0 */
	APTR      color_mem;     /* the texture's whole block, for the CPU cache */
	ULONG     color_len;
	GLboolean has_depth;
	ULONG     depth_addr;    /* 4096-aligned, laid out as the window's depth */
	ULONG     ta_addr, ta_size, ts_addr;
} MGLFboTarget;

GLboolean fbo_Target(GLcontext context, struct MGLFramebuffer_t *fb, MGLFboTarget *t);
GLenum    fbo_Status(GLcontext context, struct MGLFramebuffer_t *fb);
void      fbo_SyncDrawSize(GLcontext context);
void      fbo_SyncDrawTarget(GLcontext context);
void      fbo_TextureChanging(GLcontext context, V3DTexture *tex);
void      fbo_TextureDeleted(GLcontext context, GLuint name);
GLboolean fbo_ReadBegin(GLcontext context, GLint x, GLint y, GLsizei w, GLsizei h,
                        UBYTE **base, ULONG *stride);
void      fbo_ReadEnd(GLcontext context, UBYTE *base);
void      fbo_FreeAll(GLcontext context);

/* context.c: render the open job if it draws into a framebuffer object;
 * finish whichever job is open before the draw target changes. */
void      gl_FrameEndFBO(GLcontext context);
void      gl_FrameSuspend(GLcontext context);

#endif /* MGL_FBO_H */
