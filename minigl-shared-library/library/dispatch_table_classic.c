#define MINIGL_LIBRARY_BUILD 1
#include <exec/types.h>
#include <libraries/minigl_dispatch.h>
#include "context_access.h"
#include "texture_parameter.h"

/* Present in backend archives but not declared by every historical header. */
extern void MGLLockMode(GLcontext context, GLenum lockMode);
extern void mglChooseNumberOfBuffers(int number);
extern void mglChooseVertexBufferSize(int size);
extern void mglChooseWindowMode(GLboolean flag);
extern void mglProposeCloseDesktop(GLboolean closeme);

/* Functions added by PiStorm3D but not present in Classic MiniGL. */
static void ClassicStub_GLColorMask(GLcontext context, GLboolean red, GLboolean green, GLboolean blue, GLboolean alpha) { (void)0; }
static void ClassicStub_MGLClearPointer(GLcontext context) { (void)0; }
static void * ClassicStub_MGLGetInputWindowHandle(GLcontext context) { return (void *)0; }
static void ClassicStub_MGLSetPointer(GLcontext context) { (void)0; }
static void ClassicStub_mglChooseGuardBand(GLboolean flag) { (void)0; }
static void ClassicStub_mglChooseMtexBufferSize(int size) { (void)0; }
static void ClassicStub_mglChooseTextureBufferSize(int size) { (void)0; }
static GLint ClassicStub_mglGetSupportedScreenModes(MGLScreenModeCallback CallbackFn) { return 0; }
static void ClassicStub_mglProhibitAlphaFallback(GLboolean flag) { (void)0; }
static void ClassicStub_mglProhibitMipMapping(GLboolean flag) { (void)0; }

static void ClassicStub_GLPolygonOffset(GLcontext context, GLfloat factor, GLfloat units)
{
    (void)context; (void)factor; (void)units;
}

/* Classic MiniGL has no GLLineWidth to dispatch to -- the entry point is new
 * in MiniGLV3D (2026-09-12, audit fix 4). Stubbed so the slot exists and the
 * two tables stay the same shape; classic lines stay one pixel wide. */
static void ClassicStub_GLLineWidth(GLcontext context, GLfloat width)
{
    (void)context; (void)width;
}

/* Nor any glTexGenfv (2026-09-12, audit fix 7): Classic's texgen is sphere map
 * only and has no plane equations to set, so there is nothing to forward to.
 * Stubbed to keep the tables the same shape. */
static void ClassicStub_GLTexGenfv(GLcontext context, GLenum coord, GLenum pname, const GLfloat *params)
{
    (void)context; (void)coord; (void)pname; (void)params;
}

/* Classic MiniGL has neither framebuffer-to-texture copy (2026-09-12,
 * audit fix 9), so both stub out and its textures stay upload-only. */
static void ClassicStub_GLCopyTexImage2D(GLcontext context, GLenum target, GLint level, GLenum internalformat, GLint x, GLint y, GLsizei width, GLsizei height, GLint border)
{
    (void)context; (void)target; (void)level; (void)internalformat;
    (void)x; (void)y; (void)width; (void)height; (void)border;
}

static void ClassicStub_GLCopyTexSubImage2D(GLcontext context, GLenum target, GLint level, GLint xoffset, GLint yoffset, GLint x, GLint y, GLsizei width, GLsizei height)
{
    (void)context; (void)target; (void)level; (void)xoffset; (void)yoffset;
    (void)x; (void)y; (void)width; (void)height;
}

/* Nor the eleven entry points of GL 1.1 audit item 10 (2026-09-12). Classic's
 * own header, mgl_classic/gl.h, has the same shape MiniGLV3D's had: live
 * macros over commented-out prototypes, GLGetPointerv's alone left live.
 * The Classic library is not in this tree, so these follow its header and
 * stub out rather than name symbols its link may not have.
 *
 * The three that hand information back answer deterministically rather than
 * leaving the caller's memory as it was: no pointer, one zero, and
 * "resident". Classic cannot know residency, and saying resident asks the
 * caller to do nothing, where "not resident" could send it re-uploading its
 * textures. */
static GLboolean ClassicStub_GLAreTexturesResident(GLcontext context, GLsizei n, const GLuint *textures, GLboolean *residences)
{
    (void)context; (void)n; (void)textures; (void)residences;
    return GL_TRUE;
}

static void ClassicStub_GLEdgeFlag(GLcontext context, GLboolean flag) { (void)context; (void)flag; }
static void ClassicStub_GLEdgeFlagPointer(GLcontext context, GLsizei stride, const GLvoid *pointer) { (void)context; (void)stride; (void)pointer; }
static void ClassicStub_GLEdgeFlagv(GLcontext context, const GLboolean *flag) { (void)context; (void)flag; }

static void ClassicStub_GLGetDoublev(GLcontext context, GLenum pname, GLdouble *params)
{
    (void)context; (void)pname;
    if (params) params[0] = 0.0;
}

static void ClassicStub_GLGetPointerv(GLcontext context, GLenum pname, GLvoid **params)
{
    (void)context; (void)pname;
    if (params) *params = (GLvoid *)0;
}

static void ClassicStub_GLIndexi(GLcontext context, GLint c) { (void)context; (void)c; }
static void ClassicStub_GLIndexiv(GLcontext context, const GLint *c) { (void)context; (void)c; }
static void ClassicStub_GLIndexPointer(GLcontext context, GLenum type, GLsizei stride, const GLvoid *pointer) { (void)context; (void)type; (void)stride; (void)pointer; }
static void ClassicStub_GLPrioritizeTextures(GLcontext context, GLsizei n, const GLuint *textures, const GLclampf *priorities) { (void)context; (void)n; (void)textures; (void)priorities; }
static void ClassicStub_GLReadBuffer(GLcontext context, GLenum mode) { (void)context; (void)mode; }
/* Classic MiniGL has no way to render into a caller-supplied window: it owns
 * its own Warp3D display. Answer NULL so a host can detect the refusal and fall
 * back, rather than getting a context that draws nowhere. (2026-09-20) */
static void * ClassicStub_MGLCreateContextFromWindow(struct Window *window) { (void)window; return NULL; }
static void * ClassicStub_MGLCreateContextFromBitMap(struct BitMap *bitmap) { (void)bitmap; return NULL; }

/* Appended 2026-09-08. Classic MiniGL has GLInterleavedArrays but none of the
 * other three (no ARB multitexture client state, no glIsTexture, and
 * mglChooseZBufferDepth is a MiniGLV3D-only API), so they are stubbed. */
static void ClassicStub_GLClientActiveTextureARB(GLcontext context, GLenum unit) { (void)context; (void)unit; }
static void ClassicStub_GLMultiDrawArrays(GLcontext context, GLenum mode, const GLint *first, const GLsizei *count, GLsizei primcount) { (void)context; (void)mode; (void)first; (void)count; (void)primcount; }
static GLboolean ClassicStub_GLIsTexture(GLcontext context, GLuint texture) { (void)context; (void)texture; return GL_FALSE; }
static void ClassicStub_mglChooseZBufferDepth(int bits) { (void)bits; }

/* Appended 2026-09-08. Classic MiniGL has neither glBlendEquation nor
 * glBlendFuncSeparate (verified against mgl_classic/gl.h), so both stub out.
 * Silently ignoring them degrades to plain ADD blending with the colour
 * factors on both channels -- which is exactly what Classic already does. */
static void ClassicStub_GLBlendEquation(GLcontext context, GLenum mode) { (void)context; (void)mode; }
static void ClassicStub_GLBlendFuncSeparate(GLcontext context, GLenum srcRGB, GLenum dstRGB, GLenum srcAlpha, GLenum dstAlpha)
{
    (void)srcAlpha; (void)dstAlpha;
    /* Best effort: apply the RGB pair through the API Classic does have,
     * rather than dropping the call entirely. */
    GLBlendFunc(context, srcRGB, dstRGB);
}
/* Stub bodies for the 47 entries appended for 28.0. Base MiniGL has no
 * lighting, no display lists, no GLU quadrics and no GLUT at all. */
static void ClassicStub_GLLightf(GLcontext context, GLenum light, GLenum pname, GLfloat param) { (void)context; (void)light; (void)pname; (void)param; }
static void ClassicStub_GLLightfv(GLcontext context, GLenum light, GLenum pname, const GLfloat *params) { (void)context; (void)light; (void)pname; (void)params; }
static void ClassicStub_GLMaterialf(GLcontext context, GLenum face, GLenum pname, GLfloat param) { (void)context; (void)face; (void)pname; (void)param; }
static void ClassicStub_GLMaterialfv(GLcontext context, GLenum face, GLenum pname, const GLfloat *params) { (void)context; (void)face; (void)pname; (void)params; }
static void ClassicStub_GLLightModelf(GLcontext context, GLenum pname, GLfloat param) { (void)context; (void)pname; (void)param; }
static void ClassicStub_GLLightModelfv(GLcontext context, GLenum pname, const GLfloat *params) { (void)context; (void)pname; (void)params; }
static void ClassicStub_GLGetLightfv(GLcontext context, GLenum light, GLenum pname, GLfloat *params) { (void)context; (void)light; (void)pname; (void)params; }
static void ClassicStub_GLGetMaterialfv(GLcontext context, GLenum face, GLenum pname, GLfloat *params) { (void)context; (void)face; (void)pname; (void)params; }
static GLuint ClassicStub_GLGenLists(GLcontext context, GLsizei range) { (void)context; (void)range; return 0; }
static void ClassicStub_GLDeleteLists(GLcontext context, GLuint list, GLsizei range) { (void)context; (void)list; (void)range; }
static GLboolean ClassicStub_GLIsList(GLcontext context, GLuint list) { (void)context; (void)list; return GL_FALSE; }
static void ClassicStub_GLNewList(GLcontext context, GLuint list, GLenum mode) { (void)context; (void)list; (void)mode; }
static void ClassicStub_GLEndList(GLcontext context) { (void)context; }
static void ClassicStub_GLCallList(GLcontext context, GLuint list) { (void)context; (void)list; }
static GLint ClassicStub_GLUBuild2DMipmaps(GLcontext context, GLenum target, GLint internalFormat, GLsizei width, GLsizei height, GLenum format, GLenum type, const GLvoid *data) { (void)context; (void)target; (void)internalFormat; (void)width; (void)height; (void)format; (void)type; (void)data; return 0; }
static const GLubyte * ClassicStub_GLUErrorString(GLenum errCode) { (void)errCode; return NULL; }
static GLUquadricObj * ClassicStub_GLUNewQuadric(void) { return NULL; }
static void ClassicStub_GLUDeleteQuadric(GLUquadricObj *q) { (void)q; }
static void ClassicStub_GLUQuadricNormals(GLUquadricObj *q, GLenum normals) { (void)q; (void)normals; }
static void ClassicStub_GLUQuadricTexture(GLUquadricObj *q, GLboolean textureCoords) { (void)q; (void)textureCoords; }
static void ClassicStub_GLUQuadricDrawStyle(GLUquadricObj *q, GLenum drawStyle) { (void)q; (void)drawStyle; }
static void ClassicStub_GLUQuadricOrientation(GLUquadricObj *q, GLenum orientation) { (void)q; (void)orientation; }
static void ClassicStub_GLUCylinder(GLUquadricObj *q, GLdouble base, GLdouble top, GLdouble height, GLint slices, GLint stacks) { (void)q; (void)base; (void)top; (void)height; (void)slices; (void)stacks; }
static void ClassicStub_GLUSphere(GLUquadricObj *q, GLdouble radius, GLint slices, GLint stacks) { (void)q; (void)radius; (void)slices; (void)stacks; }
static void ClassicStub_GLUDisk(GLUquadricObj *q, GLdouble inner, GLdouble outer, GLint slices, GLint loops) { (void)q; (void)inner; (void)outer; (void)slices; (void)loops; }
static void ClassicStub_GLUTInit(int *argcp, char **argv) { (void)argcp; (void)argv; }
static void ClassicStub_GLUTInitDisplayMode(unsigned int mode) { (void)mode; }
static void ClassicStub_GLUTInitWindowSize(int width, int height) { (void)width; (void)height; }
static void ClassicStub_GLUTInitWindowPosition(int x, int y) { (void)x; (void)y; }
static int ClassicStub_GLUTCreateWindow(const char *title) { (void)title; return 0; }
static void ClassicStub_GLUTMainLoop(void) { }
static void ClassicStub_GLUTDisplayFunc(void (*func)(void)) { (void)func; }
static void ClassicStub_GLUTIdleFunc(void (*func)(void)) { (void)func; }
static void ClassicStub_GLUTKeyboardFunc(void (*func)(unsigned char key, int x, int y)) { (void)func; }
static void ClassicStub_GLUTReshapeFunc(void (*func)(int width, int height)) { (void)func; }
static void ClassicStub_GLUTSwapBuffers(void) { }
static void ClassicStub_GLUTPostRedisplay(void) { }
static int ClassicStub_GLUTGet(GLenum state) { (void)state; return 0; }
static void ClassicStub_GLUTGameModeString(const char *string) { (void)string; }
static int ClassicStub_GLUTEnterGameMode(void) { return 0; }
static void ClassicStub_GLUTLeaveGameMode(void) { }
static int ClassicStub_GLUTGameModeGet(GLenum query) { (void)query; return 0; }
static void ClassicStub_GLUTSolidCube(GLdouble size) { (void)size; }
static void ClassicStub_GLUTSolidSphere(GLdouble radius, GLint slices, GLint stacks) { (void)radius; (void)slices; (void)stacks; }
static void ClassicStub_GLUTSolidCone(GLdouble base, GLdouble height, GLint slices, GLint stacks) { (void)base; (void)height; (void)slices; (void)stacks; }
static void ClassicStub_GLUTSolidTorus(GLdouble innerRadius, GLdouble outerRadius, GLint sides, GLint rings) { (void)innerRadius; (void)outerRadius; (void)sides; (void)rings; }
static void ClassicStub_GLUTSolidDodecahedron(void) { }
static void ClassicStub_GLNormalPointer(GLcontext context, GLenum type, GLsizei stride, const GLvoid *pointer) { }
static void ClassicStub_GLUQuadricCallback(GLUquadricObj *q, GLenum which, MGLUfuncptr fn) { (void)q; (void)which; (void)fn; }
static void ClassicStub_GLColorMaterial(GLcontext context, GLenum face, GLenum mode) { (void)context; (void)face; (void)mode; }
static void ClassicStub_GLTexEnvfv(GLcontext context, GLenum target, GLenum pname, const GLfloat *params) { (void)context; (void)target; (void)pname; (void)params; }
static void ClassicStub_GLNormal3fv(GLcontext context, GLfloat *n) { (void)context; (void)n; }


/* Slots 233-236 for a backend without the vector setters and the queries
 * (the classic table): the setters take the first value as slots 215 and
 * glTexParameteri do, so a four-value parameter is refused there; the
 * queries answer GL_INVALID_ENUM and leave params alone. */
static void Dispatch_GLTexParameterfvFirst(GLcontext context, GLenum target, GLenum pname, const GLfloat *params)
{
    Dispatch_GLTexParameterf(context, target, pname, params[0]);
}

static void Dispatch_GLTexParameterivFirst(GLcontext context, GLenum target, GLenum pname, const GLint *params)
{
    GLTexParameteri(context, target, pname, params[0]);
}

static void Dispatch_GLGetTexParameterfvNone(GLcontext context, GLenum target, GLenum pname, GLfloat *params)
{
    (void)target; (void)pname; (void)params;
    GLFlagError(context, 1, GL_INVALID_ENUM);
}

static void Dispatch_GLGetTexParameterivNone(GLcontext context, GLenum target, GLenum pname, GLint *params)
{
    (void)target; (void)pname; (void)params;
    GLFlagError(context, 1, GL_INVALID_ENUM);
}

/* Slots 237-251, GL_ARB_vertex_blend and GL_ARB_matrix_palette: no classic
 * backend has them (its GL_EXTENSIONS names neither), so they do nothing --
 * a NULL slot would be a jump to address 0 for a client built against the
 * 251-slot header. */
static void ClassicStub_GLWeightbvARB(GLcontext context, GLint size, const GLbyte *weights)
{
    (void)context; (void)size; (void)weights;
}

static void ClassicStub_GLWeightsvARB(GLcontext context, GLint size, const GLshort *weights)
{
    (void)context; (void)size; (void)weights;
}

static void ClassicStub_GLWeightivARB(GLcontext context, GLint size, const GLint *weights)
{
    (void)context; (void)size; (void)weights;
}

static void ClassicStub_GLWeightfvARB(GLcontext context, GLint size, const GLfloat *weights)
{
    (void)context; (void)size; (void)weights;
}

static void ClassicStub_GLWeightdvARB(GLcontext context, GLint size, const GLdouble *weights)
{
    (void)context; (void)size; (void)weights;
}

static void ClassicStub_GLWeightubvARB(GLcontext context, GLint size, const GLubyte *weights)
{
    (void)context; (void)size; (void)weights;
}

static void ClassicStub_GLWeightusvARB(GLcontext context, GLint size, const GLushort *weights)
{
    (void)context; (void)size; (void)weights;
}

static void ClassicStub_GLWeightuivARB(GLcontext context, GLint size, const GLuint *weights)
{
    (void)context; (void)size; (void)weights;
}

static void ClassicStub_GLWeightPointerARB(GLcontext context, GLint size, GLenum type, GLsizei stride, const GLvoid *pointer)
{
    (void)context; (void)size; (void)type; (void)stride; (void)pointer;
}

static void ClassicStub_GLVertexBlendARB(GLcontext context, GLint count)
{
    (void)context; (void)count;
}

static void ClassicStub_GLCurrentPaletteMatrixARB(GLcontext context, GLint index)
{
    (void)context; (void)index;
}

static void ClassicStub_GLMatrixIndexubvARB(GLcontext context, GLint size, const GLubyte *indices)
{
    (void)context; (void)size; (void)indices;
}

static void ClassicStub_GLMatrixIndexusvARB(GLcontext context, GLint size, const GLushort *indices)
{
    (void)context; (void)size; (void)indices;
}

static void ClassicStub_GLMatrixIndexuivARB(GLcontext context, GLint size, const GLuint *indices)
{
    (void)context; (void)size; (void)indices;
}

static void ClassicStub_GLMatrixIndexPointerARB(GLcontext context, GLint size, GLenum type, GLsizei stride, const GLvoid *pointer)
{
    (void)context; (void)size; (void)type; (void)stride; (void)pointer;
}

/* Slots 206-214 and 216-232, buffer and framebuffer objects: no classic
 * backend has them (its GL_EXTENSIONS names neither), so they answer "none":
 * no object, nothing mapped, an unsupported framebuffer, name 0 for every
 * name asked for. A NULL slot would be a jump to address 0 for a client
 * built against the 31.x header. */
static void ClassicStub_GLGenBuffers(GLcontext context, GLsizei n, GLuint *buffers)
{
    GLsizei i;

    (void)context;
    for (i = 0; i < n; i++)
        buffers[i] = 0;
}

static void ClassicStub_GLDeleteBuffers(GLcontext context, GLsizei n, const GLuint *buffers)
{
    (void)context; (void)n; (void)buffers;
}

static GLboolean ClassicStub_GLIsBuffer(GLcontext context, GLuint buffer)
{
    (void)context; (void)buffer;
    return GL_FALSE;
}

static void ClassicStub_GLBindBuffer(GLcontext context, GLenum target, GLuint buffer)
{
    (void)context; (void)target; (void)buffer;
}

static void ClassicStub_GLBufferData(GLcontext context, GLenum target, GLsizeiptr size, const GLvoid *data, GLenum usage)
{
    (void)context; (void)target; (void)size; (void)data; (void)usage;
}

static void ClassicStub_GLBufferSubData(GLcontext context, GLenum target, GLintptr offset, GLsizeiptr size, const GLvoid *data)
{
    (void)context; (void)target; (void)offset; (void)size; (void)data;
}

static void ClassicStub_GLGetBufferParameteriv(GLcontext context, GLenum target, GLenum pname, GLint *params)
{
    (void)context; (void)target; (void)pname; (void)params;
}

static GLvoid * ClassicStub_GLMapBuffer(GLcontext context, GLenum target, GLenum access)
{
    (void)context; (void)target; (void)access;
    return NULL;
}

static GLboolean ClassicStub_GLUnmapBuffer(GLcontext context, GLenum target)
{
    (void)context; (void)target;
    return GL_FALSE;
}

static GLboolean ClassicStub_GLIsRenderbuffer(GLcontext context, GLuint renderbuffer)
{
    (void)context; (void)renderbuffer;
    return GL_FALSE;
}

static void ClassicStub_GLBindRenderbuffer(GLcontext context, GLenum target, GLuint renderbuffer)
{
    (void)context; (void)target; (void)renderbuffer;
}

static void ClassicStub_GLDeleteRenderbuffers(GLcontext context, GLsizei n, const GLuint *renderbuffers)
{
    (void)context; (void)n; (void)renderbuffers;
}

static void ClassicStub_GLGenRenderbuffers(GLcontext context, GLsizei n, GLuint *renderbuffers)
{
    GLsizei i;

    (void)context;
    for (i = 0; i < n; i++)
        renderbuffers[i] = 0;
}

static void ClassicStub_GLRenderbufferStorage(GLcontext context, GLenum target, GLenum internalformat, GLsizei width, GLsizei height)
{
    (void)context; (void)target; (void)internalformat; (void)width; (void)height;
}

static void ClassicStub_GLGetRenderbufferParameteriv(GLcontext context, GLenum target, GLenum pname, GLint *params)
{
    (void)context; (void)target; (void)pname; (void)params;
}

static GLboolean ClassicStub_GLIsFramebuffer(GLcontext context, GLuint framebuffer)
{
    (void)context; (void)framebuffer;
    return GL_FALSE;
}

static void ClassicStub_GLBindFramebuffer(GLcontext context, GLenum target, GLuint framebuffer)
{
    (void)context; (void)target; (void)framebuffer;
}

static void ClassicStub_GLDeleteFramebuffers(GLcontext context, GLsizei n, const GLuint *framebuffers)
{
    (void)context; (void)n; (void)framebuffers;
}

static void ClassicStub_GLGenFramebuffers(GLcontext context, GLsizei n, GLuint *framebuffers)
{
    GLsizei i;

    (void)context;
    for (i = 0; i < n; i++)
        framebuffers[i] = 0;
}

static GLenum ClassicStub_GLCheckFramebufferStatus(GLcontext context, GLenum target)
{
    (void)context; (void)target;
    return GL_FRAMEBUFFER_UNSUPPORTED_EXT;
}

static void ClassicStub_GLFramebufferTexture1D(GLcontext context, GLenum target, GLenum attachment, GLenum textarget, GLuint texture, GLint level)
{
    (void)context; (void)target; (void)attachment; (void)textarget; (void)texture; (void)level;
}

static void ClassicStub_GLFramebufferTexture2D(GLcontext context, GLenum target, GLenum attachment, GLenum textarget, GLuint texture, GLint level)
{
    (void)context; (void)target; (void)attachment; (void)textarget; (void)texture; (void)level;
}

static void ClassicStub_GLFramebufferTexture3D(GLcontext context, GLenum target, GLenum attachment, GLenum textarget, GLuint texture, GLint level, GLint zoffset)
{
    (void)context; (void)target; (void)attachment; (void)textarget; (void)texture; (void)level; (void)zoffset;
}

static void ClassicStub_GLFramebufferRenderbuffer(GLcontext context, GLenum target, GLenum attachment, GLenum renderbuffertarget, GLuint renderbuffer)
{
    (void)context; (void)target; (void)attachment; (void)renderbuffertarget; (void)renderbuffer;
}

static void ClassicStub_GLGetFramebufferAttachmentParameteriv(GLcontext context, GLenum target, GLenum attachment, GLenum pname, GLint *params)
{
    (void)context; (void)target; (void)attachment; (void)pname; (void)params;
}

static void ClassicStub_GLGenerateMipmap(GLcontext context, GLenum target)
{
    (void)context; (void)target;
}

/* Slots 252-270: stencil and accumulation state, glDrawRangeElements, the
 * colour sub-table and its queries, the pixel rectangles, compressed and 3D
 * textures. They do nothing here, except glDrawRangeElements, which is
 * glDrawElements with a range hint -- a NULL slot would be a jump to address
 * 0 for a client built against the 270-slot header. */
static void ClassicStub_GLStencilFunc(GLcontext context, GLenum func, GLint ref, GLuint mask)
{
    (void)context; (void)func; (void)ref; (void)mask;
}

static void ClassicStub_GLStencilOp(GLcontext context, GLenum fail, GLenum zfail, GLenum zpass)
{
    (void)context; (void)fail; (void)zfail; (void)zpass;
}

static void ClassicStub_GLStencilMask(GLcontext context, GLuint mask)
{
    (void)context; (void)mask;
}

static void ClassicStub_GLClearStencil(GLcontext context, GLint s)
{
    (void)context; (void)s;
}

static void ClassicStub_GLAccum(GLcontext context, GLenum op, GLfloat value)
{
    (void)context; (void)op; (void)value;
}

static void ClassicStub_GLClearAccum(GLcontext context, GLfloat red, GLfloat green, GLfloat blue, GLfloat alpha)
{
    (void)context; (void)red; (void)green; (void)blue; (void)alpha;
}

static void ClassicStub_GLDrawRangeElements(GLcontext context, GLenum mode, GLuint start, GLuint end, GLsizei count, GLenum type, const GLvoid *indices)
{
    (void)start; (void)end;
    GLDrawElements(context, mode, count, type, indices);
}

static void ClassicStub_GLColorSubTable(GLcontext context, GLenum target, GLsizei start, GLsizei count, GLenum format, GLenum type, const GLvoid *data)
{
    (void)context; (void)target; (void)start; (void)count; (void)format; (void)type; (void)data;
}

static void ClassicStub_GLGetColorTable(GLcontext context, GLenum target, GLenum format, GLenum type, GLvoid *table)
{
    (void)context; (void)target; (void)format; (void)type; (void)table;
}

static void ClassicStub_GLGetColorTableParameteriv(GLcontext context, GLenum target, GLenum pname, GLint *params)
{
    (void)context; (void)target; (void)pname; (void)params;
}

static void ClassicStub_GLGetColorTableParameterfv(GLcontext context, GLenum target, GLenum pname, GLfloat *params)
{
    (void)context; (void)target; (void)pname; (void)params;
}

static void ClassicStub_GLRasterPos4f(GLcontext context, GLfloat x, GLfloat y, GLfloat z, GLfloat w)
{
    (void)context; (void)x; (void)y; (void)z; (void)w;
}

static void ClassicStub_GLDrawPixels(GLcontext context, GLsizei width, GLsizei height, GLenum format, GLenum type, const GLvoid *pixels)
{
    (void)context; (void)width; (void)height; (void)format; (void)type; (void)pixels;
}

static void ClassicStub_GLBitmap(GLcontext context, GLsizei width, GLsizei height, GLfloat xorig, GLfloat yorig, GLfloat xmove, GLfloat ymove, const GLubyte *bitmap)
{
    (void)context; (void)width; (void)height; (void)xorig; (void)yorig; (void)xmove; (void)ymove; (void)bitmap;
}

static void ClassicStub_GLPixelZoom(GLcontext context, GLfloat xfactor, GLfloat yfactor)
{
    (void)context; (void)xfactor; (void)yfactor;
}

static void ClassicStub_GLCompressedTexImage2D(GLcontext context, GLenum target, GLint level, GLenum internalformat, GLsizei width, GLsizei height, GLint border, GLsizei imageSize, const GLvoid *data)
{
    (void)context; (void)target; (void)level; (void)internalformat; (void)width; (void)height; (void)border; (void)imageSize; (void)data;
}

static void ClassicStub_GLCompressedTexSubImage2D(GLcontext context, GLenum target, GLint level, GLint xoffset, GLint yoffset, GLsizei width, GLsizei height, GLenum format, GLsizei imageSize, const GLvoid *data)
{
    (void)context; (void)target; (void)level; (void)xoffset; (void)yoffset; (void)width; (void)height; (void)format; (void)imageSize; (void)data;
}

static void ClassicStub_GLTexImage3D(GLcontext context, GLenum target, GLint level, GLint internalformat, GLsizei width, GLsizei height, GLsizei depth, GLint border, GLenum format, GLenum type, const GLvoid *pixels)
{
    (void)context; (void)target; (void)level; (void)internalformat; (void)width; (void)height; (void)depth; (void)border; (void)format; (void)type; (void)pixels;
}

static void ClassicStub_GLTexSubImage3D(GLcontext context, GLenum target, GLint level, GLint xoffset, GLint yoffset, GLint zoffset, GLsizei width, GLsizei height, GLsizei depth, GLenum format, GLenum type, const GLvoid *pixels)
{
    (void)context; (void)target; (void)level; (void)xoffset; (void)yoffset; (void)zoffset; (void)width; (void)height; (void)depth; (void)format; (void)type; (void)pixels;
}

/* Slots 271-272, user clip planes: no classic backend has them, so a plane
 * changes nothing and reads back as GL's default, (0,0,0,0). */
static void ClassicStub_GLClipPlane(GLcontext context, GLenum plane, const GLdouble *equation)
{
    (void)context; (void)plane; (void)equation;
}

static void ClassicStub_GLGetClipPlane(GLcontext context, GLenum plane, GLdouble *equation)
{
    int i;

    (void)context; (void)plane;
    if (equation)
        for (i = 0; i < 4; i++)
            equation[i] = 0.0;
}

/* Slot 273, the logic op: no classic backend has one, so it changes nothing. */
static void ClassicStub_GLLogicOp(GLcontext context, GLenum opcode)
{
    (void)context; (void)opcode;
}

/* Slots 274-275, the polygon stipple: no classic backend has one, so the
 * pattern set changes nothing and the one read back is GL's initial one,
 * all ones, tightly packed. */
static void ClassicStub_GLPolygonStipple(GLcontext context, const GLubyte *mask)
{
    (void)context; (void)mask;
}

static void ClassicStub_GLGetPolygonStipple(GLcontext context, GLubyte *mask)
{
    int i;

    (void)context;
    if (mask)
        for (i = 0; i < 128; i++)
            mask[i] = 0xFF;
}

const MGLDispatchTable MiniGLDispatchTable = {
    MINIGL_DISPATCH_ABI_VERSION,
    (ULONG)sizeof(MGLDispatchTable),
    MINIGL_BACKEND_FLAG_CLASSIC,
    0,
    &mini_CurrentContext,
    GLActiveTextureARB,
    GLAlphaFunc,
    GLArrayElement,
    GLBegin,
    GLBindTexture,
    GLBlendFunc,
    GLClear,
    GLClearColor,
    GLClearDepth,
    GLColor3fv,
    GLColor3ubv,
    GLColor4f,
    GLColor4fv,
    GLColor4ub,
    GLColor4ubv,
    ClassicStub_GLColorMask,
    GLColorPointer,
    GLColorTable,
    GLCullFace,
    GLDeleteTextures,
    GLDepthFunc,
    GLDepthMask,
    GLDepthRange,
    GLDisableClientState,
    GLDrawArrays,
    GLDrawBuffer,
    GLDrawElements,
    GLEnableClientState,
    GLEnd,
    GLFinish,
    GLFlush,
    GLFogf,
    GLFogfv,
    GLFrontFace,
    GLFrustum,
    GLGenTextures,
    GLGetBooleanv,
    GLGetError,
    GLGetFloatv,
    GLGetIntegerv,
    GLGetString,
    GLHint,
    GLIsEnabled,
    GLLoadIdentity,
    GLLoadMatrixd,
    GLLoadMatrixf,
    GLLockArrays,
    GLMatrixMode,
    GLMultMatrixd,
    GLMultMatrixf,
    GLMultiTexCoord2fARB,
    GLMultiTexCoord2fvARB,
    GLNormal3f,
    GLOrtho,
    GLPixelStorei,
    GLPointSize,
    GLPolygonMode,
    GLPopMatrix,
    GLPushMatrix,
    GLReadPixels,
    GLRotated,
    GLRotatef,
    GLRotatefEXT,
    GLRotatefEXTs,
    GLScaled,
    GLScalef,
    GLScissor,
    GLShadeModel,
    GLTexCoord2f,
    GLTexCoord2fv,
    GLTexCoord4f,
    GLTexCoord4fv,
    GLTexCoordPointer,
    GLTexEnvi,
    GLTexGeni,
    GLTexImage2D,
    GLTexParameteri,
    GLTexSubImage2D,
    GLTranslated,
    GLTranslatef,
    GLULookAt,
    GLUPerspective,
    GLUnlockArrays,
    GLVertex2fv,
    GLVertex3fv,
    GLVertex4f,
    GLVertex4fv,
    GLVertexPointer,
    GLViewport,
    ClassicStub_MGLClearPointer,
    MGLCreateContext,
    MGLCreateContextFromID,
    MGLDeleteContext,
    MGLDrawMultitexBuffer,
    MGLEnableSync,
    MGLExit,
    ClassicStub_MGLGetInputWindowHandle,
    MGLGetWindowHandle,
    MGLIdleFunc,
    MGLKeyFunc,
    MGLLockBack,
    MGLLockDisplay,
    MGLLockMode,
    MGLMainLoop,
    MGLMinTriArea,
    MGLMouseFunc,
    MGLPrintMatrix,
    MGLPrintMatrixStack,
    MGLResizeContext,
    ClassicStub_MGLSetPointer,
    MGLSetState,
    MGLSetZOffset,
    MGLSpecialFunc,
    MGLSwitchDisplay,
    MGLTexMemStat,
    MGLUnlockDisplay,
    MGLWriteShotPPM,
    ClassicStub_mglChooseGuardBand,
    ClassicStub_mglChooseMtexBufferSize,
    mglChooseNumberOfBuffers,
    mglChoosePixelDepth,
    ClassicStub_mglChooseTextureBufferSize,
    mglChooseVertexBufferSize,
    mglChooseWindowMode,
    ClassicStub_mglGetSupportedScreenModes,
    ClassicStub_mglProhibitAlphaFallback,
    ClassicStub_mglProhibitMipMapping,
    mglProposeCloseDesktop,
    ClassicStub_GLPolygonOffset,
    /* --- Published V23 order (2026-09-11), same as the struct (positional init). --- */
    ClassicStub_GLClientActiveTextureARB,
    GLInterleavedArrays,
    ClassicStub_GLMultiDrawArrays,
    ClassicStub_GLBlendEquation,
    ClassicStub_GLBlendFuncSeparate,
    ClassicStub_GLIsTexture,
    ClassicStub_mglChooseZBufferDepth,
    /* --- APPENDED 2026-09-12 (audit fix 4), matching the struct. --- */
    ClassicStub_GLLineWidth,
    /* --- APPENDED 2026-09-12 (audit fix 7). --- */
    ClassicStub_GLTexGenfv,
    /* --- APPENDED 2026-09-12 (audit fix 9), 139 and 140. --- */
    ClassicStub_GLCopyTexImage2D,
    ClassicStub_GLCopyTexSubImage2D,
    /* --- APPENDED 2026-09-12 (audit item 10), 141 to 151. --- */
    ClassicStub_GLAreTexturesResident,
    ClassicStub_GLEdgeFlag,
    ClassicStub_GLEdgeFlagPointer,
    ClassicStub_GLEdgeFlagv,
    ClassicStub_GLGetDoublev,
    ClassicStub_GLGetPointerv,
    ClassicStub_GLIndexi,
    ClassicStub_GLIndexiv,
    ClassicStub_GLIndexPointer,
    ClassicStub_GLPrioritizeTextures,
    ClassicStub_GLReadBuffer,
    ClassicStub_MGLCreateContextFromWindow,
    ClassicStub_MGLCreateContextFromBitMap,

    /* core GL -- fixed-function lighting */
    ClassicStub_GLLightf,
    ClassicStub_GLLightfv,
    ClassicStub_GLMaterialf,
    ClassicStub_GLMaterialfv,
    ClassicStub_GLLightModelf,
    ClassicStub_GLLightModelfv,
    ClassicStub_GLGetLightfv,
    ClassicStub_GLGetMaterialfv,

    /* core GL -- display lists */
    ClassicStub_GLGenLists,
    ClassicStub_GLDeleteLists,
    ClassicStub_GLIsList,
    ClassicStub_GLNewList,
    ClassicStub_GLEndList,
    ClassicStub_GLCallList,

    /* GLU */
    ClassicStub_GLUBuild2DMipmaps,
    ClassicStub_GLUErrorString,
    ClassicStub_GLUNewQuadric,
    ClassicStub_GLUDeleteQuadric,
    ClassicStub_GLUQuadricNormals,
    ClassicStub_GLUQuadricTexture,
    ClassicStub_GLUQuadricDrawStyle,
    ClassicStub_GLUQuadricOrientation,
    ClassicStub_GLUCylinder,
    ClassicStub_GLUSphere,
    ClassicStub_GLUDisk,

    /* GLUT */
    ClassicStub_GLUTInit,
    ClassicStub_GLUTInitDisplayMode,
    ClassicStub_GLUTInitWindowSize,
    ClassicStub_GLUTInitWindowPosition,
    ClassicStub_GLUTCreateWindow,
    ClassicStub_GLUTMainLoop,
    ClassicStub_GLUTDisplayFunc,
    ClassicStub_GLUTIdleFunc,
    ClassicStub_GLUTKeyboardFunc,
    ClassicStub_GLUTReshapeFunc,
    ClassicStub_GLUTSwapBuffers,
    ClassicStub_GLUTPostRedisplay,
    ClassicStub_GLUTGet,
    ClassicStub_GLUTGameModeString,
    ClassicStub_GLUTEnterGameMode,
    ClassicStub_GLUTLeaveGameMode,
    ClassicStub_GLUTGameModeGet,
    ClassicStub_GLUTSolidCube,
    ClassicStub_GLUTSolidSphere,
    ClassicStub_GLUTSolidCone,
    ClassicStub_GLUTSolidTorus,
    ClassicStub_GLUTSolidDodecahedron,
    ClassicStub_GLNormalPointer,
    ClassicStub_GLUQuadricCallback,
    ClassicStub_GLColorMaterial,
    ClassicStub_GLTexEnvfv,
    ClassicStub_GLNormal3fv,
    .GLTexParameterf = Dispatch_GLTexParameterf,
    .GLTexParameterfv = Dispatch_GLTexParameterfvFirst,
    .GLTexParameteriv = Dispatch_GLTexParameterivFirst,
    .GLGetTexParameterfv = Dispatch_GLGetTexParameterfvNone,
    .GLGetTexParameteriv = Dispatch_GLGetTexParameterivNone,
    .GLWeightbvARB = ClassicStub_GLWeightbvARB,
    .GLWeightsvARB = ClassicStub_GLWeightsvARB,
    .GLWeightivARB = ClassicStub_GLWeightivARB,
    .GLWeightfvARB = ClassicStub_GLWeightfvARB,
    .GLWeightdvARB = ClassicStub_GLWeightdvARB,
    .GLWeightubvARB = ClassicStub_GLWeightubvARB,
    .GLWeightusvARB = ClassicStub_GLWeightusvARB,
    .GLWeightuivARB = ClassicStub_GLWeightuivARB,
    .GLWeightPointerARB = ClassicStub_GLWeightPointerARB,
    .GLVertexBlendARB = ClassicStub_GLVertexBlendARB,
    .GLCurrentPaletteMatrixARB = ClassicStub_GLCurrentPaletteMatrixARB,
    .GLMatrixIndexubvARB = ClassicStub_GLMatrixIndexubvARB,
    .GLMatrixIndexusvARB = ClassicStub_GLMatrixIndexusvARB,
    .GLMatrixIndexuivARB = ClassicStub_GLMatrixIndexuivARB,
    .GLMatrixIndexPointerARB = ClassicStub_GLMatrixIndexPointerARB,
    .GLGenBuffers = ClassicStub_GLGenBuffers,
    .GLDeleteBuffers = ClassicStub_GLDeleteBuffers,
    .GLIsBuffer = ClassicStub_GLIsBuffer,
    .GLBindBuffer = ClassicStub_GLBindBuffer,
    .GLBufferData = ClassicStub_GLBufferData,
    .GLBufferSubData = ClassicStub_GLBufferSubData,
    .GLGetBufferParameteriv = ClassicStub_GLGetBufferParameteriv,
    .GLMapBuffer = ClassicStub_GLMapBuffer,
    .GLUnmapBuffer = ClassicStub_GLUnmapBuffer,
    .GLIsRenderbuffer = ClassicStub_GLIsRenderbuffer,
    .GLBindRenderbuffer = ClassicStub_GLBindRenderbuffer,
    .GLDeleteRenderbuffers = ClassicStub_GLDeleteRenderbuffers,
    .GLGenRenderbuffers = ClassicStub_GLGenRenderbuffers,
    .GLRenderbufferStorage = ClassicStub_GLRenderbufferStorage,
    .GLGetRenderbufferParameteriv = ClassicStub_GLGetRenderbufferParameteriv,
    .GLIsFramebuffer = ClassicStub_GLIsFramebuffer,
    .GLBindFramebuffer = ClassicStub_GLBindFramebuffer,
    .GLDeleteFramebuffers = ClassicStub_GLDeleteFramebuffers,
    .GLGenFramebuffers = ClassicStub_GLGenFramebuffers,
    .GLCheckFramebufferStatus = ClassicStub_GLCheckFramebufferStatus,
    .GLFramebufferTexture1D = ClassicStub_GLFramebufferTexture1D,
    .GLFramebufferTexture2D = ClassicStub_GLFramebufferTexture2D,
    .GLFramebufferTexture3D = ClassicStub_GLFramebufferTexture3D,
    .GLFramebufferRenderbuffer = ClassicStub_GLFramebufferRenderbuffer,
    .GLGetFramebufferAttachmentParameteriv = ClassicStub_GLGetFramebufferAttachmentParameteriv,
    .GLGenerateMipmap = ClassicStub_GLGenerateMipmap,
    .GLStencilFunc = ClassicStub_GLStencilFunc,
    .GLStencilOp = ClassicStub_GLStencilOp,
    .GLStencilMask = ClassicStub_GLStencilMask,
    .GLClearStencil = ClassicStub_GLClearStencil,
    .GLAccum = ClassicStub_GLAccum,
    .GLClearAccum = ClassicStub_GLClearAccum,
    .GLDrawRangeElements = ClassicStub_GLDrawRangeElements,
    .GLColorSubTable = ClassicStub_GLColorSubTable,
    .GLGetColorTable = ClassicStub_GLGetColorTable,
    .GLGetColorTableParameteriv = ClassicStub_GLGetColorTableParameteriv,
    .GLGetColorTableParameterfv = ClassicStub_GLGetColorTableParameterfv,
    .GLRasterPos4f = ClassicStub_GLRasterPos4f,
    .GLDrawPixels = ClassicStub_GLDrawPixels,
    .GLBitmap = ClassicStub_GLBitmap,
    .GLPixelZoom = ClassicStub_GLPixelZoom,
    .GLCompressedTexImage2D = ClassicStub_GLCompressedTexImage2D,
    .GLCompressedTexSubImage2D = ClassicStub_GLCompressedTexSubImage2D,
    .GLTexImage3D = ClassicStub_GLTexImage3D,
    .GLTexSubImage3D = ClassicStub_GLTexSubImage3D,
    .GLClipPlane = ClassicStub_GLClipPlane,
    .GLGetClipPlane = ClassicStub_GLGetClipPlane,
    .GLLogicOp = ClassicStub_GLLogicOp,
    .GLPolygonStipple = ClassicStub_GLPolygonStipple,
    .GLGetPolygonStipple = ClassicStub_GLGetPolygonStipple,
};
