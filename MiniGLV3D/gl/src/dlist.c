/*
 * (C) 2025-2026 Dennis van der Boon
 *
 * Display lists, as CAPTURED VERTEX BATCHES rather than a recorded command
 * stream.
 *
 * WHAT IS CAPTURED. A glBegin/glEnd block inside glNewList..glEndList already
 * accumulates finished vertices in context->VertexBuffer -- GLVertex4f latches the
 * current colour, texture coordinates and normal INDEX into each vertex as it goes.
 * So the whole of a block's per-vertex state is already sitting in one flat array
 * by the time GLEnd is reached, and capturing means copying that array out. Replay
 * points the context's buffers at the copy and runs GLEnd's own path.
 *
 * WHY NOT A COMMAND STREAM. MESA does not record vertices as command nodes either
 * (OPCODE_VERTEX_LIST), and here the reason is measurable: glxsglut scene03's list
 * is a single glBegin(GL_QUADS) block of 127*127*4 = 64,516 vertices. A command
 * stream replays 64,516 glVertex3f calls per frame and hits the same vertex-buffer
 * ceiling on every one. This replays none of them and reuses d_DrawQuads' existing
 * 4-slot flat-colour batching untouched.
 *
 * WHY NOT BAKED GEOMETRY. Nothing is pre-transformed, and that is load-bearing, not
 * laziness. scene06's ship is sphere-mapped: v_GenTexCoords computes its texture
 * coordinates from the modelview in force during CurrentDraw, so a replay under a
 * rotated modelview must recompute them. Storing transformed vertices would freeze
 * the ship's reflection. The same applies to any texgen mode and to fog.
 *
 * THE ONE PIECE OF STATE THAT NEEDS SPECIAL HANDLING IS COLOUR, and it is subtle
 * enough to be worth stating plainly. GLVertex4f latches the CURRENT colour into
 * every vertex, so a naive capture freezes it. But GL says a vertex that set no
 * colour of its own inside the list takes the colour current at EXECUTION time --
 * and scene03 calls glColor4f every frame, outside its list. Frozen colour would
 * pin its terrain to whatever was current when the list was built.
 *
 * So capture checks whether the block's vertex colours are all identical. If they
 * are, the block said nothing about colour and the batch is marked colour-agnostic:
 * replay re-latches the colour current at that moment into the copy. If they
 * differ, the block really did set per-vertex colours and they are replayed as
 * captured. The test costs one O(n) pass at capture, once, and never at replay.
 *
 * SCOPE, stated rather than discovered later:
 *
 *   - Only glBegin/glEnd blocks are recorded. Other GL calls between glNewList and
 *     glEndList EXECUTE IMMEDIATELY and are not replayed. Real GL records most of
 *     them. This is the honest limit of a vertex-batch design and it is what
 *     both of glxsglut's lists need: each contains exactly one glBegin block
 *     and nothing else.
 *     A list whose effect depends on, say, a glBindTexture inside it will not
 *     reproduce that on replay.
 *
 *   - CAPACITY. A capture can only hold what the vertex buffer held. The buffer
 *     grows with the block up to MGL_VB_GROW_MAX (65,536, gl.h), so scene03's
 *     64,516 fits; a longer block is truncated at capture exactly as it would be
 *     when drawn directly, with GL_OUT_OF_MEMORY already flagged by GLVertex4f.
 *
 *   - One list namespace per context. The working state is file-static;
 *     dl_SwapContext saves it into the outgoing context and loads the
 *     incoming one's (see SEVERAL CONTEXTS below).
 * ========================================================================== */

#include "sysinc.h"
#include "../../backend/include/v3d_device.h"
#include "../../backend/include/v3d_texture.h"
#include "../../backend/hw/v3d_debug.h"     /* D() */

#include <mgl/gl.h>
#include <stdlib.h>
#include <string.h>

/*
 * fog.c exports no header, so each caller declares this itself --
 * vertexbuffer_min.c:59 does the same.
 *
 * WORTH KNOWING BEFORE TRUSTING THE CALL BELOW: fog_Set has no observable effect in
 * the current architecture. Its whole body is three stores
 * (backend.fog_enable/fog_start/fog_end from Fog_State/FogStart/FogEnd), and
 * draw.c:3032-3037 performs those same three stores from the same GL state on EVERY
 * draw call -- its comment says "fog_Set's three stores, inline". So the GLEnd call
 * this replay mirrors is already dead weight.
 *
 * It is mirrored anyway, deliberately: if draw.c ever stops doing that inline sync,
 * the direct path and the replay path must not diverge silently. A guarded no-op is
 * cheaper than that class of bug.
 */
extern void fog_Set(GLcontext context);

/*
 * A list entry is a recorded glBegin/glEnd block (DL_OP_BLOCK) or a state call
 * the list recorded, replayed in order: a glColor, glNormal, glWeight or
 * glMatrixIndex outside a block,
 * a glBindTexture, a glCallList (by name: GL binds it at execution, so a list
 * redefined later is the one called), and the pixel rectangle calls
 * glRasterPos, glPixelZoom, glBitmap and glDrawPixels, and glPolygonStipple.
 */
enum { DL_OP_BLOCK = 0, DL_OP_COLOUR, DL_OP_NORMAL, DL_OP_BINDTEXTURE, DL_OP_CALLLIST,
       DL_OP_RASTERPOS, DL_OP_PIXELZOOM, DL_OP_BITMAP, DL_OP_DRAWPIXELS, DL_OP_STIPPLE,
       DL_OP_WEIGHT, DL_OP_INDEX, DL_OP_SKINLOG, DL_OP_SKINEND };

/* GL_MAX_LIST_NESTING: GL's minimum, and a guard against a list calling itself. */
#define DL_MAX_NESTING 64

/* A glWeight (index 0) or glMatrixIndex (1) inside a block a list compiled,
 * with the vertex it preceded. The block is recorded between a DL_OP_SKINLOG
 * holding these and a DL_OP_SKINEND (dl_WrapSkin), so it replays as any other. */
typedef struct
{
    GLuint  at;
    GLint   size;
    GLubyte index;
    GLfloat w[MGL_MAX_VERTEX_UNITS];
    GLuint  m[MGL_MAX_VERTEX_UNITS];
} dl_skin_call;

/* One recorded glBegin/glEnd block, or a recorded state call (op). */
typedef struct
{
    GLenum      primitive;      /* CurrentPrimitive at capture */
    DrawFn      draw;           /* CurrentDraw; NULL for an ArrayElement batch */
    MGLVertex  *verts;
    GLuint      nverts;
    MGLNormal  *norms;          /* the whole NormalBuffer prefix, indices intact */
    GLuint      nnorms;
    GLuint     *elems;          /* non-NULL only for an ArrayElement batch */
    GLboolean   colour_agnostic;/* every captured colour identical -> re-latch */
    GLboolean   realw;          /* context->VBRealW at capture */
    /* Direct replay: a block of a primitive the direct
     * path draws, every vertex with w = 1 and q = 1, can be drawn from a GPU
     * copy of its position, normal and s,t (8 floats a vertex, byte-swapped),
     * made at its first replay. A list never changes, so neither does it. */
    GLboolean   direct_ok;
    GLboolean   gpu_failed;
    v3d_mem     gpu;
    GLuint      gpu_nverts;     /* vertices in the GPU copy: nverts, or 6 a quad */
    /* A block whose vertices all carry one colour the block set itself (a
     * glColor inside it): it keeps that colour, and may still go direct with
     * it as the fixed colour. */
    GLboolean   own_uniform;
    /* A block's vertices before its first glColor: GL gives them the colour
     * current at execution, so the replay re-latches them. 0 for the others. */
    GLuint      first_own;
    /* The same for normals: a block's vertices before its first glNormal take
     * the normal current at execution, through slot 0 of norms (GLBegin moves
     * the current normal there and starts the block's own at 1), which the
     * replay sets. Under GL_COMPILE slot 0 holds whatever was current while
     * compiling: the glNormal before the block was recorded, not run. 0 for
     * the others. */
    GLuint      norm_prefix;
    /* A state call (op != DL_OP_BLOCK): its values. */
    GLubyte     op;
    GLfloat     v[4];           /* DL_OP_COLOUR r,g,b,a; DL_OP_NORMAL x,y,z; DL_OP_RASTERPOS
                                 * x,y,z,w; DL_OP_PIXELZOOM x,y; DL_OP_BITMAP xorig,yorig,xmove,ymove;
                                 * DL_OP_WEIGHT the weights */
    GLuint      name;           /* DL_OP_BINDTEXTURE texture, DL_OP_CALLLIST list;
                                 * DL_OP_WEIGHT, DL_OP_INDEX the size; DL_OP_SKINLOG its calls */
    GLenum      target;         /* DL_OP_BINDTEXTURE; DL_OP_INDEX the indices, a byte each;
                                 * DL_OP_SKINLOG the block's primitive */
    GLubyte     unit;           /* DL_OP_BINDTEXTURE: the unit active when it was compiled */
    /* DL_OP_BITMAP, DL_OP_DRAWPIXELS, DL_OP_STIPPLE: the call's size, format
     * and type, and its image read with the unpack state of compile time,
     * tightly packed (a bitmap or the stipple most significant bit first);
     * NULL for none. */
    GLsizei     px_w, px_h;
    GLenum      px_format, px_type;
    GLboolean   px_swap;        /* GL_UNPACK_SWAP_BYTES at compile time */
    GLubyte    *pixels;         /* DL_OP_SKINLOG: the block's dl_skin_call records */
    /* The normal the GPU copy baked into the prefix vertices (dl_GpuCopy):
     * a lit replay stays direct while the current normal is that one. */
    MGLNormal   gpu_n0;
} dl_batch;

typedef struct
{
    GLboolean   inuse;
    dl_batch   *batch;
    GLuint      count, cap;
} dl_list;

/*
 * Name 0 is reserved by GL and never handed out, so entry 0 of this table is
 * unused and a list name indexes it directly.
 */
static dl_list *s_list;
static GLuint   s_nlist;

static GLuint   s_compiling;    /* list being built, 0 when not compiling */
static int      s_replaying;    /* a glCallList is executing (nesting is GLCallList's own stack) */
static MGLColor s_compile_colour;   /* current colour at glNewList: GL_COMPILE leaves it */
static MGLNormal s_compile_normal;  /* the same for the current normal */
static GLint    s_compile_bind[MGL_TEXUNITS];  /* and the four units' bindings, and the active unit */
static GLint    s_compile_cube[MGL_TEXUNITS];  /* and their cube map bindings (TexUnit[].CubeBinding) */
static GLint    s_compile_3d[MGL_TEXUNITS];    /* and 3D bindings (TexUnit[].Binding3D) */
static GLuint   s_compile_active;

/* Set while a list is compiled and none is being executed: the state calls
 * (vertexbuffer_min.c's glColor and glNormal, texture.c's glBindTexture,
 * others.c's pixel rectangle calls, and glCallList below) record themselves.
 * One global, tested before any call. */
int g_mglv3d_dl_record = 0;

static void dl_SetRecord(void)
{
    g_mglv3d_dl_record = (s_compiling != 0 && s_replaying == 0) ? 1 : 0;
}

extern void GLColor4f(GLcontext context, GLfloat red, GLfloat green, GLfloat blue, GLfloat alpha);
extern void GLNormal3f(GLcontext context, GLfloat x, GLfloat y, GLfloat z);
extern void GLBindTexture(GLcontext context, GLenum target, GLuint texture);
extern void GLActiveTextureARB(GLcontext context, GLenum unit);
extern void GLRasterPos4f(GLcontext context, GLfloat x, GLfloat y, GLfloat z, GLfloat w);
extern void GLPixelZoom(GLcontext context, GLfloat xfactor, GLfloat yfactor);
extern void GLBitmap(GLcontext context, GLsizei width, GLsizei height, GLfloat xorig, GLfloat yorig,
                     GLfloat xmove, GLfloat ymove, const GLubyte *bitmap);
extern void GLDrawPixels(GLcontext context, GLsizei width, GLsizei height, GLenum format, GLenum type,
                         const GLvoid *pixels);
extern void GLPolygonStipple(GLcontext context, const GLubyte *mask);
extern void px_ReadStipple(GLcontext context, const GLubyte *mask, ULONG *rows);   /* others.c */
extern GLint *tex_UnitBinding(GLcontext context, int u);   /* texture.c */
extern int  g_mglv3d_first_colour_vertex;   /* vertexbuffer_min.c */

/* The context the batches' GPU copies were made for (one context at a time,
 * see the header comment): their blocks are parked or freed through it. */
static GLcontext s_gpu_context;

extern void MGLFlushPendingRender(GLcontext context);   /* context.c */
extern void gl_ParkListFull(GLcontext context);         /* context.c */
extern int d_SkinDraw(GLcontext context, GLenum mode, int n, int (*fetch)(GLcontext, int, int, void *),
                      void *u, int log);   /* draw.c */
extern int  d_DrawBatchDirect(GLcontext context, GLenum mode, GLuint nverts, const GLubyte *gpu,
                              int uniform);   /* draw.c */

static void dl_FreeGpu(dl_batch *b, GLboolean gpu_idle)
{
    if (!b->gpu.hostptr || !s_gpu_context)
        return;
    if (gpu_idle)
        v3d_mem_free(&s_gpu_context->device, &b->gpu);
    else if (v3d_texture_park_mem(&s_gpu_context->device, &b->gpu) != 0)
    {
        /* A full park list: released first, the copy freed only if it
         * still cannot park (gl_ParkListFull, context.c). */
        gl_ParkListFull(s_gpu_context);
        if (v3d_texture_park_mem(&s_gpu_context->device, &b->gpu) != 0)
            v3d_mem_free(&s_gpu_context->device, &b->gpu);
    }
    b->gpu.hostptr = 0;
}
static GLenum   s_mode;         /* GL_COMPILE or GL_COMPILE_AND_EXECUTE */

/* ---------------------------------------------------------------- table ---- */

static GLboolean dl_Grow(GLuint need)
{
    GLuint   n = (s_nlist == 0) ? 64 : s_nlist;
    dl_list *p;

    /* FIRST: glNewList(0xFFFFFFFF) asks for list + 1 = 0, which "fits" and
     * writes s_list[0xFFFFFFFF]; from 2^31 the doubling below never ends, from
     * 2^27 the byte size wraps. A name of 2^20 or more is no memory. */
    if (need == 0 || need > (1UL << 20))
        return GL_FALSE;
    if (need < s_nlist)
        return GL_TRUE;

    while (n <= need)
        n *= 2;

    p = (dl_list *)realloc(s_list, (size_t)n * sizeof(dl_list));
    if (p == NULL)
        return GL_FALSE;

    memset(p + s_nlist, 0, (size_t)(n - s_nlist) * sizeof(dl_list));
    s_list  = p;
    s_nlist = n;
    return GL_TRUE;
}

static void dl_FreeBatches(dl_list *L)
{
    GLuint i;

    for (i = 0; i < L->count; i++)
    {
        dl_FreeGpu(&L->batch[i], GL_FALSE);
        free(L->batch[i].verts);
        free(L->batch[i].norms);
        free(L->batch[i].elems);
        free(L->batch[i].pixels);
    }
    free(L->batch);
    L->batch = NULL;
    L->count = L->cap = 0;
}

/*
 * Context teardown. The name table only ever grows, and glDeleteLists frees a
 * list's batches without returning the table itself, so nothing else gives it
 * back. These are file statics, so in the resident library the next
 * program would inherit this one's table. Safe on an already-deleted entry:
 * dl_FreeBatches left count 0 and batch NULL.
 */
/* MGLDeleteContext, before v3d_free: every batch's GPU copy, the GPU idle.
 * dl_FreeAll, which runs after v3d_free, then finds none.
 *
 * ONLY FOR THE CONTEXT THAT MADE THEM. Copies are made for one context,
 * s_gpu_context, and another context's replays draw through the gathers
 * (dl_GpuCopy). With several contexts the deleted one may not be it: its own
 * batches then have no copies, and resetting s_gpu_context would leave the
 * owner's copies unfreeable (dl_FreeGpu returns without an owner). */
void dl_FreeGpuAll(GLcontext context)
{
    GLuint i, k;

    if (s_gpu_context != context)
        return;
    for (i = 0; i < s_nlist; i++)
        for (k = 0; k < s_list[i].count; k++)
            dl_FreeGpu(&s_list[i].batch[k], GL_TRUE);
    s_gpu_context = NULL;
}

void dl_FreeAll(void)
{
    GLuint i;

    for (i = 0; i < s_nlist; i++)
        dl_FreeBatches(&s_list[i]);

    free(s_list);
    s_list      = NULL;
    s_nlist     = 0;
    s_compiling = 0;
    s_mode      = 0;
    s_replaying = 0;
    dl_SetRecord();
}

/* ---------------------------------------------------------------- names ---- */

/* For glGet (others.c): the list being compiled (0 when none) and its mode
 * (0 when none, as GL answers GL_LIST_MODE outside glNewList/glEndList). */
GLuint dl_CompilingList(void)
{
    return s_compiling;
}

GLenum dl_CompilingMode(void)
{
    return (s_compiling != 0) ? s_mode : (GLenum)0;
}

/* SEVERAL CONTEXTS (draw.c, mglv3d_ContextSwitch): the lists, their names and
 * the list being compiled belong to the context that made them, so all of
 * this file's state travels with it. One namespace for every program lets two
 * programs that name their lists themselves (glNewList(1, ...) without
 * glGenLists) overwrite each other's, and captures another context's glEnd
 * into a list being compiled. With no context to switch to (before
 * a create) the state is empty; MGLDeleteContext frees the running context's
 * lists (dl_FreeAll). */
void dl_SwapContext(GLcontext from, GLcontext to)
{
    int u;

    if (from)
    {
        from->DlList      = (void *)s_list;
        from->DlNList     = s_nlist;
        from->DlCompiling = s_compiling;
        from->DlMode      = s_mode;
        from->DlCompileColour  = s_compile_colour;
        from->DlCompileNormal  = s_compile_normal;
        from->DlCompileBind[0] = s_compile_bind[0];
        from->DlCompileBind[1] = s_compile_bind[1];
        from->DlCompileBind23[0] = s_compile_bind[2];
        from->DlCompileBind23[1] = s_compile_bind[3];
        for (u = 0; u < MGL_TEXUNITS; u++)
            from->DlCompileCube[u] = s_compile_cube[u];
        from->DlCompileActive  = s_compile_active;
        from->DlFirstColour    = g_mglv3d_first_colour_vertex;
    }
    if (to)
    {
        s_list      = (dl_list *)to->DlList;
        s_nlist     = to->DlNList;
        s_compiling = to->DlCompiling;
        s_mode      = to->DlMode;
        s_compile_colour  = to->DlCompileColour;
        s_compile_normal  = to->DlCompileNormal;
        s_compile_bind[0] = to->DlCompileBind[0];
        s_compile_bind[1] = to->DlCompileBind[1];
        s_compile_bind[2] = to->DlCompileBind23[0];
        s_compile_bind[3] = to->DlCompileBind23[1];
        for (u = 0; u < MGL_TEXUNITS; u++)
            s_compile_cube[u] = to->DlCompileCube[u];
        s_compile_active  = to->DlCompileActive;
        g_mglv3d_first_colour_vertex = to->DlFirstColour;
    }
    else
    {
        s_list      = NULL;
        s_nlist     = 0;
        s_compiling = 0;
        s_mode      = 0;
    }
    /* Recording follows the list being compiled: the context switched to may
     * be compiling one, or not, whatever the one before was doing. A list's
     * replay never spans a switch: glCallList holds the shell's lock, or with
     * one context alive is waited for by whoever takes it to switch. */
    dl_SetRecord();
}

/*
 * GL requires `range` CONSECUTIVE unused names and returns the first, or 0 if it
 * cannot. Consecutive matters: a caller may legitimately do
 * `base = glGenLists(4)` and then address base+1 .. base+3 itself.
 */
GLuint GLGenLists(GLcontext context, GLsizei range)
{
    GLuint first, i;

    if (range < 0)
    {
        GLFlagError(context, 1, GL_INVALID_VALUE);
        return 0;
    }
    if (range == 0)
        return 0;

    for (first = 1; ; first++)
    {
        /* No room for the range -- past dl_Grow's 2^20 names, or the table
         * cannot grow: 0, as GL says, and GL_OUT_OF_MEMORY, as glNewList gives
         * for a name it cannot hold. */
        if (!dl_Grow(first + (GLuint)range))
        {
            GLFlagError(context, 1, GL_OUT_OF_MEMORY);
            return 0;
        }

        for (i = 0; i < (GLuint)range; i++)
            if (s_list[first + i].inuse)
                break;

        if (i == (GLuint)range)
            break;

        first += i;             /* skip the whole occupied stretch, not one name */
    }

    for (i = 0; i < (GLuint)range; i++)
    {
        s_list[first + i].inuse = GL_TRUE;
        s_list[first + i].batch = NULL;
        s_list[first + i].count = s_list[first + i].cap = 0;
    }
    return first;
}

void GLDeleteLists(GLcontext context, GLuint list, GLsizei range)
{
    GLuint i;

    (void)context;

    if (range < 0)
    {
        GLFlagError(context, 1, GL_INVALID_VALUE);
        return;
    }

    /* GL says names that are not lists are silently ignored, and 0 always is. */
    for (i = 0; i < (GLuint)range; i++)
    {
        GLuint n = list + i;

        /* Past the table no name is a list: stop there (glDeleteLists(1,
         * 0x7FFFFFFF) would go round 2^31 times; a range that wraps to 0
         * would delete names below `list`). */
        if (n >= s_nlist)
            break;
        if (n == 0 || !s_list[n].inuse)
            continue;

        /* Deleting the list being compiled would leave s_compiling dangling. */
        if (n == s_compiling)
        {
            s_compiling = 0;
            dl_SetRecord();
        }

        dl_FreeBatches(&s_list[n]);
        s_list[n].inuse = GL_FALSE;
    }
}

GLboolean GLIsList(GLcontext context, GLuint list)
{
    (void)context;
    return (list != 0 && list < s_nlist && s_list[list].inuse) ? GL_TRUE : GL_FALSE;
}

/* -------------------------------------------------------------- compile ---- */

static void dl_DropSkin(GLcontext context);
static void dl_FlushSkin(GLcontext context);

void GLNewList(GLcontext context, GLuint list, GLenum mode)
{
    int u;

    if (mode != GL_COMPILE && mode != GL_COMPILE_AND_EXECUTE)
    {
        GLFlagError(context, 1, GL_INVALID_ENUM);
        return;
    }
    if (list == 0)
    {
        GLFlagError(context, 1, GL_INVALID_VALUE);
        return;
    }
    if (s_compiling != 0)
    {
        /* GL: glNewList inside glNewList is GL_INVALID_OPERATION. */
        GLFlagError(context, 1, GL_INVALID_OPERATION);
        return;
    }
    if (!dl_Grow(list + 1))
    {
        GLFlagError(context, 1, GL_OUT_OF_MEMORY);
        return;
    }

    /* glNewList on a name glGenLists never handed out is legal -- it defines it. */
    if (s_list[list].inuse)
        dl_FreeBatches(&s_list[list]);       /* redefining replaces */
    s_list[list].inuse = GL_TRUE;

    dl_DropSkin(context);
    s_compiling = list;
    s_mode      = mode;
    /* A block compiled under GL_COMPILE still sets the current colour as it is
     * captured; glEndList puts this back, so GL_COMPILE changes no state. */
    s_compile_colour = context->CurrentColor;
    /* And the normal and the bindings: a block's glNormal still sets the
     * current normal as it is captured, and a glBindTexture in the list runs
     * at once too (texture calls that are not recorded, glTexImage2D and
     * glTexParameter, must reach the texture it names). */
    s_compile_normal = context->NormalBuffer[context->NormalBufferPointer];
    for (u = 0; u < MGL_TEXUNITS; u++)
    {
        s_compile_bind[u] = *tex_UnitBinding(context, u);
        s_compile_cube[u] = context->TexUnit[u].CubeBinding;
        s_compile_3d[u]   = context->TexUnit[u].Binding3D;
    }
    s_compile_active  = context->ActiveTexture;
    dl_SetRecord();
}

void GLEndList(GLcontext context)
{
    if (s_compiling == 0)
    {
        GLFlagError(context, 1, GL_INVALID_OPERATION);
        return;
    }
    if (context->DlSkinPendN)
        dl_FlushSkin(context);
    s_compiling = 0;
    dl_SetRecord();
    if (s_mode == GL_COMPILE)
    {
        GLuint u;

        GLColor4f(context, s_compile_colour.r, s_compile_colour.g,
                  s_compile_colour.b, s_compile_colour.a);
        GLNormal3f(context, s_compile_normal.x, s_compile_normal.y, s_compile_normal.z);
        /* The bindings back, all four units', a texture deleted meanwhile
         * as 0. */
        for (u = 0; u < MGL_TEXUNITS; u++)
        {
            GLint  t   = s_compile_bind[u];
            GLint  now = *tex_UnitBinding(context, (int)u);

            if (t != 0 && (context->textureObjects == NULL || context->textureObjects[t] == NULL ||
                           context->textureObjects[t]->cube || context->textureObjects[t]->dim3))
                t = 0;
            if (t != now)
            {
                GLActiveTextureARB(context, GL_TEXTURE0_ARB + u);
                GLBindTexture(context, GL_TEXTURE_2D, (GLuint)t);
            }
            /* The unit's cube map binding as well (a texture now gone, or
             * made for the other target since, as 0). */
            t   = s_compile_cube[u];
            now = context->TexUnit[u].CubeBinding;
            if (t != 0 && (context->textureObjects == NULL || context->textureObjects[t] == NULL ||
                           !context->textureObjects[t]->cube))
                t = 0;
            if (t != now)
            {
                GLActiveTextureARB(context, GL_TEXTURE0_ARB + u);
                GLBindTexture(context, GL_TEXTURE_CUBE_MAP, (GLuint)t);
            }
            /* And its 3D texture binding. */
            t   = s_compile_3d[u];
            now = context->TexUnit[u].Binding3D;
            if (t != 0 && (context->textureObjects == NULL || context->textureObjects[t] == NULL ||
                           !context->textureObjects[t]->dim3))
                t = 0;
            if (t != now)
            {
                GLActiveTextureARB(context, GL_TEXTURE0_ARB + u);
                GLBindTexture(context, GL_TEXTURE_3D, (GLuint)t);
            }
        }
        GLActiveTextureARB(context, GL_TEXTURE0_ARB + s_compile_active);
    }
}

/*
 * A new entry at the end of the list being compiled, zeroed, not yet counted
 * (the caller fills it and counts it). NULL, with GL_OUT_OF_MEMORY, if the
 * list cannot grow.
 */
static dl_batch *dl_NewEntry(GLcontext context)
{
    dl_list *L = &s_list[s_compiling];

    if (L->count == L->cap)
    {
        GLuint    cap = (L->cap == 0) ? 4 : L->cap * 2;
        dl_batch *p   = (dl_batch *)realloc(L->batch, (size_t)cap * sizeof(dl_batch));
        if (p == NULL)
        {
            GLFlagError(context, 1, GL_OUT_OF_MEMORY);
            return NULL;
        }
        L->batch = p;
        L->cap   = cap;
    }
    memset(&L->batch[L->count], 0, sizeof(dl_batch));
    return &L->batch[L->count];
}

/*
 * The state calls a list records (only while g_mglv3d_dl_record is set). Each
 * returns GL_TRUE when the call must not execute as well -- GL_COMPILE --
 * and GL_FALSE under GL_COMPILE_AND_EXECUTE.
 */
static GLboolean dl_RecordOp(GLcontext context, GLubyte op, const GLfloat *v, GLuint name, GLenum target)
{
    dl_batch *e;

    if (context->DlSkinPendN)
        dl_FlushSkin(context);
    e = dl_NewEntry(context);

    if (e != NULL)
    {
        e->op = op;
        if (v != NULL)
            memcpy(e->v, v, sizeof(e->v));
        e->name   = name;
        e->target = target;
        s_list[s_compiling].count++;
    }
    return (s_mode == GL_COMPILE) ? GL_TRUE : GL_FALSE;
}

GLboolean dl_RecordColour(GLcontext context, GLfloat r, GLfloat g, GLfloat b, GLfloat a)
{
    GLfloat v[4];

    v[0] = r; v[1] = g; v[2] = b; v[3] = a;
    return dl_RecordOp(context, DL_OP_COLOUR, v, 0, 0);
}

GLboolean dl_RecordNormal(GLcontext context, GLfloat x, GLfloat y, GLfloat z)
{
    GLfloat v[4];

    v[0] = x; v[1] = y; v[2] = z; v[3] = 0.0f;
    return dl_RecordOp(context, DL_OP_NORMAL, v, 0, 0);
}

/* A glWeight (index 0) or glMatrixIndex (1) as a list entry like glColor's:
 * the size in name, the weights in v, the indices a byte each in target (each
 * held to MGL_MAX_PALETTE_MATRICES, which glMatrixIndex takes as 0). */
static GLboolean dl_RecordSkinOp(GLcontext context, int index, GLint size, const GLfloat *w, const GLuint *m)
{
    GLfloat v[4];
    GLuint  pk = 0;
    int     i;

    memset(v, 0, sizeof(v));
    if (index)
        for (i = 0; i < size; i++)
            pk |= (m[i] < MGL_MAX_PALETTE_MATRICES ? m[i] : MGL_MAX_PALETTE_MATRICES) << (8 * i);
    else
        memcpy(v, w, (size_t)size * sizeof(GLfloat));
    return dl_RecordOp(context, index ? DL_OP_INDEX : DL_OP_WEIGHT, v, (GLuint)size, pk);
}

/* glWeight and glMatrixIndex (palette.c) while a list is compiled, after their
 * checks: outside a block a list entry; inside one kept, with the vertex it
 * precedes, in the context until dl_CaptureBatch takes the block's. */
GLboolean dl_RecordSkin(GLcontext context, int index, GLint size, const GLfloat *w, const GLuint *m)
{
    dl_skin_call *c;

    if (context->CurrentPrimitive == GL_BASE)
        return dl_RecordSkinOp(context, index, size, w, m);
    if (context->DlSkinPendN == context->DlSkinPendCap)
    {
        GLuint        cap = context->DlSkinPendCap ? context->DlSkinPendCap * 2 : 8;
        dl_skin_call *p   = (dl_skin_call *)realloc(context->DlSkinPend, (size_t)cap * sizeof(dl_skin_call));

        if (p == NULL)
        {
            GLFlagError(context, 1, GL_OUT_OF_MEMORY);
            return (s_mode == GL_COMPILE) ? GL_TRUE : GL_FALSE;
        }
        context->DlSkinPend    = p;
        context->DlSkinPendCap = cap;
    }
    c = (dl_skin_call *)context->DlSkinPend + context->DlSkinPendN++;
    memset(c, 0, sizeof(*c));
    c->at    = context->VertexBufferPointer;
    c->size  = size;
    c->index = (GLubyte)index;
    if (index)
        memcpy(c->m, m, (size_t)size * sizeof(GLuint));
    else
        memcpy(c->w, w, (size_t)size * sizeof(GLfloat));
    return (s_mode == GL_COMPILE) ? GL_TRUE : GL_FALSE;
}

static void dl_DropSkin(GLcontext context)
{
    free(context->DlSkinPend);
    context->DlSkinPend = NULL;
    context->DlSkinPendN = context->DlSkinPendCap = 0;
}

/* Calls still pending outside a block -- an empty glBegin/glEnd's, which
 * never reaches dl_CaptureBatch -- become list entries, in order, before the
 * next entry or at glEndList. */
static void dl_FlushSkin(GLcontext context)
{
    dl_skin_call *p = (dl_skin_call *)context->DlSkinPend;
    GLuint        n = context->DlSkinPendN, i;

    context->DlSkinPend = NULL;
    context->DlSkinPendN = context->DlSkinPendCap = 0;
    for (i = 0; i < n; i++)
        (void)dl_RecordSkinOp(context, p[i].index, p[i].size, p[i].w, p[i].m);
    free(p);
}

/* The block just captured (the last entry) made glWeight or glMatrixIndex
 * calls: a DL_OP_SKINLOG in front of it holds them and a DL_OP_SKINEND
 * follows it, so the block replays as any other. Out of memory the calls
 * are dropped and the block takes the current values. */
static void dl_WrapSkin(GLcontext context, dl_list *L)
{
    GLuint    k = L->count - 1;
    dl_batch *e, t;

    e = dl_NewEntry(context);
    if (e == NULL)
    {
        dl_DropSkin(context);
        return;
    }
    e->op     = DL_OP_SKINLOG;
    e->pixels = (GLubyte *)context->DlSkinPend;
    e->name   = context->DlSkinPendN;
    e->target = L->batch[k].primitive;
    context->DlSkinPend = NULL;
    context->DlSkinPendN = context->DlSkinPendCap = 0;
    L->count++;
    e = dl_NewEntry(context);
    if (e == NULL)
    {
        L->count--;
        free(L->batch[L->count].pixels);
        return;
    }
    e->op = DL_OP_SKINEND;
    L->count++;
    t = L->batch[k];
    L->batch[k] = L->batch[k + 1];
    L->batch[k + 1] = t;
}

/* Recorded with the unit active now, and done now as well, under GL_COMPILE
 * too: texture calls a list does not record (glTexImage2D, glTexParameter)
 * act on the bound texture at compile time. glEndList puts GL_COMPILE's
 * bindings back. */
void dl_RecordBindTexture(GLcontext context, GLenum target, GLuint texture)
{
    dl_batch *e;
    GLuint    before = s_list[s_compiling].count;

    (void)dl_RecordOp(context, DL_OP_BINDTEXTURE, NULL, texture, target);
    if (s_list[s_compiling].count > before)
    {
        e = &s_list[s_compiling].batch[before];
        e->unit = (GLubyte)context->ActiveTexture;
    }
}

GLboolean dl_RecordRasterPos(GLcontext context, GLfloat x, GLfloat y, GLfloat z, GLfloat w)
{
    GLfloat v[4];

    v[0] = x; v[1] = y; v[2] = z; v[3] = w;
    return dl_RecordOp(context, DL_OP_RASTERPOS, v, 0, 0);
}

GLboolean dl_RecordPixelZoom(GLcontext context, GLfloat xfactor, GLfloat yfactor)
{
    GLfloat v[4];

    v[0] = xfactor; v[1] = yfactor; v[2] = 0.0f; v[3] = 0.0f;
    return dl_RecordOp(context, DL_OP_PIXELZOOM, v, 0, 0);
}

extern int tex_PixelBytes(GLenum format, GLenum type, int *elem, GLenum *err);   /* texture.c */

/* GL reads a glBitmap's or glDrawPixels' image when the call is compiled, with
 * the unpack state of that moment. The copy is made here; arguments the call
 * refuses are kept without one, so the replay gives the call's own error. */
static dl_batch *dl_RecordPixels(GLcontext context, GLubyte op, const GLfloat *v,
                                 GLsizei width, GLsizei height, GLboolean *skip)
{
    GLuint before = s_list[s_compiling].count;

    *skip = dl_RecordOp(context, op, v, 0, 0);
    if (s_list[s_compiling].count == before)
        return NULL;
    s_list[s_compiling].batch[before].px_w = width;
    s_list[s_compiling].batch[before].px_h = height;
    return &s_list[s_compiling].batch[before];
}

GLboolean dl_RecordBitmap(GLcontext context, GLsizei width, GLsizei height, GLfloat xorig, GLfloat yorig,
                          GLfloat xmove, GLfloat ymove, const GLubyte *bitmap)
{
    GLfloat   v[4];
    GLboolean skip;
    dl_batch *e;

    v[0] = xorig; v[1] = yorig; v[2] = xmove; v[3] = ymove;
    e = dl_RecordPixels(context, DL_OP_BITMAP, v, width, height, &skip);
    if (e != NULL && bitmap != NULL && width > 0 && height > 0)
    {
        /* Read as GLBitmap reads it (others.c). */
        GLint l  = (context->CurUnpackRowLength > 0) ? context->CurUnpackRowLength : width;
        GLint a  = context->UnpackAlign;
        GLint k  = ((l + 8 * a - 1) / (8 * a)) * a;
        GLint kk = (width + 7) / 8;
        GLint i, j;

        e->pixels = (GLubyte *)calloc((size_t)kk * (size_t)height, 1);
        if (e->pixels == NULL)
            GLFlagError(context, 1, GL_OUT_OF_MEMORY);
        else
            for (j = 0; j < height; j++)
            {
                const GLubyte *row = bitmap + (context->CurUnpackSkipRows + j) * k;

                for (i = 0; i < width; i++)
                {
                    GLint b = context->CurUnpackSkipPixels + i;

                    if ((row[b >> 3] >> (context->UnpackLsbFirst ? (b & 7) : (7 - (b & 7)))) & 1)
                        e->pixels[j * kk + (i >> 3)] |= (GLubyte)(0x80 >> (i & 7));
                }
            }
    }
    return skip;
}

GLboolean dl_RecordDrawPixels(GLcontext context, GLsizei width, GLsizei height, GLenum format,
                              GLenum type, const GLvoid *pixels)
{
    GLboolean skip;
    dl_batch *e = dl_RecordPixels(context, DL_OP_DRAWPIXELS, NULL, width, height, &skip);
    int       g, s;
    GLenum    err;

    if (e == NULL)
        return skip;
    e->px_format = format;
    e->px_type   = type;
    e->px_swap   = context->UnpackSwapBytes;
    g = tex_PixelBytes(format, type, &s, &err);
    if (pixels != NULL && width > 0 && height > 0 && g > 0)
    {
        /* GL 1.1 3.6.4: rows of row length pixels, padded to the alignment
         * when the element is smaller than it. */
        ULONG rl  = (ULONG)((context->CurUnpackRowLength > 0) ? context->CurUnpackRowLength : width);
        ULONG a   = (ULONG)context->UnpackAlign;
        ULONG row = rl * (ULONG)g;
        ULONG w   = (ULONG)width * (ULONG)g;
        const GLubyte *src;
        GLint j;

        if ((ULONG)s < a && (row % a))
            row += a - (row % a);
        src = (const GLubyte *)pixels + (ULONG)context->CurUnpackSkipRows * row
                                      + (ULONG)context->CurUnpackSkipPixels * (ULONG)g;
        e->pixels = (GLubyte *)malloc((size_t)w * (size_t)height);
        if (e->pixels == NULL)
            GLFlagError(context, 1, GL_OUT_OF_MEMORY);
        else
            for (j = 0; j < height; j++)
                memcpy(e->pixels + (ULONG)j * w, src + (ULONG)j * row, (size_t)w);
    }
    return skip;
}

GLboolean dl_RecordPolygonStipple(GLcontext context, const GLubyte *mask)
{
    GLboolean skip;
    dl_batch *e = dl_RecordPixels(context, DL_OP_STIPPLE, NULL, 32, 32, &skip);

    if (e != NULL && mask != NULL)
    {
        ULONG rows[32];
        int   j;

        e->pixels = (GLubyte *)malloc(128);
        if (e->pixels == NULL)
            GLFlagError(context, 1, GL_OUT_OF_MEMORY);
        else
        {
            px_ReadStipple(context, mask, rows);
            for (j = 0; j < 32; j++)
            {
                e->pixels[j * 4]     = (GLubyte)(rows[j] >> 24);
                e->pixels[j * 4 + 1] = (GLubyte)(rows[j] >> 16);
                e->pixels[j * 4 + 2] = (GLubyte)(rows[j] >> 8);
                e->pixels[j * 4 + 3] = (GLubyte)rows[j];
            }
        }
    }
    return skip;
}

/*
 * Called from GLEnd, with the block's vertices still in context->VertexBuffer.
 *
 * Returns GL_TRUE when GLEnd should NOT draw -- i.e. the block was captured under
 * GL_COMPILE. Under GL_COMPILE_AND_EXECUTE it captures and returns GL_FALSE so the
 * block also draws now, which is what that mode means.
 */
static GLboolean dl_CaptureBlock(GLcontext context)
{
    dl_list  *L;
    dl_batch *b;
    GLuint    nv = context->VertexBufferPointer;
    GLuint    nn;
    GLboolean rec_norm;
    GLfloat   last_norm[4];

    if (s_compiling == 0)
        return GL_FALSE;

    L = &s_list[s_compiling];

    b = dl_NewEntry(context);
    if (b == NULL)
        return GL_FALSE;                     /* draw it at least once */
    b->primitive = context->CurrentPrimitive;

    /*
     * The NORMAL prefix is copied whole, not per referenced index, because
     * MGLVertex.normal is an INDEX into it. Copying [0, NormalBufferPointer]
     * keeps every index valid without renumbering anything. NormalBufferPointer
     * is the NEXT free slot, so the live prefix is that plus one: slot 0 is the
     * default normal and a vertex can legitimately reference it.
     */
    nn = context->NormalBufferPointer + 1;

    b->verts = (MGLVertex *)malloc((size_t)nv * sizeof(MGLVertex));
    b->norms = (MGLNormal *)malloc((size_t)nn * sizeof(MGLNormal));
    if (b->verts == NULL || b->norms == NULL)
    {
        free(b->verts);
        free(b->norms);
        GLFlagError(context, 1, GL_OUT_OF_MEMORY);
        return GL_FALSE;
    }
    memcpy(b->verts, context->VertexBuffer, (size_t)nv * sizeof(MGLVertex));
    memcpy(b->norms, context->NormalBuffer, (size_t)nn * sizeof(MGLNormal));
    b->nverts = nv;
    b->nnorms = nn;
    /* The replay bypasses GLBegin, so the block's own real-w answer has to
     * travel with it -- otherwise a draw reads whatever the last immediate-mode
     * block left in context->VBRealW. */
    b->realw = context->VBRealW;

    if (context->UsedArrayElement)
    {
        /* An ArrayElement block dispatches through GLDrawElements rather than
         * CurrentDraw, so its index array has to travel with it. */
        b->elems = (GLuint *)malloc((size_t)nv * sizeof(GLuint));
        if (b->elems == NULL)
        {
            free(b->verts);
            free(b->norms);
            GLFlagError(context, 1, GL_OUT_OF_MEMORY);
            return GL_FALSE;
        }
        memcpy(b->elems, context->ElementIndex, (size_t)nv * sizeof(GLuint));
        b->draw = NULL;
    }
    else
    {
        b->draw = context->CurrentDraw;
    }

    /* Colour uniformity, one pass. See the header comment. A block that set a
     * colour itself (UpdateCurrentColor: glBegin clears it, glColor sets it)
     * keeps it: only a block without a glColor of its own takes the colour
     * current at replay. Its vertices before its first glColor take the
     * current one too (first_own). */
    {
        GLuint    i;
        MGLColor  c0 = b->verts[0].color;
        GLboolean uniform = GL_TRUE;

        for (i = 1; i < nv; i++)
        {
            if (b->verts[i].color.r != c0.r || b->verts[i].color.g != c0.g ||
                b->verts[i].color.b != c0.b || b->verts[i].color.a != c0.a)
            {
                uniform = GL_FALSE;
                break;
            }
        }
        /* A block whose only glColor came after its last vertex has no
         * vertex with a colour of its own: all take the current one. */
        if (context->UpdateCurrentColor && (GLuint)g_mglv3d_first_colour_vertex < nv)
        {
            b->colour_agnostic = GL_FALSE;
            b->first_own = (g_mglv3d_first_colour_vertex > 0) ? (GLuint)g_mglv3d_first_colour_vertex : 0;
            b->own_uniform = (uniform && b->first_own == 0) ? GL_TRUE : GL_FALSE;
        }
        else
            b->colour_agnostic = uniform;
    }

    /* The vertices before the block's first glNormal: they reference slot 0
     * (an index only grows inside a block), see norm_prefix. An ArrayElement
     * batch gathers its normals afresh. */
    if (b->elems == NULL)
    {
        GLuint i;

        for (i = 0; i < nv && b->verts[i].normal == 0; i++)
            b->norm_prefix++;
    }

    /* Direct replay: a primitive the direct path draws and no real w or q,
     * which the direct path does not carry. Quads keep their own per-quad flat
     * colours (d_DrawQuads splits a GL_FLAT block by each quad's provoking
     * vertex), which the direct path's one fixed colour cannot -- unless the
     * batch is colour-agnostic: then every vertex takes the colour current at
     * replay, so every quad's flat colour IS the fixed colour. Or the batch
     * set one colour of its own before its first vertex (own_uniform): the
     * replay makes that the fixed colour. Such a quad batch goes direct as
     * triangles (dl_GpuCopy). GLExcess scene 3 is one: 64,516 vertices of
     * GL_QUADS, drawn under GL_FLAT, coloured outside. */
    {
        GLuint i;
        GLenum p = b->primitive;
        GLboolean quads = (p == GL_QUADS || p == GL_QUAD_STRIP) ? GL_TRUE : GL_FALSE;

        b->direct_ok = (b->draw != NULL && b->elems == NULL && nv > 0 && !b->realw &&
                        (p == GL_TRIANGLES || p == GL_TRIANGLE_STRIP || p == GL_TRIANGLE_FAN ||
                         p == GL_POLYGON || p == GL_POINTS || p == GL_LINES ||
                         p == GL_LINE_STRIP || p == GL_LINE_LOOP ||
                         (quads && (b->colour_agnostic || b->own_uniform) && nv >= 4))) ? GL_TRUE : GL_FALSE;
        for (i = 0; b->direct_ok && i < nv; i++)
            if (b->verts[i].v.w != 1.0f || b->verts[i].q != 1.0f)
                b->direct_ok = GL_FALSE;
    }

    L->count++;

    /* The same for a block that set normals (below): its last one is current
     * after it, for the next block's vertices before their own and after the
     * list (the replay puts the context's normal state back after each block).
     * Taken NOW: b points into L->batch, which the colour op's dl_NewEntry
     * may move (realloc). */
    rec_norm = (nn > 1 && b->elems == NULL) ? GL_TRUE : GL_FALSE;
    if (rec_norm)
    {
        last_norm[0] = b->norms[nn - 1].x; last_norm[1] = b->norms[nn - 1].y;
        last_norm[2] = b->norms[nn - 1].z; last_norm[3] = 0.0f;
    }

    if (context->DlSkinPendN)
        dl_WrapSkin(context, L);

    /* A block that set colours leaves the last one current: recorded after
     * it, so the current colour after the list is GL's. */
    if (context->UpdateCurrentColor)
    {
        GLfloat v[4];

        v[0] = context->CurrentColor.r; v[1] = context->CurrentColor.g;
        v[2] = context->CurrentColor.b; v[3] = context->CurrentColor.a;
        (void)dl_RecordOp(context, DL_OP_COLOUR, v, 0, 0);
    }
    if (rec_norm)
        (void)dl_RecordOp(context, DL_OP_NORMAL, last_norm, 0, 0);
    return (s_mode == GL_COMPILE) ? GL_TRUE : GL_FALSE;
}

GLboolean dl_CaptureBatch(GLcontext context)
{
    GLboolean r = dl_CaptureBlock(context);

    /* A block not captured (out of memory) leaves its calls behind. */
    if (context->DlSkinPendN && s_compiling != 0)
        dl_DropSkin(context);
    return r;
}

/* --------------------------------------------------------------- replay ---- */

static ULONG dl_Swap(GLfloat f)
{
    ULONG u;
    memcpy(&u, &f, 4);
    return ((u >> 24) & 0xFF) | ((u >> 8) & 0xFF00) | ((u << 8) & 0xFF0000) | (u << 24);
}

/*
 * A quad batch's copy is written as triangles: GL_QUADS and GL_QUAD_STRIP have
 * no direct V3D primitive. d_DrawQuads draws each quad as a 4-vertex fan in
 * perimeter order, i.e. triangles (v0,v1,v2) and (v0,v2,v3); GL_QUAD_STRIP quad
 * k's perimeter is (2k, 2k+1, 2k+3, 2k+2), as d_DrawQuadStrip swaps it under
 * GL_FLAT. The copy takes the same two triangles, same winding, same diagonal,
 * so it draws what the gather path draws. (Under GL_SMOOTH d_DrawQuadStrip
 * draws one triangle strip, split along the other diagonal: dl_ReplayBatch sends
 * that case through the gathers.) A trailing incomplete quad draws nothing, as
 * there.
 * Returns the copy's vertex count; order[] (NULL: just count) gets the batch
 * vertex for each copy vertex.
 */
static ULONG dl_QuadOrder(const dl_batch *b, GLuint *order)
{
    ULONG nq, q, n = 0;
    GLuint p[4];

    nq = (b->primitive == GL_QUADS) ? b->nverts / 4 : (b->nverts >= 4 ? (b->nverts - 2) / 2 : 0);
    if (order == NULL)
        return nq * 6;
    for (q = 0; q < nq; q++)
    {
        if (b->primitive == GL_QUADS)
        {
            p[0] = q * 4; p[1] = q * 4 + 1; p[2] = q * 4 + 2; p[3] = q * 4 + 3;
        }
        else
        {
            p[0] = q * 2; p[1] = q * 2 + 1; p[2] = q * 2 + 3; p[3] = q * 2 + 2;
        }
        order[n++] = p[0]; order[n++] = p[1]; order[n++] = p[2];
        order[n++] = p[0]; order[n++] = p[2]; order[n++] = p[3];
    }
    return n;
}

/*
 * The batch's GPU copy: x,y,z, the normal, s,t per vertex, as the GPU reads
 * floats. The normal is the one d_PackNormal3 (draw.c) packs for the same
 * vertex in the replay's own state: its index when the batch carries normals
 * (NormalBufferPointer, set to nnorms - 1 at replay, above 0), else entry 0,
 * and (0,0,1) for an all-zero entry 0.
 */
static const GLubyte *dl_GpuCopy(GLcontext context, dl_batch *b)
{
    GLboolean quads = (b->primitive == GL_QUADS || b->primitive == GL_QUAD_STRIP) ? GL_TRUE : GL_FALSE;
    ULONG count = quads ? dl_QuadOrder(b, NULL) : b->nverts;
    ULONG len = count * 32, i, *w;
    GLboolean indexed = (b->nnorms > 1) ? GL_TRUE : GL_FALSE;
    GLuint *order = NULL;

    if (b->gpu.hostptr)
        return (const GLubyte *)b->gpu.hostptr;
    if (b->gpu_failed)
        return NULL;
    if (s_gpu_context && s_gpu_context != context)
        return NULL;   /* made for another context: draw through the gathers */
    if (count == 0)
    {
        b->gpu_failed = GL_TRUE;
        return NULL;
    }
    if (quads)
    {
        order = (GLuint *)malloc((size_t)count * sizeof(GLuint));
        if (order == NULL)
        {
            b->gpu_failed = GL_TRUE;
            return NULL;
        }
        dl_QuadOrder(b, order);
    }
    if (v3d_mem_alloc_uncleared(&context->device, &b->gpu, len) != 0)
    {
        free(order);
        b->gpu.hostptr = 0;
        b->gpu_failed = GL_TRUE;
        return NULL;
    }
    s_gpu_context = context;
    b->gpu_nverts = (GLuint)count;
    w = (ULONG *)b->gpu.hostptr;
    for (i = 0; i < count; i++, w += 8)
    {
        const MGLVertex *v = &b->verts[order ? order[i] : i];
        GLuint ni = indexed ? v->normal : 0;
        const MGLNormal *n;

        if (ni >= b->nnorms)
            ni = 0;
        n = &b->norms[ni];
        w[0] = dl_Swap(v->v.x);
        w[1] = dl_Swap(v->v.y);
        w[2] = dl_Swap(v->v.z);
        if (ni == 0 && n->x == 0.0f && n->y == 0.0f && n->z == 0.0f)
        {
            w[3] = dl_Swap(0.0f);
            w[4] = dl_Swap(0.0f);
            w[5] = dl_Swap(1.0f);
        }
        else
        {
            w[3] = dl_Swap(n->x);
            w[4] = dl_Swap(n->y);
            w[5] = dl_Swap(n->z);
        }
        w[6] = dl_Swap(v->v.u0);
        w[7] = dl_Swap(v->v.v0);
    }
    free(order);
    b->gpu_n0 = b->norms[0];
    return (const GLubyte *)b->gpu.hostptr;
}

/*
 * Replay one batch. The context's buffers are pointed at the captured arrays for
 * the duration and restored afterwards -- zero copy, and the reason the design is
 * cheap. Everything the draw reads beyond the vertices (modelview, texture
 * binding, texgen mode, fog, texenv) is whatever is current NOW, which is what
 * makes a list drawn under a rotating modelview animate.
 */
/* A colour as backend.fixed_color packs it. NOT inlined: float code in
 * dl_ReplayBatch, which GCC inlines into GLCallList, makes every glCallList
 * save another FP register (27 % of state.calllist.empty). */
static __attribute__((noinline)) v3d_u32 dl_PackColour(const MGLColor *c)
{
    return ((v3d_u32)(c->a * 255.0f) << 24) | ((v3d_u32)(c->b * 255.0f) << 16)
         | ((v3d_u32)(c->g * 255.0f) << 8)  |  (v3d_u32)(c->r * 255.0f);
}

static void dl_ReplayBatch(GLcontext context, dl_batch *b)
{
    MGLVertex *save_vb  = context->VertexBuffer;
    MGLNormal *save_nb  = context->NormalBuffer;
    GLuint     save_vbp = context->VertexBufferPointer;
    GLuint     save_nbp = context->NormalBufferPointer;
    GLuint     save_vbs = context->VertexBufferSize;
    GLenum     save_pr  = context->CurrentPrimitive;
    DrawFn     save_dr  = context->CurrentDraw;
    GLboolean  save_uae = context->UsedArrayElement;
    GLboolean  save_rw  = context->VBRealW;
    GLboolean  save_ucc = context->UpdateCurrentColor;

    if (b->nverts == 0)
        return;

    /* The prefix's normal: the one current now (norm_prefix). A struct copy,
     * no float arithmetic in GLCallList's frame. */
    if (b->norm_prefix > 0)
        b->norms[0] = context->NormalBuffer[context->NormalBufferPointer];

    /* Straight from the batch's GPU copy when the state allows (draw.c,
     * d_DrawBatchDirect); the gathers below otherwise. The colour a direct
     * draw uses is the current one too: flat shapes take the fixed colour,
     * lit ones none. So a GL_FLAT batch with colours of its own goes through
     * the gathers, where each primitive takes its provoking vertex's colour
     * (draw.c, d_FlatDraw); a lit GL_FLAT one is declined in draw.c. A
     * batch in one colour of its own draws in that one as the fixed colour,
     * the current one put back after.
     *
     * A quad strip's copy holds per-quad fans, d_DrawQuadStrip's GL_FLAT
     * drawing; under GL_SMOOTH it draws one triangle strip instead, whose
     * quads split along the other diagonal. Such a replay takes the gathers. */
    /* A lit or texgen batch whose prefix takes the current normal goes direct only
     * while that is the normal its GPU copy baked in (or no copy exists yet:
     * it is made now, with this one); otherwise through the gathers. Compared
     * as bytes, which keeps float code out of GLCallList. */
    if (!context->VertexBlend_State && b->direct_ok
        && !(b->norm_prefix > 0 && b->gpu.hostptr
             && (context->Lighting_State || context->TextureGenS_State || context->TextureGenT_State)
             && memcmp(&b->gpu_n0, &b->norms[0], sizeof(MGLNormal)) != 0)
        && (b->colour_agnostic || b->own_uniform || context->ShadeModel != GL_FLAT)
        && !(b->primitive == GL_QUAD_STRIP && context->ShadeModel == GL_SMOOTH))
    {
        const GLubyte *g = dl_GpuCopy(context, b);
        GLboolean quads = (b->primitive == GL_QUADS || b->primitive == GL_QUAD_STRIP) ? GL_TRUE : GL_FALSE;
        GLenum    prim  = quads ? GL_TRIANGLES : b->primitive;
        GLuint    count = quads ? b->gpu_nverts : b->nverts;

        if (g && b->own_uniform)
        {
            v3d_u32 keep = context->backend.fixed_color;
            int     done;

            context->backend.fixed_color = dl_PackColour(&b->verts[0].color);
            done = d_DrawBatchDirect(context, prim, count, g, 1);
            context->backend.fixed_color = keep;
            if (done)
                return;
        }
        else if (g && d_DrawBatchDirect(context, prim, count, g, b->colour_agnostic))
            return;
    }

    /*
     * A colour-agnostic batch takes the colour current at replay. GL gives a
     * vertex that specified no colour of its own the colour in force at execution,
     * and scene03 depends on it: glColor4f changes every frame, outside the list.
     */
    if (b->colour_agnostic || b->first_own > 0)
    {
        GLuint i, n = b->colour_agnostic ? b->nverts : b->first_own;
        for (i = 0; i < n; i++)
        {
            b->verts[i].color.r = context->CurrentColor.r;
            b->verts[i].color.g = context->CurrentColor.g;
            b->verts[i].color.b = context->CurrentColor.b;
            b->verts[i].color.a = context->CurrentColor.a;
        }
    }

    /*
     * An ArrayElement batch keeps the context's OWN buffers: GLDrawElements
     * gathers every vertex afresh from the arrays (by the batch's indices) into
     * the vertex and normal buffers, as a direct glDrawElements does, and those
     * are sized for a whole chunk. The batch's arrays are not: its norms are the
     * block's immediate normals only (usually just slot 0), and with
     * GL_NORMAL_ARRAY on the gather writes one normal per vertex -- through the
     * batch's norms, past their end. Nothing the gather reads is in
     * the batch's own arrays.
     */
    if (b->elems == NULL)
    {
        context->VertexBuffer        = b->verts;
        context->NormalBuffer        = b->norms;
        context->VertexBufferPointer = b->nverts;
        context->NormalBufferPointer = (b->nnorms > 0) ? (b->nnorms - 1) : 0;
        context->VertexBufferSize    = b->nverts;
    }
    context->CurrentPrimitive    = b->primitive;
    context->VBRealW             = b->realw;
    /* A list keeps no coordinates for units 2 and 3, and no r: the batch's
     * vertices take the current ones (vertexbuffer_min.c, vb_ExtTexFill and
     * vb_ExtRFill). */
    context->ExtTexFilled        = 0;
    context->ExtTexRFilled       = 0;
    /* What GLBegin clears and glColor sets: whether the batch's vertices can
     * differ from the current colour, which GL_FLAT and the multitexture
     * colour look at (draw.c, d_FlatWanted, mt_colour). A colour-agnostic batch was given it just above. */
    context->UpdateCurrentColor  = b->colour_agnostic ? GL_FALSE : GL_TRUE;

    /*
     * GLEnd's remaining responsibilities, in its order. The empty-block early-out is
     * handled above; the rest is reproduced here rather than by calling GLEnd,
     * because GLEnd would re-enter dl_CaptureBatch on a nested glCallList inside a
     * list being compiled.
     *
     * The fog step is one of them and is a no-op -- see the note on fog_Set
     * above. Mirrored for fidelity, not effect.
     */
    if (context->FogDirty && context->Fog_State)
    {
        fog_Set(context);
        context->FogDirty = GL_FALSE;
    }

#ifdef AUTOMATIC_LOCKING_ENABLE
    if (context->LockMode == MGL_LOCK_AUTOMATIC)
        MGLLockDisplay(context);
#endif

    if (b->elems != NULL)
    {
        context->UsedArrayElement = GL_TRUE;
        GLDrawElements(context, b->primitive, (GLsizei)b->nverts,
                       GL_UNSIGNED_INT, b->elems);
    }
    else if (context->VertexBlend_State &&
             d_SkinDraw(context, b->primitive, (int)b->nverts, NULL, NULL, 1))
        ;   /* drawn blended, with the current weights and indices (draw.c) */
    else if (b->draw != NULL)
    {
        context->CurrentDraw = b->draw;
        b->draw(context);
    }
    else
    {
        D(("GLCallList: batch has no draw function, dropping %ld vertices\n",
           (LONG)b->nverts));
    }

#ifdef AUTOMATIC_LOCKING_ENABLE
    if (context->LockMode == MGL_LOCK_AUTOMATIC)
        MGLUnlockDisplay(context);
#endif

    context->VertexBuffer        = save_vb;
    context->NormalBuffer        = save_nb;
    context->VertexBufferPointer = save_vbp;
    context->NormalBufferPointer = save_nbp;
    context->VertexBufferSize    = save_vbs;
    context->CurrentPrimitive    = save_pr;
    context->CurrentDraw         = save_dr;
    context->UsedArrayElement    = save_uae;
    context->VBRealW             = save_rw;
    context->UpdateCurrentColor  = save_ucc;
}

/* The weight entries, out of GLCallList's own loop. A DL_OP_SKINLOG runs its
 * block's calls at the vertices they preceded: with no glBegin open they fill
 * the weight log the block's blended draw reads (draw.c, d_SkinLog), from the
 * values current now; inside one, the values only. Either way they leave the
 * block's last values current, as GL does. DL_OP_SKINEND clears the log. */
static __attribute__((noinline)) void dl_ReplaySkinOp(GLcontext context, const dl_batch *e)
{
    GLuint m[MGL_MAX_VERTEX_UNITS];
    int    i;

    switch (e->op)
    {
        case DL_OP_WEIGHT:
            GLWeightfvARB(context, (GLint)e->name, e->v);
            break;
        case DL_OP_INDEX:
            for (i = 0; i < MGL_MAX_VERTEX_UNITS; i++)
                m[i] = (e->target >> (8 * i)) & 0xFF;
            GLMatrixIndexuivARB(context, (GLint)e->name, m);
            break;
        case DL_OP_SKINLOG:
        {
            const dl_skin_call *c   = (const dl_skin_call *)e->pixels;
            GLenum              pr  = context->CurrentPrimitive;
            GLuint              vbp = context->VertexBufferPointer, k;

            context->CurrentPrimitive = (pr == GL_BASE) ? e->target : GL_BASE;
            for (k = 0; k < e->name; k++, c++)
            {
                context->VertexBufferPointer = c->at;
                if (c->index)
                    GLMatrixIndexuivARB(context, c->size, c->m);
                else
                    GLWeightfvARB(context, c->size, c->w);
            }
            context->CurrentPrimitive    = pr;
            context->VertexBufferPointer = vbp;
            break;
        }
        case DL_OP_SKINEND:
            if (context->CurrentPrimitive == GL_BASE)
                context->SkinLogN = 0;
            break;
        default:
            break;
    }
}

/* Called through this pointer, which GCC has to load at the call: a direct
 * call lets it keep the function's address in a register across
 * GLCallList's whole replay loop, which moves that loop's other values to
 * the stack. */
static void (* volatile s_skinop)(GLcontext, const dl_batch *) = dl_ReplaySkinOp;

/* A recorded state call, executed. Not recorded again: while a list
 * executes, g_mglv3d_dl_record is clear. */
static void dl_ReplayOp(GLcontext context, const dl_batch *e)
{
    switch (e->op)
    {
        case DL_OP_COLOUR:      GLColor4f(context, e->v[0], e->v[1], e->v[2], e->v[3]); break;
        case DL_OP_NORMAL:      GLNormal3f(context, e->v[0], e->v[1], e->v[2]);         break;
        case DL_OP_BINDTEXTURE:
            if (e->unit != context->ActiveTexture)
            {
                GLuint keep = context->ActiveTexture;

                GLActiveTextureARB(context, GL_TEXTURE0_ARB + e->unit);
                GLBindTexture(context, e->target, e->name);
                GLActiveTextureARB(context, GL_TEXTURE0_ARB + keep);
            }
            else
                GLBindTexture(context, e->target, e->name);
            break;
        case DL_OP_RASTERPOS:   GLRasterPos4f(context, e->v[0], e->v[1], e->v[2], e->v[3]); break;
        case DL_OP_PIXELZOOM:   GLPixelZoom(context, e->v[0], e->v[1]);                    break;
        case DL_OP_BITMAP:
        case DL_OP_DRAWPIXELS:
        case DL_OP_STIPPLE:
        {
            /* The copy is tight: drawn with a tight unpack state, and the
             * application's put back. */
            GLint     rl = context->CurUnpackRowLength, sp = context->CurUnpackSkipPixels;
            GLint     sr = context->CurUnpackSkipRows,  al = context->UnpackAlign;
            GLboolean lsb = context->UnpackLsbFirst, swap = context->UnpackSwapBytes;

            context->CurUnpackRowLength = 0;
            context->CurUnpackSkipPixels = 0;
            context->CurUnpackSkipRows = 0;
            context->UnpackAlign = 1;
            context->UnpackLsbFirst = GL_FALSE;
            context->UnpackSwapBytes = e->px_swap;
            if (e->op == DL_OP_BITMAP)
                GLBitmap(context, e->px_w, e->px_h, e->v[0], e->v[1], e->v[2], e->v[3], e->pixels);
            else if (e->op == DL_OP_STIPPLE)
                GLPolygonStipple(context, e->pixels);
            else
                GLDrawPixels(context, e->px_w, e->px_h, e->px_format, e->px_type, e->pixels);
            context->CurUnpackRowLength = rl;
            context->CurUnpackSkipPixels = sp;
            context->CurUnpackSkipRows = sr;
            context->UnpackAlign = al;
            context->UnpackLsbFirst = lsb;
            context->UnpackSwapBytes = swap;
            break;
        }
        default:                s_skinop(context, e); break;
    }
}

/* Whether a list name can be executed: GL ignores an undefined name, not an
 * error, and the list being compiled is empty until glEndList (glNewList
 * dropped its old blocks). An empty list needs nothing either. */
static int dl_Runnable(GLuint list)
{
    return list != 0 && list < s_nlist && s_list[list].inuse && list != s_compiling
        && s_list[list].count != 0;
}

/*
 * A list calling a list does NOT recurse: the callers' places wait on this
 * stack, so 64 levels (GL_MAX_LIST_NESTING; a call past it is ignored) cost
 * no more of the caller's stack than one. One stack is enough: a list's
 * replay never reaches GLCallList (its calls are taken here).
 */
static struct { GLuint list, i; } s_callstack[DL_MAX_NESTING];

void GLCallList(GLcontext context, GLuint list)
{
    const dl_batch *e;
    GLuint l, i;
    int    depth;

    /* While a list is compiled, a call is recorded by name and, under
     * GL_COMPILE, not executed. */
    if (g_mglv3d_dl_record && dl_RecordOp(context, DL_OP_CALLLIST, NULL, list, 0))
        return;
    if (!dl_Runnable(list))
        return;

    /* Nothing replayed is recorded again. g_mglv3d_dl_record is clear
     * already unless a list is being compiled (GL_COMPILE_AND_EXECUTE). */
    s_replaying++;
    if (s_compiling != 0)
        dl_SetRecord();
    depth = 0;
    l = list;
    i = 0;
    for (;;)
    {
        if (i >= s_list[l].count)
        {
            if (depth == 0)
                break;
            depth--;
            l = s_callstack[depth].list;
            i = s_callstack[depth].i;
            continue;
        }
        e = &s_list[l].batch[i++];
        if (e->op == DL_OP_BLOCK)
            dl_ReplayBatch(context, (dl_batch *)e);
        else if (e->op == DL_OP_CALLLIST)
        {
            if (depth + 1 < DL_MAX_NESTING && dl_Runnable(e->name))
            {
                s_callstack[depth].list = l;
                s_callstack[depth].i    = i;
                depth++;
                l = e->name;
                i = 0;
            }
        }
        else
            dl_ReplayOp(context, e);
    }
    s_replaying--;
    if (s_compiling != 0)
        dl_SetRecord();
}
