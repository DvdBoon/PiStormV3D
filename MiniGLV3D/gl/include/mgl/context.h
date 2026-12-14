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
 * GLcontext_t holds MiniGL's GL-API bookkeeping (matrix stacks,
 * vertex/normal buffers, boolean GL_* state) around an embedded V3DDevice
 * device and V3DContext backend:
 *  - fog and scissor state live in the backend context (backend.fog_*,
 *    backend.scissor_*); backend.fog_mode is the one source of truth.
 *  - CurrentColor is an MGLColor (a plain r/g/b/a float struct);
 *    ClearDepth is a double.
 *  - textureObjects (+ textureObjectCount) holds the backend texture
 *    objects indexed by GL texture name; each V3DTexture owns its uploaded
 *    GPU memory (texture_mem), with no CPU-side copy. The texture BOUND to
 *    units 0 and 1 is backend.bound_texture[0] and [1]; texture.c binds by
 *    writing them. Units 2 and 3 keep only the name, in TexUnit[].Binding.
 *  - The colour buffer is RGBA8; a 16-bit target is stored as BGR565
 *    (Target565).
 *  - v3dWindow, v3dScreen, v3dBitMap, v3dRastPort, v3dLocked and
 *    Buffers[3] are the display; bitmapLock, vmembase and bprow are the
 *    bitmap lock and the direct framebuffer address and stride it provides
 *    (context.c).
 */

#ifndef __CONTEXT_H
#define __CONTEXT_H

#include "mgl/matrix.h"
#include "mgl/config.h"
#include "mgl/vertexbuffer.h"

#include "../../../backend/include/v3d_device.h"
#include "../../../backend/include/v3d_context.h"
#include "../../../backend/include/v3d_texture.h"

/* Amiga alignment for the OS structs intuition.h declares, and for
 * LockTimeHandle below. VBCC needs it told; GCC lays these out that way of its
 * own accord and only warns -Wunknown-pragmas at every include site, so the
 * pair is guarded, which changes no layout for either compiler. */
#ifdef __VBCC__
#pragma amiga-align
#endif

#include <intuition/intuition.h>

typedef struct LockTimeHandle_s
{
	ULONG s_hi, s_lo;
	ULONG e_freq;
} LockTimeHandle;

#ifdef __VBCC__
#pragma default-align
#endif

typedef struct GLcontext_t * GLcontext;

struct GLcontext_t;

typedef void (*DrawFn)(struct GLcontext_t *);

typedef enum
{
	MGLKEY_F1, MGLKEY_F2, MGLKEY_F3, MGLKEY_F4, MGLKEY_F5, MGLKEY_F6, MGLKEY_F7, MGLKEY_F8,
	MGLKEY_F9, MGLKEY_F10,
	MGLKEY_CUP, MGLKEY_CDOWN, MGLKEY_CLEFT, MGLKEY_CRIGHT
} MGLspecial;

typedef enum
{
	GLCS_TEXTURE = 0x01,
	GLCS_COLOR   = 0x02,
	GLCS_VERTEX  = 0x04,
	/* Vertex-array multitexture: unit 1's own GL_TEXTURE_COORD_ARRAY
	 * enable, set/cleared by GLEnableClientState/GLDisableClientState
	 * while ClientActiveTexture==1 -- see GatherVertexFromArray/
	 * GatherVertexFromIndex for the consuming side. */
	GLCS_TEXTURE1 = 0x08,
	/* GL_INDEX_ARRAY and GL_EDGE_FLAG_ARRAY: tracked so
	 * glEnableClientState accepts them, never drawn from -- see
	 * GLIndexPointer (vertexarray.c). */
	GLCS_INDEX    = 0x10,
	GLCS_EDGEFLAG = 0x20,
	/* GL_NORMAL_ARRAY. Unlike INDEX and EDGEFLAG above, this one IS drawn
	 * from: it is what lets an array draw carry a per-vertex normal instead
	 * of pinning every vertex to NormalBuffer[0]. See GLNormalPointer and
	 * GatherVertexFromArray (vertexarray.c). */
	GLCS_NORMAL   = 0x40,
	GLCS_MASK    = 0x7F,
} ClientStates;

typedef void (*KeyHandlerFn)(char key);
typedef void (*SpecialHandlerFn)(MGLspecial special_key);
typedef void (*MouseHandlerFn)(GLint x, GLint y, GLbitfield buttons);
typedef void (*IdleFn)(void);


/*
ArrayPointer and stride storage:

We define all pointers as UBYTE to avoid problems with badly aligned arrays.
*/


#define AP_FIXPOINT           1<<0
#define AP_COMPILED           1<<1
#define AP_CLIP_BYPASS        1<<2
#define AP_CHECK_OUTCODES     1<<3
#define AP_VOLATILE           1<<4 //current array range is "recycled" after drawing operation so it is okay to modify data in the current arrays.


/*
 * App-array data is always gathered into context->VertexBuffer[], so
 * texcoordsize/vertexsize record how many components the app supplied.
 * colormode is an MGLAColorMode (below). GL_INT vertex arrays set the
 * AP_FIXPOINT flag in `state` (set/cleared by GLVertexPointer, cleared by
 * GLInterleavedArrays); the gather step converts the ints with (float) --
 * see vertexarray.c's header comment.
 */
typedef enum
{
	MGLA_COLOR_UBYTE_RGB  = 0,
	MGLA_COLOR_UBYTE_RGBA = 1,
	MGLA_COLOR_FLOAT_RGB  = 2,
	MGLA_COLOR_FLOAT_RGBA = 3,

	/* glColorPointer(4, MGL_UBYTE_ARGB, ...): a real, distinct memory
	 * layout, not just a differently-named alias for RGBA. Byte order:
	 * byte0=A, byte1=R, byte2=G, byte3=B, a genuine 4-way permutation.
	 * See vertexarray.c's own GLColorPointer/GatherVertexFromArray
	 * comments for the gather-side implementation. */
	MGLA_COLOR_UBYTE_ARGB = 4,

	/* MGL_UBYTE_BGRA: byte0=B, byte1=G, byte2=R and, for size 4, byte3=A.
	 * Size 3 -> BGR, size 4 -> BGRA. */
	MGLA_COLOR_UBYTE_BGR  = 5,
	MGLA_COLOR_UBYTE_BGRA = 6
} MGLAColorMode;

typedef struct MGLAPointer_s
{
	GLubyte	*texcoords;	//application array
	GLint	texcoordstride;
	GLint	texcoordsize;	//1-4 as supplied by glTexCoordPointer; only the first 2 (u,v) are gathered -- q is stored as 1.0, so an array's q has no effect (glTexCoord4f's q does)

	/* Vertex-array multitexture: unit 1's own texcoord array, set by
	 * glTexCoordPointer while ClientActiveTexture==1 -- mirrors the unit-0
	 * fields above exactly. See GLCS_TEXTURE1 (this file) and
	 * GatherVertexFromArray/GatherVertexFromIndex (vertexarray.c/
	 * vertexelements.c) for the consuming side. */
	GLubyte	*texcoords1;	//application array, unit 1
	GLint	texcoordstride1;
	GLint	texcoordsize1;

	GLubyte	*colors;	//application array
	GLint	colorstride;
	ULONG	colormode;	//MGLAColorMode

	GLubyte	*verts;		//application array
	GLint	vertexstride;
	GLint	vertexsize;	//2-4 as supplied by glVertexPointer; w defaults to 1.0 if not supplied (size<4)

	//GL_EXT_compiled_vertex_arrays:
	GLuint	lockfirst;	//start of locked range
	GLsizei	locksize;
	GLuint	transformed;	//vertexbuffer offset

	GLbitfield	state;	//pipeline state (AP_##)

} MGLAPointer;


typedef struct GLarray_t
{
	/*
	** Vertex array
	*/

	GLint       size;           /* Number of elements per entry (mostly 3 or 4) */
	GLenum      type;           /* Data type of entries */
	GLsizei     stride;         /* How to reach the next array element */
	GLvoid*     pointer;        /* Pointer to the actual data */
} GLarray;

/*
 * Lighting state. GL 1.1's full per-light and material parameter set is stored
 * whether or not the shader consumes it yet, for one reason: glGetLightfv and
 * glGetMaterialfv must answer with what the application set, and a parameter
 * that is dropped on the way in cannot be answered with later. What is NOT
 * consumed is documented in gl.h rather than being silently absent here.
 *
 * MGL_MAX_LIGHTS is 8, GL 1.1's minimum and, in this driver, its maximum: the
 * lit shader unrolls each light inline because the QPU text assembler rejects
 * branch instructions, so the number of lights a variant supports is baked into
 * that variant. Variants exist for 2, 4 and 8 lights, so all eight can be
 * enabled at once.
 */
#define MGL_MAX_LIGHTS 8

/* User clip planes: GL 1.1's minimum, and what GL_MAX_CLIP_PLANES answers.
 * Each enabled one is a varying of the generated shaders (drawext.c). */
#define MGL_MAX_CLIP_PLANES 6

/* What glGetIntegerv(GL_MAX_TEXTURE_SIZE) answers AND what glTexImage2D
 * rejects above -- ONE number.
 *
 * It is V3D 4.2's OWN LIMIT, 4096; above it glTexImage2D records
 * GL_INVALID_VALUE and uploads nothing.
 *
 * V3D_MAX_MIP_LEVELS is 13, i.e. 4096 down to 1x1. An application that sizes
 * its textures from the answer downscales anything larger to fit it.
 *
 * COST: nothing, until an application asks for it.
 * A 4096x4096 RGBA8 level 0 would be 64MB plus a third for its chain, which is
 * the application's choice to make on a target with RAM to spare. */
#define MGL_MAX_TEXTURE_SIZE 4096

typedef struct MGLLight_t
{
	GLfloat     Ambient[4];
	GLfloat     Diffuse[4];
	GLfloat     Specular[4];

	/* EYE SPACE, not the coordinates the application passed. GL specifies that
	 * glLightfv(GL_POSITION) transforms its argument by the MODELVIEW MATRIX IN
	 * FORCE AT THE TIME OF THE CALL, so the transform happens in the setter and
	 * this field is already in eye coordinates. Getting that wrong is invisible
	 * in a scene that sets its lights under an identity modelview and wrong in
	 * every other one.
	 *
	 * The 4th component is the light's TYPE and must be preserved, not
	 * normalised away: w == 0 is a directional light, whose position is a
	 * direction, and w != 0 is a positional (point) light, whose direction
	 * varies per vertex. */
	GLfloat     Position[4];

	GLfloat     SpotDirection[3];
	GLfloat     SpotExponent;
	GLfloat     SpotCutoff;

	/* GL defaults (1,0,0): constant 1, no linear or quadratic falloff, i.e. no
	 * distance attenuation at all unless the application asks for it. */
	GLfloat     ConstantAttenuation;
	GLfloat     LinearAttenuation;
	GLfloat     QuadraticAttenuation;
} MGLLight;

typedef struct MGLMaterial_t
{
	GLfloat     Ambient[4];
	GLfloat     Diffuse[4];
	GLfloat     Specular[4];
	GLfloat     Emission[4];
	GLfloat     Shininess;
} MGLMaterial;

/* A buffer object (gl/src/buffer.c). The store is CPU memory; version counts
 * every change to its contents. gpu is the store's copy in GPU memory with
 * every 32-bit word byte-swapped (what the GPU reads for float attributes),
 * made at the first direct draw (vbo_GpuCopy) and current while gpu_version
 * equals version. */
#define MGL_VBO_SLOTS 5
/* Vertex blending and matrix palettes (gl/src/palette.c). */
#define MGL_MAX_VERTEX_UNITS     4
#define MGL_MAX_PALETTE_MATRICES 64
typedef struct MGLBufferObject_t
{
	GLboolean   used;
	GLboolean   mapped;
	GLenum      usage;
	GLenum      access;
	GLubyte    *data;
	GLsizeiptr  size;
	GLsizeiptr  capacity;
	ULONG       version;
	v3d_mem     gpu;
	ULONG       gpu_version;
	/* As an index buffer: the indices of type idx_type in the GPU's byte
	 * order (bytes as they are, shorts and ints swapped), current while
	 * idx_version equals version. */
	v3d_mem     idx_gpu;
	ULONG       idx_version;
	GLenum      idx_type;
	/* For byte attributes (a colour array): the store as it is, unswapped,
	 * current while raw_version equals version. */
	v3d_mem     raw;
	ULONG       raw_version;
} MGLBufferObject;

/*
 * A texture unit's state beyond units 0 and 1's context fields (GL 1.3,
 * GL_ARB_multitexture's four units and GL_ARB_texture_env_combine). Units 0
 * and 1 have their enable, binding, environment mode and colour in
 * Texture2D_State[], CurrentBinding / VirtualBinding, TexEnv[] and
 * TexEnvColor[]: every draw reads those. Units 2 and 3 have theirs here, in
 * the first four fields (unused for units 0 and 1); the combine state is here
 * for all four.
 * texture.c's tex_Unit* accessors pick the field for a unit. The per-unit
 * cube map, 3D texture and texgen state follow.
 */
#define MGL_TEXUNITS 4
typedef struct MGLTexUnit_t
{
	GLboolean   Enabled2D;          /* units 2, 3: glEnable(GL_TEXTURE_2D) */
	GLint       Binding;            /* units 2, 3: the bound texture's name */
	GLenum      EnvMode;            /* units 2, 3: GL_TEXTURE_ENV_MODE */
	GLfloat     EnvColor[4];        /* units 2, 3: GL_TEXTURE_ENV_COLOR */
	GLenum      CombineRGB;         /* GL_COMBINE_RGB */
	GLenum      CombineAlpha;       /* GL_COMBINE_ALPHA */
	GLenum      SourceRGB[3];       /* GL_SOURCEn_RGB */
	GLenum      SourceAlpha[3];     /* GL_SOURCEn_ALPHA */
	GLenum      OperandRGB[3];      /* GL_OPERANDn_RGB */
	GLenum      OperandAlpha[3];    /* GL_OPERANDn_ALPHA */
	GLfloat     RGBScale;           /* GL_RGB_SCALE: 1, 2 or 4 */
	GLfloat     AlphaScale;         /* GL_ALPHA_SCALE: 1, 2 or 4 */

	/*
	 * GL_ARB_texture_cube_map and texture coordinate generation per unit
	 * (texcube.c). The cube-map enable and binding are
	 * here for all four units -- a cube map takes precedence over the unit's
	 * 2D texture, and its binding is a separate one (GL 1.3 3.8.12). Texgen:
	 * S, T and R of units 1-3 and R of unit 0 here; unit 0's S and T are in
	 * TextureGenS/T_State, TexGenModeS/T and their planes, which every draw
	 * of the variant path reads (draw.c, v_GenTexCoords). texcube.c's
	 * tex_Gen* accessors pick the field for a unit and coordinate.
	 */
	GLboolean   EnabledCube;        /* glEnable(GL_TEXTURE_CUBE_MAP) */
	GLint       CubeBinding;        /* the GL_TEXTURE_CUBE_MAP binding's name */
	GLboolean   GenOn[3];           /* GL_TEXTURE_GEN_S, _T, _R (unit 0: R only) */
	GLenum      GenMode[3];         /* GL_TEXTURE_GEN_MODE (unit 0: R only) */
	GLfloat     ObjectPlane[3][4];  /* GL_OBJECT_PLANE (unit 0: R only) */
	GLfloat     EyePlane[3][4];     /* GL_EYE_PLANE, through the inverse modelview */
	/* GL 1.2's 3D texture, enable and binding: below the cube map
	 * and above the 2D texture in precedence, drawn as a cube map is. */
	GLboolean   Enabled3D;          /* glEnable(GL_TEXTURE_3D) */
	GLint       Binding3D;          /* the GL_TEXTURE_3D binding's name */
} MGLTexUnit;

/* Framebuffer and renderbuffer objects: defined in gl/src/fbo.c. */
struct MGLFramebuffer_t;
struct MGLRenderbuffer_t;

struct GLcontext_t
{
	/*
	** The primitive with which glBegin was called,
	** or GL_BASE if outside glBegin/glEnd
	*/

	GLenum      CurrentPrimitive;

	/*
	** Current error
	*/
	GLenum      CurrentError;

	/*
	** The ModelView/Projection matrix stack.
	** Note that the topmost (= current) matrix is not the
	** top of the stack, but rather one of the ModelView[]/Projection[] below.
	** This makes copying the matrices unnecessary...
	*/
	int         ModelViewStackPointer;
	Matrix      ModelViewStack[MODELVIEW_STACK_SIZE];

	int         ProjectionStackPointer;
	Matrix      ProjectionStack[PROJECTION_STACK_SIZE];

	/*
	** The current ModelView/Projeciton matrix.
	** The matrix multiplication routine will switch between those
	** two to avoid copying stuff.
	*/
	GLuint      ModelViewNr;
	Matrix      ModelView[2];

	#define     CurrentMV (&(context->ModelView[context->ModelViewNr]))
	#define     SwitchMV  context->ModelViewNr = !(context->ModelViewNr)

	GLuint      ProjectionNr;
	Matrix      Projection[2];

	#define     CurrentP (&(context->Projection[context->ProjectionNr]))
	#define     SwitchP  context->ProjectionNr = !(context->ProjectionNr)

	// The current matrix mode
	GLuint      CurrentMatrixMode;


	/*
	** flexible buffer reserved for vertexarrays
	*/

	GLfloat   * WBuffer;

	/* glArrayElement's recorded indices. THIRTY-TWO BIT, so an index of 65536
	 * or more reaches its own vertex. */
	GLuint    * ElementIndex;

	/* glArrayElement(i) must behave like real OpenGL and use the CURRENT
	 * texcoord (as of THIS call) for any vertex whose
	 * GL_TEXTURE_COORD_ARRAY isn't bound -- e.g. a model renderer that
	 * calls glTexCoord2f() then glArrayElement() per vertex, inside one
	 * glBegin/glEnd block, because its texcoords are per-seam-corner and
	 * not indexable by vertex the way position/color are. Gathering is
	 * deferred to GLEnd/GLDrawElements, and by then the live
	 * CurrentTexS/CurrentTexT have been overwritten by every later
	 * glTexCoord2f call in the same primitive: reading them there would
	 * stamp every vertex of a strip/fan with the LAST vertex's texcoord.
	 * So GLArrayElement (vertexbuffer_min.c) snapshots CurrentTexS/T into
	 * these parallel arrays at the same slot as ElementIndex;
	 * GatherVertexFromIndex (vertexelements.c) reads the snapshot for that
	 * slot instead of the live scalar, but only when gathering the
	 * internal GLEnd-driven batch (indices == context->ElementIndex) -- a
	 * direct glDrawElements() call with the caller's own index array never
	 * populates these, so it uses the live CurrentTexS/T scalar. */
	GLfloat   * ElementTexS;
	GLfloat   * ElementTexT;

	/*
	** Vertex buffers
	** A call to glVertex*() will fill one entry of the vertex buffer
	** with the current data. glEnd() will go over this data and
	** draw the primitives based on this.
	*/

	MGLVertex * VertexBuffer;
	GLuint      VertexBufferPointer;        // Next free entry
	GLuint      VertexBufferSize;           // Size of the buffer

	/*
	** Surgeon: normal buffer, with the position in the buffer recorded
	** in glVertex*() functions.
	*/

	MGLNormal * NormalBuffer;
	GLuint	    NormalBufferPointer;

	/*
	** Current colors
	*/
	GLuint      ClearColor;
	double      ClearDepth;
	MGLColor    CurrentColor;

	/* Surgeon's. Set by every glColor, cleared by glBegin: TRUE at the draw
	 * means a colour was set inside the block, which GL_FLAT and the
	 * multitexture colour read (draw.c, d_FlatWanted, mt_colour). */
	GLboolean   UpdateCurrentColor;

	GLfloat     CurrentTexS, CurrentTexT, CurrentTexQ;
	/* Nothing reads or writes CurrentTexQValid or CurrentCullSign (below);
	 * both stay so the GLcontext layout does not move. */
	GLboolean   CurrentTexQValid;
	/*
	** The flag indicates wether the combined matrix is valid or not.
	** If it indicates GL_TRUE, the CombinedMatrix field contains the
	** product of the ModelView and Projection matrix.
	*/
	GLboolean   CombinedValid;
	Matrix      CombinedMatrix;

	/*
	** Scale factors for the transformation of normalized coordinates
	** to window coordinates. The *x and *y values are set by glViewPort.
	** *z is set by glDepthRange, which also sets near and far.
	** Single precision -- surgeon: double precision not needed.
	*/

	GLfloat    sx,ax;
	GLfloat    sy,ay;
	GLfloat    sz,az;
	GLdouble    near,far;

	GLuint	    ClipFlags;	//surgeon: viewport flags used with guardband clipping
	GLboolean    GuardBand;	//surgeon

	// CullFace mode
	GLenum      CurrentCullFace;
	GLenum      CurrentFrontFace;

	// Unused, see CurrentTexQValid
	GLint	    CurrentCullSign;

	// Pixel states
	GLint       PackAlign;
	GLint       UnpackAlign;

	/*
	** GL Rendering States
	*/
	GLboolean   AlphaTest_State;
	GLboolean   Blend_State;
	GLboolean   Texture2D_State[MAX_TEXUNIT];
	GLboolean   TextureGenS_State;
	GLboolean   TextureGenT_State;
	GLboolean   Fog_State;
	GLboolean   Scissor_State;
	GLboolean   CullFace_State;
	GLboolean   DepthTest_State;
	GLboolean   PointSmooth_State;
	GLboolean   Dither_State;
	GLboolean   ZOffset_State;
	/* GL_POLYGON_OFFSET_FILL's own flag, separate from ZOffset_State
	 * (MGL_Z_OFFSET): the two entry points carry different quantities --
	 * see ZOffset below. */
	GLboolean   PolygonOffsetFill_State;

	/* Per-channel write enable, glColorMask. Real GL default is TRUE for
	 * all 4 (nothing masked). Read fresh every draw call by
	 * gl_EmitCullBlendState (draw.c), same "rebuild from live GL state"
	 * pattern as Blend_State/CullFace_State -- an application can change
	 * it between draws within a single frame, so it cannot be set once per
	 * render pass the way gl_EnsureDrawState's other state is. See
	 * gl_EmitCullBlendState for the v3d_OP_COLOR_WRITE_MASKS bit layout. */
	GLboolean   ColorMaskR;
	GLboolean   ColorMaskG;
	GLboolean   ColorMaskB;
	GLboolean   ColorMaskA;

	/*
	** 'Internal' states
	*/

	GLboolean   FogDirty;

	GLdouble    FogStart;
	GLdouble    FogEnd;

	/*
	** Drawing and clipping functions for the current primitive
	*/

	DrawFn      CurrentDraw;

	/*
	** V3D backend (see this file's header comment).
	*/

	/* Named "backend", not "context" -- almost every MiniGL function takes
	 * a parameter literally named `context` (GLcontext context), and
	 * `context->context` would be a needless readability/typo trap. */
	V3DDevice               device;
	V3DContext               backend;

	/* This struct's own allocation record: MGLCreateContext and its
	 * FromWindow/FromBitMap variants allocate the context with
	 * v3d_mem_alloc (MEMF_CLEAR). Held directly on the struct;
	 * ctx_FreeSelf (context.c) frees it through a copy, since the
	 * record lives in the block it frees. */
	v3d_mem                 selfMem;

	struct Window *         v3dWindow;
	struct Screen *         v3dScreen;

	/* The window for IDCMP input, read by MGLMainLoop (others.c) --
	 * NOT the same signal as v3dWindow (which means "true windowed
	 * RENDERING mode, v3dBitMap is the real render target" throughout
	 * this codebase). In real windowed mode, inputWindow == v3dWindow
	 * (one window serves both purposes). In fullscreen mode, v3dWindow
	 * stays NULL (correctly, for every other v3dWindow-fork in this
	 * codebase) but inputWindow points at a borderless backdrop
	 * window opened purely so Intuition has somewhere to deliver
	 * keyboard/mouse messages -- a bare Screen has no message port of
	 * its own. Input handling must therefore use this field, never
	 * v3dWindow, which is NULL in fullscreen. */
	struct Window *         inputWindow;

	GLboolean		ArrayTexBound;

	GLint                   CurrentBinding;

	//Multitexture
	GLint                   VirtualBinding;
	GLuint			VirtualTexUnits; //Surgeon
	GLuint	    		ActiveTexture; //THF
	/* Vertex-array multitexture: the CLIENT active texture unit
	 * (glClientActiveTextureARB), which array glTexCoordPointer/
	 * glEnableClientState(GL_TEXTURE_COORD_ARRAY) target -- kept as its own
	 * field rather than reusing ActiveTexture above (the SERVER active
	 * unit, for binding/texenv) since real GL spec keeps these
	 * independent. */
	GLuint			ClientActiveTexture;

	V3DTexture **           textureObjects;   /* indexed by GL texture name (glGenTextures) */
	GLint                   textureObjectCount;
	struct ScreenBuffer *   Buffers[3];   /* multi-buffering (fullscreen, 2 or 3 buffers requested): [0] and [1], and [2] at three; NULL otherwise */
	struct BitMap *         v3dBitMap; // If in windowed mode
	struct RastPort *       v3dRastPort; // for windowed ClipBlit mode
	int                     BufNr;        /* double buffering: the back buffer being rendered into */
	int                     NumBuffers;   /* 2 or 3 = multi-buffering; 0 = single buffer (fullscreen or windowed) */

	APTR                    bitmapLock;   /* handle from LockBitMapTags */
	ULONG                   vmembase;     /* direct framebuffer address, from bitmapLock */
	ULONG                   bprow;        /* bytes per row, from bitmapLock */

	GLboolean               v3dLocked;

#ifdef AUTOMATIC_LOCKING_ENABLE
	GLenum                  LockMode;
	LockTimeHandle          LockTime;
#endif
	GLboolean               DoSync;       /* MGLEnableSync: WaitTOF before each render submit. Off by default */

	GLenum                  TexEnv[MAX_TEXUNIT];
	GLenum                  CurTexEnv;
	/*
	 * FOUR GLenum-sized slots, in use below as RequestedBuffers,
	 * CurPolygonModeBack, CloseWorkbench and PerspectiveMapping_State.
	 */
	/* Buffer count the application ASKED mglChooseNumberOfBuffers for, not the
	 * count it got: windowed mode is always single-buffered, and fullscreen gives
	 * 2 for a request of 2 and 3 for a request of 3 or more -- 1 without
	 * VideoCore.card's vertical blank interrupt, and fewer when a buffer
	 * cannot be allocated (context.c, vid_OpenDisplay). glDrawBuffer/
	 * glReadBuffer validate the BACK names against this, so a program that
	 * asked for double buffering may name the second buffer and one that never
	 * asked gets GL 1.1's GL_INVALID_OPERATION. */
	GLuint                  RequestedBuffers;
	/* glPolygonMode's BACK mode; CurPolygonMode is the front one. GL keeps a
	 * mode per face and glGetIntegerv(GL_POLYGON_MODE) returns both. */
	GLenum                  CurPolygonModeBack;
	/* mglProposeCloseDesktop's request, captured when the display opens so the
	 * close path reopens the Workbench only if THIS context closed it. The
	 * request itself stays a file static like the other mglChoose* ones, but a
	 * static in the resident library is per-LIBRARY, so without this capture
	 * one program's choice would reach the next. */
	GLboolean               CloseWorkbench;
	/* mglSetState(MGL_PERSPECTIVE_MAPPING)'s flag, stored so glIsEnabled can
	 * answer it. Nothing reads it to render: perspective correction is not
	 * optional on this hardware and the non-perspective CL packet is never
	 * emitted, so this records what the application asked for, the way the
	 * state-only capabilities below do. Defaults GL_TRUE, which is what
	 * the hardware does. */
	GLboolean               PerspectiveMapping_State;

	GLfloat                 FogRange;
	GLfloat                 FogMult;
	GLenum                  ShadeModel;
	GLboolean               DepthMask;

	GLboolean               NoMipMapping;
	GLboolean               NoFallbackAlpha;

	KeyHandlerFn            KeyHandler;
	MouseHandlerFn          MouseHandler;
	SpecialHandlerFn        SpecialHandler;
	IdleFn                  Idle;
	GLboolean               Running;

	GLenum              SrcAlpha;
	GLenum              DstAlpha;
	GLboolean               AlphaFellBack;

	GLfloat                 InvRot[9];

	GLboolean       InvRotValid;
	GLboolean       WOne_Hint;
	GLboolean       FixpointTrans_Hint; //Surgeon

	/* MGLSetZOffset and glPolygonOffset are different quantities.
	 * glPolygonOffset's `units` are MULTIPLES OF THE MINIMUM RESOLVABLE
	 * DEPTH DIFFERENCE (the GL definition, and what the DEPTH_OFFSET
	 * packet's field means). MGLSetZOffset's value is a DIRECT depth delta
	 * in [0,1]. Passing a value like 0.0009 as
	 * an MRD multiple makes it vanish.
	 *
	 * So they are tracked separately and draw.c converts the ZOffset one.
	 * ZOffset is the MGLSetZOffset value verbatim. */
	GLfloat         ZOffset;              /* MGLSetZOffset: direct [0,1] delta */
	GLfloat         PolygonOffsetFactor;  /* glPolygonOffset: slope factor */
	GLfloat         PolygonOffsetUnits;   /* glPolygonOffset: MRD multiples */

	void           *PaletteData;
	GLenum          PaletteFormat;
	GLint           PaletteSize;

/* Begin Joe Sera */
	/*
	** GL Current Modes and States for glGetIntegerv
	*/
	GLint CurPolygonMode ;      /* GL_POLYGON_MODE       */
	GLint CurShadeModel ;       /* GL_SHADE_MODEL        */
	GLint CurBlendSrc ;         /* GL_BLEND_SRC          */
	GLint CurBlendDst ;         /* GL_BLEND_DST          */
	GLint CurUnpackRowLength ;  /* GL_UNPACK_ROW_LENGTH  */
	GLint CurUnpackSkipPixels ; /* GL_UNPACK_SKIP_PIXELS */
	GLint CurUnpackSkipRows ;   /* GL_UNPACK_SKIP_ROWS   */

/* End Joe Sera */

/* Begin Joe Sera */
	/*
	 * RESERVED, two more 4-byte slots -- GLboolean is unsigned int here, so
	 * these hold anything the GLenum-sized four above could.
	 */
	GLboolean unused_5 ;
	GLboolean unused_6 ;


/* End Joe Sera */

	/*
	** Client state
	*/

	GLbitfield      ClientState;        /* Current client state mask */

	/* Whether THIS glBegin/glEnd sequence used glArrayElement: reset to
	 * GL_FALSE by GLBegin (vertexbuffer_min.c), set GL_TRUE by
	 * GLArrayElement (same file), and checked by GLEnd to decide whether
	 * to draw the sequence through GLDrawElements. GLEnd must not use the
	 * PERSISTENT ClientState&GLCS_VERTEX bit for this: a client may leave
	 * GL_VERTEX_ARRAY permanently enabled for ITS OWN array-based
	 * rendering (standard, portable OpenGL usage) while ALSO, separately,
	 * issuing plain glVertex-based immediate-mode sequences elsewhere.
	 * Real OpenGL semantics distinguish "is GL_VERTEX_ARRAY enabled" from
	 * "did THIS SPECIFIC sequence call glArrayElement" -- these are
	 * independent. GLDrawArrays/GLDrawElements's own use of
	 * ClientState/GLCS_VERTEX is unrelated. */
	GLboolean	UsedArrayElement;

	MGLAPointer	ArrayPointer;
	GLboolean	VertexArrayPipeline;

	GLfloat         MinTriArea;         /* Minimal area of triangles to be drawn -- stored by MGLMinTriArea, read by nothing */

	GLfloat         CurrentPointSize;   /* diameter */

	GLubyte*        GeneratedTextures;  /* Array to keep track of generated textures */

	/* The GL-visible viewport and scissor rectangles, kept solely so
	 * glGetIntegerv can answer GL_VIEWPORT and GL_SCISSOR_BOX with all four
	 * elements. The driver's own copies cannot be handed back: ax/ay/sx/sy
	 * are a centre and a half-extent in a top-origin frame, and
	 * backend.scissor_y is likewise flipped. Order is GL's: x, y, width,
	 * height, with y measured from the bottom. */
	GLint           ViewportBox[4];
	GLint           ScissorBox[4];

	/* glLineWidth's value: width in pixels, GL default 1.0, read by
	 * gl_EmitCullBlendState (draw.c) at every draw. */
	GLfloat         CurrentLineWidth;

	/* What glTexGeni asked for, per coordinate. Defaults to GL_EYE_LINEAR,
	 * GL's own default. */
	GLenum          TexGenModeS;
	GLenum          TexGenModeT;

	/* The plane equations the two linear texgen modes are defined by.
	 * GL defaults: S = (1,0,0,0), T = (0,1,0,0), for both the object and
	 * the eye set.
	 *
	 * The EYE planes are stored ALREADY TRANSFORMED by the inverse of the
	 * modelview that was current when glTexGenfv was called, which is what GL
	 * specifies -- the transform happens once at specification time, not per
	 * vertex, so a later modelview change does not move the plane. */
	GLfloat         ObjectPlaneS[4];
	GLfloat         ObjectPlaneT[4];
	GLfloat         EyePlaneS[4];
	GLfloat         EyePlaneT[4];

	/* THE current texture coordinate, per unit. GL says this is persistent
	 * state that each glVertex captures; GLVertex4f latches these exactly as
	 * it latches CurrentColor.
	 *
	 * These hold SLOT-READY values, which is why they are separate from
	 * CurrentTexS/CurrentTexT above: those keep the RAW s,t that the vertex
	 * array gather falls back on, while glTexCoord4f stores s/q and t/q here
	 * -- its Glide-shim callers supply s,t already divided by w. */
	GLfloat         CurTexU0, CurTexV0, CurTexQ0;
	GLfloat         CurTexU1, CurTexV1;

	/* The state behind the index, edge-flag and read-buffer entry points.
	 *
	 * None of it reaches a pixel. The current index and the index array have
	 * no effect in RGBA mode, the only mode this context has. The edge flag
	 * and its array only mark boundary edges for glPolygonMode
	 * GL_LINE/GL_POINT, which the rasterizer draws from the triangles it is
	 * given, leaving no edge out -- see GLEdgeFlag's own comment. The read
	 * buffer is GL_FRONT or, when two or more buffers were requested, GL_BACK,
	 * and GLReadPixels reads the frame being drawn either way. What an
	 * application CAN observe is the state itself, through the queries -- so
	 * it is kept, with GL's defaults. */
	GLfloat         CurrentIndex;          /* GL_CURRENT_INDEX, default 1 -- GL keeps it as a float */
	GLboolean       CurrentEdgeFlag;       /* GL_EDGE_FLAG, default GL_TRUE */
	GLenum          ReadBufferMode;        /* GL_READ_BUFFER, default GL_FRONT */
	const GLvoid   *IndexArrayPointer;     /* glIndexPointer, default NULL */
	GLenum          IndexArrayType;        /* GL_INDEX_ARRAY_TYPE, default GL_FLOAT */
	GLsizei         IndexArrayStride;      /* GL_INDEX_ARRAY_STRIDE, as given, default 0 */
	const GLvoid   *EdgeFlagArrayPointer;  /* glEdgeFlagPointer, default NULL */
	GLsizei         EdgeFlagArrayStride;   /* GL_EDGE_FLAG_ARRAY_STRIDE, as given, default 0 */

	/* Three capabilities MGLSetState names explicitly, since it records
	 * GL_INVALID_ENUM for one it does not know -- two of them STATE ONLY:
	 *  - GL_POLYGON_OFFSET_LINE / GL_POLYGON_OFFSET_POINT offset polygons drawn
	 *    in line or point polygon mode. GL_LINE draws as real lines here
	 *    by the rasterizer's own fill bits (CFG_BITS, set in draw.c) rather
	 *    than as offsettable polygons, so neither offset has anything to apply
	 *    to. draw.c's depth offset reads PolygonOffsetFill_State, never these
	 *    two.
	 *  - GL_SHARED_TEXTURE_PALETTE_EXT, which is not state only: enabled, the
	 *    shared palette wins over a texture's own, and switching it expands
	 *    every texture with both again (texture.c, tex_PalSharedChanged).
	 * Stored so glIsEnabled and the getters answer truthfully. GL's default for
	 * all three is disabled. */
	GLboolean       PolygonOffsetLine_State;
	GLboolean       PolygonOffsetPoint_State;
	GLboolean       SharedTexturePalette_State;

	/* The pack half of the pixel store state for glReadPixels (PackAlign is
	 * further up): row length, the two skips and byte swapping shape the
	 * destination of every read (others.c, GLReadPixels). GL_PACK_LSB_FIRST
	 * is stored and answered but only matters for GL_BITMAP, which an RGBA
	 * context without a stencil buffer never reads. GL defaults: 0 / FALSE. */
	GLint           PackRowLength;
	GLint           PackSkipPixels;
	GLint           PackSkipRows;
	GLboolean       PackSwapBytes;
	GLboolean       PackLsbFirst;

	/* TRUE for a render pass that continues a frame after a pass split
	 * (gl_FrameBegin's force_new_pass branch: a mid-frame colour/depth clear
	 * or a mid-frame glReadPixels). Such a pass loads the depth its
	 * intermediate pass stored, and that load must not count as the
	 * application relying on depth persisting across FRAMES
	 * (depth_persist_seen, v3d_context.h) -- otherwise one readback would
	 * turn the depth-store skip off for the rest of the session. */
	GLboolean       PassContinuesSplit;

	/* THE TEXTURE MATRIX, GL 1.1's GL_TEXTURE matrix mode, unit 0's (units 1
	 * to 3 have TexUnitMat below). Every matrix-mode selector has its own
	 * GL_TEXTURE arm: CMATRIX/OMATRIX/SMATRIX below and the selectors in
	 * GLLoadIdentity, GLPushMatrix and GLPopMatrix (matrix.c).
	 *
	 * The double-buffered Texture[2] pair mirrors ModelView/Projection so
	 * CMATRIX/OMATRIX/SMATRIX handle it the same way, with one extra arm
	 * each (below). */
	GLuint      TextureNr;
	Matrix      Texture[2];
	int         TextureStackPointer;
	Matrix      TextureStack[TEXTURE_STACK_SIZE];

	/* MGLCreateContextFromWindow: TRUE when v3dWindow belongs to the
	 * APPLICATION, not to us -- it handed us an already-open window to
	 * render into instead of letting the driver open its own.
	 *
	 * THE POLARITY: this says "external", never "owns". A context is allocated
	 * with MEMF_CLEAR, so every field starts at zero, and zero means "the
	 * driver owns the window", which is what every other path needs.
	 *
	 * vid_CloseWindow consults it for two calls only: CloseWindow, and
	 * UnlockPubScreen -- an adopted window's screen was never locked by us
	 * either, and unlocking a pubscreen we did not lock would corrupt its lock
	 * count. Everything else in teardown is ours and is freed regardless. */
	GLboolean   ExternalWindow;

	/* MGLCreateContextFromBitMap: TRUE when v3dBitMap belongs to the
	 * APPLICATION -- it handed us a bitmap to render into and does its own
	 * presentation. Distinct from ExternalWindow, which means the opposite
	 * split: their window, OUR offscreen bitmap.
	 *
	 * Same polarity discipline and the same reason: MEMF_CLEAR makes zero mean
	 * "the driver owns the bitmap", which is what every other path does, so
	 * vid_CloseWindow calls FreeBitMap for them.
	 *
	 * It also suppresses the ClipBlit in MGLSwitchDisplay. There is no window
	 * to blit into -- v3dWindow is NULL for these contexts -- and more
	 * importantly the host is presenting this bitmap itself, so a blit from us
	 * would be wrong even if there were somewhere to send it. This is what lets
	 * a program composite our output alongside another renderer's instead of
	 * the two fighting over one window. */
	GLboolean   ExternalBitMap;

	/* LIGHTING STATE. glEnable(GL_LIGHTING) and the GL_LIGHTi flags, the eight
	 * lights, the front material, the light model, and the folded products the
	 * lit vertex shader's uniform tail is written from.
	 *
	 * Lit draws are selected by Lighting_State AND a non-zero LightMask -- GL
	 * lights nothing when GL_LIGHTING is on but every light is off, and that is
	 * not the same as lighting being disabled, because the material's emission
	 * and the light-model ambient still apply. Both conditions are read in
	 * draw.c; neither is sufficient alone. */
	GLboolean   Lighting_State;
	MGLLight    Light[MGL_MAX_LIGHTS];
	MGLMaterial Material;

	/* GL_LIGHT_MODEL_AMBIENT, and GL_LIGHT_MODEL_TWO_SIDE, which draw.c's
	 * two-pass emit reads (see BackMaterial below and the note in gl.h).
	 * GL_LIGHT_MODEL_LOCAL_VIEWER selects the local-viewer shaders, which work
	 * out the view direction per vertex (draw.c, d_LitTier). */
	GLfloat     LightModelAmbient[4];
	GLboolean   LightModelTwoSide;
	GLboolean   LightModelLocalViewer;
	GLboolean   LightModelSeparateSpecular;   /* GL_LIGHT_MODEL_COLOR_CONTROL */

	/* Which lights are enabled, bit i for GL_LIGHTi. A MASK and not a count,
	 * because the shader's uniform tail is COMPACTED: whichever lights are on
	 * are written into tail slots 0..n-1 in ascending light order, so two draws
	 * with the same NUMBER of lights but different lights enabled need different
	 * uniform blocks. The uniform memo key therefore carries the mask, not the
	 * count -- the count is a function of the mask.
	 *
	 * Any set of lights may be on, with or without light 0. GL gives light 0 a
	 * default diffuse and specular of (1,1,1,1) while lights 1-7 get
	 * (0,0,0,1). */
	GLuint      LightMask;

	/* Bumped by every glLight*, glMaterial*, glLightModel* and by MGLSetState on
	 * GL_LIGHTING or a GL_LIGHTi. The uniform memo in draw.c compares it, the
	 * same way g_mglv3d_combined_serial covers the modelview and InvRot: without
	 * it a second lit draw in one frame reuses the first draw's uniform block,
	 * because every other term of that key still matches. */
	GLuint      LightSerial;

	/* THE FOLD, recomputed by light_Fold whenever any of the above changes.
	 * These are what the uniform tail is written from, so the per-draw path does
	 * no light x material arithmetic at all.
	 *
	 * LitBase is the whole light-independent term: material emission, plus the
	 * light-model ambient times the material ambient, plus each ENABLED light's
	 * ambient times the material ambient. Its alpha is the material diffuse
	 * alpha, which is what GL gives a lit vertex.
	 *
	 * LitDiffuse[i] is light i's diffuse times the material diffuse, per
	 * channel. Only the enabled lights' entries are meaningful, and they are
	 * indexed by LIGHT NUMBER here -- the compaction into tail slots happens at
	 * uniform-write time, not here, so that this array can be read by light
	 * number when answering glGetLightfv.
	 *
	 * LitSpecular[i] is light i's specular times the material specular, same
	 * indexing. */
	GLfloat     LitBase[4];
	GLfloat     LitDiffuse[MGL_MAX_LIGHTS][3];
	GLfloat     LitSpecular[MGL_MAX_LIGHTS][3];

	/* GL_DRAW_BUFFER, default GL_FRONT. Read only by the glGet query --
	 * drawing goes to the buffer being rendered into whatever it says. */
	GLenum      DrawBufferMode;

	/*
	 * GL_NORMAL_ARRAY (glNormalPointer).
	 *
	 * NormalArrayStride is kept as the application gave it, for the
	 * GL_NORMAL_ARRAY_STRIDE query; NormalArrayStep is the resolved byte step
	 * the gather actually walks, so the draw path never re-derives it.
	 */
	const GLvoid *NormalArrayPointer;
	GLenum        NormalArrayType;
	GLsizei       NormalArrayStride;
	GLint         NormalArrayStep;

	/*
	 * GL_COLOR_MATERIAL: the named material component tracks the per-vertex
	 * colour.
	 *
	 * ColorMaterialMode is stored as GL's own token so glGet can answer
	 * GL_COLOR_MATERIAL_PARAMETER with what was set; light_Fold reads it to
	 * pick the component the colour replaces. The face is stored for the same
	 * reason and is read only by draw.c's two-sided emit (see BackMaterial).
	 *
	 * THE SECOND FOLD. Every tracked term is LINEAR in the vertex colour, so
	 * each one folds to K0 + K1 * C with both halves known once the state is
	 * set. K0 is the existing LitBase/LitDiffuse/LitSpecular -- with the
	 * tracked material component taken as zero there -- and the three arrays
	 * here are K1. With colour material off every K1 is zero, which is why the
	 * K1 words follow words 0..34 of the uniform tail: those keep their
	 * meaning for the five shaders that read them.
	 *
	 * LitBaseC's alpha is the alpha half of the same split: GL gives a lit
	 * vertex the material DIFFUSE alpha, so tracking diffuse makes the vertex
	 * colour's own alpha the answer.
	 */
	GLboolean   ColorMaterial_State;
	GLenum      ColorMaterialFace;
	GLenum      ColorMaterialMode;
	GLfloat     LitBaseC[4];
	GLfloat     LitDiffuseC[MGL_MAX_LIGHTS][3];
	GLfloat     LitSpecularC[MGL_MAX_LIGHTS][3];

	/*
	 * GL_TEXTURE_ENV_COLOR, per unit as the mode is (GL 1.1 3.8.9). Read by
	 * GL_BLEND, the one mode whose equation has a constant in it, and by
	 * GL_COMBINE's GL_CONSTANT source. GL's default is (0,0,0,0).
	 */
	GLfloat     TexEnvColor[MAX_TEXUNIT][4];

	/*
	 * The frame submission task (context.c). Everything the task needs lives
	 * in the privately allocated struct behind this pointer, which no client
	 * header describes.
	 */
	struct MGLSubmitter *   submitter;

	/*
	 * Double buffering: each ScreenBuffer's base address and stride, read once
	 * in vid_OpenDisplay. The bitmaps live as long as the screen once each has
	 * been displayed, so the flip points vmembase at the new back buffer by
	 * assignment rather than taking a lock per frame.
	 */
	ULONG                   BufVmembase[3];
	ULONG                   BufBprow[3];

	/*
	 * TRUE once a vertex in VertexBuffer carries w != 1 or q != 1, which is
	 * what selects draw.c's real-w shader pair. GLVertex4f sets it from the
	 * two words it has just stored and GLBegin clears it, so a draw reads the
	 * answer instead of scanning for it.
	 */
	GLboolean               VBRealW;

	/*
	 * The asynchronous flip. dbufPort receives ChangeScreenBuffer's
	 * SafeMessage, which says the buffer that flip displaced is off display
	 * and can be drawn into. NULL below three buffers and when the port could
	 * not be made, which leaves the flip synchronous.
	 */
	struct MsgPort *        dbufPort;

	/*
	 * How many flips have been queued whose SafeMessage has not come back.
	 * The frame blocks only while this reaches NumBuffers - 1, which at three
	 * buffers happens only when the application outruns the display.
	 */
	int                     flipsOut;

	/*
	 * The buffer on display. Tracked rather than derived: 1 - BufNr is only
	 * the other buffer when there are two of them.
	 */
	int                     ShownNr;

	/*
	 * The HVS display-list layout, discovered at open (mgl_FindPlaneWord) and
	 * all zero when it was not. hvsAddrWord is the index of the plane's pixel
	 * address within a list -- 6 on a scaled screen, 5 on a native one -- and
	 * hvsList holds the offset of each list copy, of which the card keeps two
	 * while its vertical blank interrupt is live. ImmediateFlip says the flip
	 * writes those words itself instead of calling ChangeScreenBuffer.
	 */
	ULONG                   hvsList[2];
	int                     hvsLists;
	int                     hvsAddrWord;
	GLboolean               ImmediateFlip;

	/* How often the plane's address word held one of our other buffers rather
	 * than the one being displaced, and the flip adopted it instead of giving
	 * up. Nonzero means something outside this driver writes that word. */
	int                     hvsResyncs;

	/*
	 * What the frame tests, instead of DoSync itself: only a single-buffered
	 * fullscreen frame waits for the blank here, because with two buffers or
	 * more the flip waits for it. Resolved by mgl_ResolveSyncWait on every
	 * path that can change DoSync or the buffer count, so the frame reads one
	 * boolean.
	 */
	GLboolean               SyncWait;

	/*
	 * Which buffer each outstanding render targets, and the render frame
	 * count to wait on for it. backend.render_pending says one is outstanding
	 * but not which, which is all the flip needs while it waits for the render
	 * it has itself just submitted. The count is monotonic, so passing a later
	 * stamp implies every earlier one.
	 */
	GLboolean               BufRenderPending[3];
	GLubyte                 BufRenderFrame[3];

	/*
	 * Flipping one frame behind: the buffer rendered last frame, held back so
	 * this frame's render has somewhere to run while the display changes.
	 * -1 = nothing held back. FlipBehind is the resolved "three buffers and
	 * our own plane write", so the frame tests one boolean.
	 */
	int                     PendingShow;
	GLboolean               FlipBehind;

	/*
	 * The HVS plane is not ours at the moment -- another screen owns it, which
	 * is what opening or closing one does. The layout (hvsAddrWord, the word
	 * index) is kept so recovery is a couple of reads rather than a re-sample,
	 * and ImmediateFlip stays off only while this is set.
	 */
	GLboolean               hvsLost;

	/* Throttles the probe below: 24 reads over the bridge is cheap, not free. */
	int                     hvsProbe;

	/*
	 * Buffer objects (gl/src/buffer.c).
	 *
	 * BufferObjects is the table glGenBuffers names index into (name = index + 1),
	 * BufferSlots its length. The two bindings are GL's GL_ARRAY_BUFFER and
	 * GL_ELEMENT_ARRAY_BUFFER. ArrayBufferOf/ArrayOffsetOf record, per array
	 * slot (MGL_VBO_SLOTS: vertex, colour, texcoord, texcoord unit 1, normal),
	 * the buffer the slot's pointer was set from and the offset given, so a
	 * glBufferData that moves the store re-points the slot.
	 */
	MGLBufferObject *BufferObjects;
	GLuint      BufferSlots;
	GLuint      ArrayBufferBinding;
	GLuint      ElementArrayBufferBinding;
	GLuint      ArrayBufferOf[MGL_VBO_SLOTS];
	GLintptr    ArrayOffsetOf[MGL_VBO_SLOTS];

	/*
	 * Framebuffer objects (gl/src/fbo.c). DrawFBO is the bound one (NULL: the
	 * window), JobFBO the open job's. The Draw* fields follow DrawFBO so
	 * drawing reads plain values: size, the shader's Y scale (+2 window, -2
	 * texture), the face that sets the clockwise bit, depth present.
	 * DepthTestEff is the depth test as applied.
	 */
	struct MGLFramebuffer_t  **Framebuffers;
	GLuint      FramebufferSlots;
	struct MGLRenderbuffer_t **Renderbuffers;
	GLuint      RenderbufferSlots;
	GLuint      FramebufferBinding;
	GLuint      RenderbufferBinding;
	struct MGLFramebuffer_t   *DrawFBO;
	struct MGLFramebuffer_t   *JobFBO;
	GLboolean   ScreenResume;
	GLuint      DrawWidth;
	GLuint      DrawHeight;
	GLfloat     DrawYScale;
	GLenum      DrawCPFace;
	GLboolean   DrawHasDepth;
	GLboolean   DepthTestEff;

	/*
	 * GL_NORMALIZE and GL_LINE_SMOOTH. Lighting normalises every normal
	 * whatever Normalize_State says; the texgen of an extended or blended draw
	 * reads it (drawext.c, texcube.c) to take the unit eye normal. Lines are
	 * never smoothed, so LineSmooth_State is state only. Both start GL_FALSE
	 * (the context is allocated cleared), as GL 1.1 says.
	 */
	GLboolean               Normalize_State;
	GLboolean               LineSmooth_State;
	GLboolean               RescaleNormal_State;   /* GL_RESCALE_NORMAL, read with Normalize_State */

	/* GL_UNPACK_SWAP_BYTES, read by the wide texel types' conversion and the
	 * packed 8-8-8-8 types (texture.c, tex_WideToBytes, tex_UnpackType). Per
	 * context: a program's byte order is not the next one's, and the context
	 * starts cleared (no swap). */
	GLboolean               UnpackSwapBytes;

	/*
	 * The render target's memory order. FALSE (the default, the context being
	 * allocated cleared): B,G,R,A -- PIXFMT_BGRA32, every screen this driver
	 * opens -- so the RGBA8 tile stores and loads run with r_b_swap on. TRUE:
	 * R,G,B,A (a PIXFMT_RGBA32 bitmap or window), r_b_swap off. Every store,
	 * load and CPU readback of the colour buffer follows it (vid_TargetOrder).
	 */
	GLboolean               TargetRGBA;

	/*
	 * GL_LIGHT_MODEL_TWO_SIDE. GL has a front and a back material; Material
	 * above is the FRONT one (and every lit draw's), BackMaterial the back.
	 * A lit two-sided draw is emitted in two culled passes (draw.c,
	 * gl_EmitPrimitiveV3DEx): front faces with Material, then back faces with
	 * BackMaterial swapped in and LitBackPass set, which negates the normal
	 * matrix in the lit uniform tail -- GL lights a back face with its
	 * normal flipped. Under blending the back pass goes first.
	 */
	MGLMaterial             BackMaterial;
	GLboolean               LitBackPass;

	/*
	 * A 16-bit target (an R5G6B5PC bitmap): the final colour store and its
	 * load use V3D's BGR565 output (Target565Swap would choose the swapped
	 * order, but B5G6R5PC is refused: r_b_swap does not give it). The internal scratch buffer stays 32-bit (TargetRGBA's
	 * order). FALSE: a 32-bit target.
	 */
	GLboolean               Target565;
	GLboolean               Target565Swap;

	/*
	 * SEVERAL CONTEXTS: values global in storage but per context in meaning,
	 * saved here while another context runs (draw.c, mglv3d_ContextSwitch):
	 * the frame number textures are stamped with, and dlist.c's lists, their
	 * names, the list being compiled and its mode.
	 */
	int                     V3DFrameNumber;
	void *                  DlList;        /* dlist.c's table (dl_list *) */
	GLuint                  DlNList;
	GLuint                  DlCompiling;
	GLenum                  DlMode;
	GLboolean               LiveCounted;   /* counted in context.c's s_live_contexts */

	/*
	 * dlist.c's state of a list being compiled, saved with the lists above
	 * while another context runs: what glNewList found current (GL_COMPILE
	 * puts it back at glEndList) and where a block's own colours begin.
	 */
	MGLColor                DlCompileColour;
	MGLNormal               DlCompileNormal;
	GLint                   DlCompileBind[2];
	GLuint                  DlCompileActive;
	int                     DlFirstColour;

	/*
	 * Vertex blending and matrix palettes (gl/src/palette.c). The weight and
	 * matrix-index arrays record the buffer they were set from (WeightBuffer,
	 * MatrixIndexBuffer, 0 for client memory) and the offset or pointer given.
	 * GL_MODELVIEW1-3_ARB and the palette are matrix pairs like ModelView[],
	 * switched by the same macros (CMATRIX, OMATRIX, SMATRIX). PaletteDirty: a
	 * palette or GL_MODELVIEWn_ARB matrix changed since a draw last copied them
	 * for the GPU.
	 */
	GLboolean               VertexBlend_State;
	GLboolean               MatrixPalette_State;
	GLboolean               WeightSumUnity_State;
	GLboolean               WeightArray_State;
	GLboolean               MatrixIndexArray_State;
	GLboolean               PaletteDirty;
	GLint                   ActiveVertexUnits;
	GLint                   CurrentPaletteMatrix;
	GLfloat                 CurrentWeight[MGL_MAX_VERTEX_UNITS];
	GLubyte                 CurrentMatrixIndex[MGL_MAX_VERTEX_UNITS];
	GLint                   WeightArraySize;
	GLenum                  WeightArrayType;
	GLsizei                 WeightArrayStride;
	const GLvoid *          WeightArrayPointer;
	GLuint                  WeightBuffer;
	GLint                   MatrixIndexArraySize;
	GLenum                  MatrixIndexArrayType;
	GLsizei                 MatrixIndexArrayStride;
	const GLvoid *          MatrixIndexArrayPointer;
	GLuint                  MatrixIndexBuffer;
	GLubyte                 ModelViewNNr[MGL_MAX_VERTEX_UNITS - 1];
	GLubyte                 PaletteNr[MGL_MAX_PALETTE_MATRICES];
	Matrix                  ModelViewN[MGL_MAX_VERTEX_UNITS - 1][2];
	Matrix                  Palette[MGL_MAX_PALETTE_MATRICES][2];

	/*
	 * FOUR TEXTURE UNITS AND GL_COMBINE. See MGLTexUnit for which unit's state
	 * lives where.
	 */
	MGLTexUnit              TexUnit[MGL_TEXUNITS];

	/* Units 2 and 3's current texture coordinate, s and t each
	 * (glMultiTexCoord2fARB). Units 0 and 1 have CurTexU0/V0, CurTexU1/V1. */
	GLfloat                 CurTexST23[2][2];

	/*
	 * TRUE when a draw needs the generated shaders (drawext.c): unit 2 or 3
	 * enabled; on an enabled unit GL_COMBINE, a cube map, a 3D texture or a
	 * texgen mode the variant path lacks; unit 1 enabled without unit 0; an
	 * enabled unit above 0 whose texture matrix is not the identity; a user
	 * clip plane, GL_COLOR_LOGIC_OP or GL_POLYGON_STIPPLE enabled. Kept by the
	 * calls that change any of them (texture.c, tex_UpdateExtended), so every
	 * other draw pays one test of it.
	 */
	GLboolean               ExtTexDraw;

	/*
	 * Units 2 and 3's texture coordinates per vertex of an immediate-mode
	 * block, PARALLEL to VertexBuffer -- s2 t2 s3 t3, four floats a vertex --
	 * so MGLVertex keeps its size and no other draw pays for them. Filled
	 * lazily: the first ExtTexFilled vertices hold theirs; a glMultiTexCoord
	 * for unit 2 or 3 writes the current pair into the vertices since, and
	 * the draw fills the rest. GLBegin restarts it. Grown with VertexBuffer's
	 * size when needed (ExtTexCapacity vertices); freed with the context.
	 */
	GLfloat *               ExtTexCoords;
	int                     ExtTexCapacity;
	int                     ExtTexFilled;

	/* Units 2 and 3's texture coordinate arrays (glClientActiveTextureARB
	 * with glTexCoordPointer and GL_TEXTURE_COORD_ARRAY): accepted and kept,
	 * so they do not land on unit 0's, but not drawn from -- an array draw
	 * gives those units their current coordinate. */
	const GLvoid *          TexCoordPointer23[2];
	GLint                   TexCoordSize23[2];
	GLint                   TexCoordStride23[2];
	GLboolean               TexCoordArray23[2];

	/* The generated programs (drawext.c): this context's cache of
	 * them and their GPU code. Freed with the context. */
	void *                  ExtProgs;

	/* Units 2 and 3's bindings at glNewList, saved with DlCompileBind[]
	 * (units 0 and 1) while another context runs: GL_COMPILE puts all four
	 * back at glEndList (dlist.c). */
	GLint                   DlCompileBind23[2];

	/* Every unit's cube map binding at glNewList (TexUnit[].
	 * CubeBinding), saved like DlCompileBind[] while another context runs:
	 * GL_COMPILE puts them back at glEndList too (dlist.c). */
	GLint                   DlCompileCube[MGL_TEXUNITS];

	/*
	 * THE r TEXTURE COORDINATE (a cube map's third coordinate). CurTexR is
	 * each unit's current r (glTexCoord3f/4f for unit 0, as r/q like its s/q
	 * and t/q; GLMultiTexCoord4fARB); glTexCoord2f and glMultiTexCoord2fARB
	 * make it 0, as GL says.
	 *
	 * ExtTexR holds every vertex's r per unit, r0 r1 r2 r3, PARALLEL to
	 * VertexBuffer like ExtTexCoords and filled the same lazy way: the first
	 * ExtTexRFilled vertices hold theirs; a change of a current r writes the
	 * old values into the vertices since (vb_ExtRFill), and the extended draw
	 * fills the rest. GLBegin restarts it, a display list's replay too. Only
	 * a draw with a cube map reads it, and an array draw does not (its r is
	 * the current one). Freed with the context.
	 */
	GLfloat                 CurTexR[MGL_TEXUNITS];
	GLfloat *               ExtTexR;
	int                     ExtTexRCapacity;
	int                     ExtTexRFilled;

	/*
	 * STENCIL AND ACCUMULATION STATE. The framebuffer has no stencil
	 * and no accumulation buffer (GL_STENCIL_BITS and GL_ACCUM_*_BITS are 0),
	 * so this is state only: GL 1.1 4.1.4 makes the stencil test pass when
	 * there is no stencil buffer, and glAccum refuses (others.c, context.c).
	 */
	GLboolean               StencilTest_State;
	GLenum                  StencilFunc;
	GLint                   StencilRef;         /* clamped to [0, 2^bits - 1] */
	GLuint                  StencilValueMask;
	GLenum                  StencilFail;
	GLenum                  StencilZFail;
	GLenum                  StencilZPass;
	GLuint                  StencilWriteMask;
	GLint                   ClearStencil;
	GLfloat                 ClearAccum[4];

	/*
	 * THE RASTER POSITION AND PIXEL ZOOM (others.c, glRasterPos4f).
	 * RasterPos is in GL window coordinates, y from the bottom, z in the depth
	 * range, w the clip w. glBitmap and glDrawPixels draw there in window
	 * space; the zoom scales glDrawPixels only. UnpackLsbFirst is
	 * GL_UNPACK_LSB_FIRST, which glBitmap reads.
	 */
	GLfloat                 RasterPos[4];
	GLboolean               RasterPosValid;
	GLfloat                 RasterColor[4];
	GLfloat                 RasterDistance;
	GLfloat                 RasterTexCoord[4];
	GLfloat                 PixelZoomX, PixelZoomY;
	GLboolean               UnpackLsbFirst;

	/* GL 1.2's image height and skipped images, for 3D textures: the
	 * unpack pair glTexImage3D and glTexSubImage3D read (texture.c); the
	 * pack pair is stored and answered, nothing packing 3D images. */
	GLint                   UnpackImageHeight, UnpackSkipImages;
	GLint                   PackImageHeight, PackSkipImages;

	/* User clip planes (matrix.c, glClipPlane): each in eye space, through
	 * the inverse of the modelview at the call; ClipPlaneMask holds the
	 * enables, bit n GL_CLIP_PLANEn. A draw with any on takes the extended
	 * path (ExtTexDraw), whose vertex shader writes the distances. */
	GLfloat                 ClipPlane[MGL_MAX_CLIP_PLANES][4];
	GLubyte                 ClipPlaneMask;

	/* The logic op (others.c, glLogicOp), GL_COPY at first. With
	 * GL_COLOR_LOGIC_OP enabled every draw takes the extended path, whose
	 * fragment shader applies it and whose blend state is off (GL 1.1 4.1.7). */
	GLenum                  LogicOp;
	GLboolean               ColorLogicOp_State;
	/* The polygon stipple (others.c, glPolygonStipple): row y is window row
	 * y & 31 from the bottom, bit 31 - x its pixel x & 31; all ones at first.
	 * With GL_POLYGON_STIPPLE enabled every draw takes the extended path, whose
	 * fragment shader discards a polygon's fragments whose bit is 0. */
	ULONG                   PolygonStipple[32];
	GLboolean               PolygonStipple_State;
	/* GL_EXT_paletted_texture's per-texture state (texture.c, tex_PalSlot),
	 * indexed by texture name, allocated at the first own palette or index
	 * upload: each texture's own palette and its level 0 index image, kept so
	 * the texels can be expanded again when the palette in effect changes. */
	void                   *TexPalettes;
	/* GL_EXT_texture_lod_bias, per unit (texture.c, tex_SetLodBias): added to
	 * every LOD the unit's TMU computes (the sampler's fixed bias). 0 at first. */
	GLfloat                 TexLodBias[MGL_TEXUNITS];
	/* Texture units 1 to 3's texture matrices: each unit's double-buffered
	 * pair and stack, as Texture/TextureNr/TextureStack are unit 0's. The
	 * GL_TEXTURE matrix calls act on the active unit's (MGL_TEXMAT below). */
	GLuint                  TexUnitMatNr[MGL_TEXUNITS - 1];
	Matrix                  TexUnitMat[MGL_TEXUNITS - 1][2];
	int                     TexUnitStackPointer[MGL_TEXUNITS - 1];
	Matrix                  TexUnitStack[MGL_TEXUNITS - 1][TEXTURE_STACK_SIZE];
	/* Bit u set while unit u's texture matrix is not the identity, for units
	 * 1 to 3 (texture.c, tex_TexMatrixChanged): what sends their draws to the
	 * extended path, tested without reading the matrix. */
	GLuint                  TexMatNotIdentity;
	/* GL_VERTEX_BLEND_ARB in immediate mode (draw.c, d_SkinLog): each glWeight or
	 * glMatrixIndex call between glBegin and glEnd, with the vertex it starts at, and
	 * the values glBegin began with. SkinLog holds SkinLogCap entries. */
	void *                  SkinLog;
	GLint                   SkinLogN;
	GLint                   SkinLogCap;
	GLfloat                 SkinStartWeight[MGL_MAX_VERTEX_UNITS];
	GLubyte                 SkinStartIndex[MGL_MAX_VERTEX_UNITS];
	/* A display list being compiled (dlist.c, dl_RecordSkin): the open block's
	 * glWeight and glMatrixIndex calls until dl_CaptureBatch takes them. Last
	 * in the context, so no field before them moves. */
	void *                  DlSkinPend;
	GLuint                  DlSkinPendN;
	GLuint                  DlSkinPendCap;
};

/* Stencil bitplanes in the framebuffer: none (see StencilTest_State). */
#define     MGL_STENCIL_BITS  0

/* A 3D texture's largest side, GL 1.2's minimum of 16 well passed: 256^3
 * RGBA8 texels are 64 MB, and the texture state's depth field holds 16383. */
#define     MGL_MAX_3D_TEXTURE_SIZE 256

/* Texture unit u's texture matrix: the pair index, the pair, the current
 * matrix, the stack pointer and the stack. Unit 0's are the Texture fields,
 * units 1 to 3's the TexUnit* fields. */
#define     MGL_TEXMAT_NR(c, u)    (*((u) == 0 ? &(c)->TextureNr : &(c)->TexUnitMatNr[(u) - 1]))
#define     MGL_TEXMAT_PAIR(c, u)  ((u) == 0 ? (c)->Texture : (c)->TexUnitMat[(u) - 1])
#define     MGL_TEXMAT(c, u)       (&MGL_TEXMAT_PAIR(c, u)[MGL_TEXMAT_NR(c, u)])
#define     MGL_TEXSTACK_PTR(c, u) (*((u) == 0 ? &(c)->TextureStackPointer : &(c)->TexUnitStackPointer[(u) - 1]))
#define     MGL_TEXSTACK(c, u)     ((u) == 0 ? (c)->TextureStack : (c)->TexUnitStack[(u) - 1])

#define     CurrentT  MGL_TEXMAT(context, context->ActiveTexture)
#define     SwitchT   MGL_TEXMAT_NR(context, context->ActiveTexture) = !MGL_TEXMAT_NR(context, context->ActiveTexture)


/*
** The CMATRIX macro give the address of the currently
** active matrix, depending on the matrix mode.
** The OMATRIX macro gives the address of the secondary matrix
** The SMATRIX macro switches the active and backup matrix
*/
/* FOUR-way: GL_MODELVIEW, GL_TEXTURE (the active unit's), a palette matrix or
 * GL_MODELVIEW1-3_ARB (MGL_EXTRA_MATRIX), and PROJECTION for anything else --
 * an unrecognised mode falls back to PROJECTION rather than reading past the
 * struct. */
/* A palette matrix or GL_MODELVIEW1-3_ARB: the pair palette.c's p_Matrix
 * picks, switched by p_Switch. */
#define MGL_EXTRA_MATRIX(mode) ((mode) == GL_MATRIX_PALETTE_ARB || (mode) == GL_MODELVIEW1_ARB ||\
	(mode) == GL_MODELVIEW2_ARB || (mode) == GL_MODELVIEW3_ARB)
struct Matrix_t *p_Matrix(GLcontext context, int other);
void p_Switch(GLcontext context);

#define CMATRIX(context) context->CurrentMatrixMode == GL_MODELVIEW ?\
	(&(context->ModelView[context->ModelViewNr])):\
	(context->CurrentMatrixMode == GL_TEXTURE ?\
	CurrentT:\
	(MGL_EXTRA_MATRIX(context->CurrentMatrixMode) ? p_Matrix(context, 0) :\
	(&(context->Projection[context->ProjectionNr]))))

#define OMATRIX(context) context->CurrentMatrixMode == GL_MODELVIEW ?\
	(&(context->ModelView[!(context->ModelViewNr)])):\
	(context->CurrentMatrixMode == GL_TEXTURE ?\
	(&MGL_TEXMAT_PAIR(context, context->ActiveTexture)[!MGL_TEXMAT_NR(context, context->ActiveTexture)]):\
	(MGL_EXTRA_MATRIX(context->CurrentMatrixMode) ? p_Matrix(context, 1) :\
	(&(context->Projection[!(context->ProjectionNr)]))))

#define SMATRIX(context) if (context->CurrentMatrixMode == GL_MODELVIEW)\
	context->ModelViewNr = !(context->ModelViewNr);\
   else if (context->CurrentMatrixMode == GL_TEXTURE)\
	SwitchT;\
   else if (MGL_EXTRA_MATRIX(context->CurrentMatrixMode))\
	p_Switch(context);\
   else context->ProjectionNr = !(context->ProjectionNr)

#endif
