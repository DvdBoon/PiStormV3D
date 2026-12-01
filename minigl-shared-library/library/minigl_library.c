#include <exec/types.h>
#include <exec/execbase.h>
#include <exec/resident.h>
#include <exec/libraries.h>
#include <proto/exec.h>
#include <dos/dos.h>
#include <dos/dosextens.h>
#include <proto/dos.h>
#include <intuition/intuitionbase.h>
#include <graphics/gfxbase.h>

#include "minigl_library.h"

#define MINIGL_LIBRARY_BUILD 1
#include <libraries/minigl_dispatch.h>
#include "debug_output.h"
#include "context_access.h"

/* Compiler-neutral spelling for Amiga library lifecycle register arguments. */
#if defined(__VBCC__) || defined(MINIGL_VBCC_LIBRARY)
#define MINIGL_REGARG(reg, type, name) __reg(reg) type name
#define MINIGL_COMPILER_ID "vbcc"
#elif defined(__GNUC__)
#define MINIGL_REGARG(reg, type, name) register type name __asm(reg)
#define MINIGL_COMPILER_ID "gcc"
#else
#error Unsupported compiler: define lifecycle register argument syntax
#endif

#if !defined(MINIGL_BACKEND_STUB) && !defined(MINIGL_VBCC_LIBRARY)
#include "math_shim.h"
#endif

#define LIBNAME "minigl.library"
#define VERSION 31
#define REVISION 0

static const char LibName[] = LIBNAME;
#define MINIGL_CONTEXT_ID "single-context direct"

#if defined(MINIGL_BACKEND_STUB)
#define MINIGL_BACKEND_ID "fprintf stub, " MINIGL_CONTEXT_ID
#elif defined(PISTORM3D)
#define MINIGL_BACKEND_ID "PiStorm3D, " MINIGL_CONTEXT_ID
#else
#define MINIGL_BACKEND_ID "classic MiniGL, " MINIGL_CONTEXT_ID
#endif

/* The compile stamp rides along with the version, which only moves when the
 * customer ships. Two builds of the same version are otherwise identical from
 * the outside -- same $VER, and size is no guide -- so a test that loaded the
 * wrong library cannot be told from one that disproved the theory. */
#define MINIGL_BUILD_STAMP "build " __DATE__ " " __TIME__

/* The $VER date is the Amiga d.m.yyyy form, which the preprocessor cannot cut
 * out of __DATE__, so the makefile passes it from the same clock. Falls back to
 * __DATE__ for a build that does not: aligned either way, and a hand-written
 * date went five days stale. */
#ifndef MINIGL_VER_DATE
#define MINIGL_VER_DATE __DATE__
#endif

static const char LibId[] =
    "$VER: minigl.library 31.0 (" MINIGL_VER_DATE ") " MINIGL_BACKEND_ID ", direct-backend dispatch ABI " MINIGL_COMPILER_ID
    " [" MINIGL_BUILD_STAMP "]\r\n";

/* Library bases used by the AmigaOS NDK proto headers. */
struct ExecBase *SysBase = 0;
struct DosLibrary *DOSBase = 0;
#ifdef MINIGL_BACKEND_STUB
struct IntuitionBase *IntuitionBase = 0;
struct GfxBase *GfxBase = 0;
struct Library *UtilityBase = 0;
#else
extern struct IntuitionBase *IntuitionBase;
extern struct GfxBase *GfxBase;
extern struct Library *UtilityBase;
#endif

#ifndef MINIGL_BACKEND_STUB
static BOOL MiniGLInitialized = FALSE;

/* The published request setters, declared here rather than by pulling in
 * <mgl/gl.h>, which this file does not include. LibOpen calls every one of
 * them to restore the documented defaults for a new client session. */
extern void mglChooseVertexBufferSize(int size);
extern void mglChooseMtexBufferSize(int size);
extern void mglChooseTextureBufferSize(int size);
extern void mglChooseNumberOfBuffers(int number);
extern void mglChoosePixelDepth(int depth);
extern void mglChooseZBufferDepth(int bits);
extern void mglChooseGuardBand(GLboolean flag);
extern void mglChooseWindowMode(GLboolean flag);
extern void mglProhibitMipMapping(GLboolean flag);
extern void mglProhibitAlphaFallback(GLboolean flag);
extern void mglProposeCloseDesktop(GLboolean closeme);
#endif

extern const APTR LibVectors[];
extern const MGLDispatchTable MiniGLDispatchTable;

static const MGLDispatchTable *LibGetDispatchTable(void)
{
    return &MiniGLDispatchTable;
}
static BPTR LibExpunge(MINIGL_REGARG("a6", struct MiniGLLibrary *, base));

static struct MiniGLLibrary *LibInit(
    MINIGL_REGARG("d0", struct MiniGLLibrary *, base),
    MINIGL_REGARG("a0", BPTR, seglist),
    MINIGL_REGARG("a6", struct ExecBase *, sysbase))
{
    SysBase = sysbase;

    /*
     * Initialize the standard Library fields directly.
     * This avoids vbcc problems with offsetof()/OFFSET() in
     * the resident autoinit data table.
     */
    base->lib.lib_Node.ln_Type = NT_LIBRARY;
    base->lib.lib_Node.ln_Name = (char *)LibName;
    base->lib.lib_Flags = LIBF_SUMUSED | LIBF_CHANGED;
    base->lib.lib_Version = VERSION;
    base->lib.lib_Revision = REVISION;
    base->lib.lib_IdString = (char *)LibId;

    base->segList = seglist;
    InitSemaphore(&base->lock);
#ifdef PISTORM3D
    /* LibOpen runs MGLInit once and LibExpunge MGLTerm: nothing inside the
     * backend may terminate for the library (GLUT's teardown, glut.c). */
    {
        extern GLboolean mglv3d_SharedLibrary;

        mglv3d_SharedLibrary = GL_TRUE;
    }
#endif

    DOSBase = (struct DosLibrary *)OpenLibrary("dos.library", 37);
    if (!DOSBase)
        return 0;

#if !defined(MINIGL_BACKEND_STUB) && !defined(MINIGL_VBCC_LIBRARY)
    if (!MiniGL_OpenMathLibrary()) {
        struct Library *dos = (struct Library *)DOSBase;
        DOSBase = 0;
        CloseLibrary(dos);
        return 0;
    }
#endif

    return base;
}

static struct MiniGLLibrary *LibOpen(
    MINIGL_REGARG("a6", struct MiniGLLibrary *, base))
{
#ifndef MINIGL_BACKEND_STUB
    if (!MiniGLInitialized) {
        if (MGLInit() == GL_FALSE)
            return 0;

        MiniGLInitialized = TRUE;
    }
#else
    dbg_puts("[minigl.library stub] LibOpen");
    dbg_newline();
#endif

#ifndef MINIGL_BACKEND_STUB
    /*
     * The static MiniGL build gets fresh file-static defaults on every process
     * start. A resident shared library does not: backend globals survive while
     * the library remains resident after the last CloseLibrary(). Restore the
     * documented defaults for a new client session, so a previous caller of
     * mglChooseWindowMode(GL_TRUE) cannot leave the next application stuck in
     * windowed mode. Do this only on the 0 -> 1 open transition so an
     * additional concurrent opener cannot change an active client's setting.
     *
     * EVERY REQUEST, through its own PUBLISHED setter. MGLDeleteContext resets
     * them as well, but only a program that actually deletes its context
     * reaches that; one that just exits does not, and the requests are the
     * library's rather than that program's. Done with the published setters
     * rather than anything from gl/src: the only functions reachable from here
     * are the MGL, gl, glu and glut ones.
     *
     * MGLInit cannot do this. LibOpen calls it, but behind MiniGLInitialized,
     * so it runs once per LIBRARY lifetime and not once per program.
     *
     * The values are the defaults mgl.doc documents for each setter, which is
     * part of the published contract -- the same reason the window mode was
     * already written here as GL_FALSE.
     */
    if (base->lib.lib_OpenCnt == 0) {
        mglChooseVertexBufferSize(256);
        mglChooseMtexBufferSize(4096);
        mglChooseTextureBufferSize(4096);
        mglChooseNumberOfBuffers(1);
        mglChoosePixelDepth(24);
        mglChooseZBufferDepth(32);
        mglChooseGuardBand(GL_FALSE);
        mglChooseWindowMode(GL_FALSE);
        mglProhibitMipMapping(GL_TRUE);
        mglProhibitAlphaFallback(GL_FALSE);
        mglProposeCloseDesktop(GL_FALSE);
    }
#endif

    base->lib.lib_OpenCnt++;
    base->lib.lib_Flags &= (UBYTE)~LIBF_DELEXP;

    return base;
}

static BPTR LibClose(
    MINIGL_REGARG("a6", struct MiniGLLibrary *, base))
{
    BPTR seg = 0;

    if (base->lib.lib_OpenCnt)
        base->lib.lib_OpenCnt--;

    /*
     * Single-current-context library:
     * do not retain a stale backend context.
     */
    mini_CurrentContext = (GLcontext)0;

    if (!base->lib.lib_OpenCnt &&
        (base->lib.lib_Flags & LIBF_DELEXP))
    {
        seg = LibExpunge(base);
    }

    return seg;
}

static BPTR LibExpunge(
    MINIGL_REGARG("a6", struct MiniGLLibrary *, base))
{
    BPTR seg;
    ULONG size;
    UBYTE *mem;

    if (base->lib.lib_OpenCnt) {
        base->lib.lib_Flags |= LIBF_DELEXP;
        return 0;
    }

    seg = base->segList;

    Remove((struct Node *)base);

    mini_CurrentContext = (GLcontext)0;

#ifndef MINIGL_BACKEND_STUB
    if (MiniGLInitialized) {
        MGLTerm();
        MiniGLInitialized = FALSE;
    }

#if !defined(MINIGL_VBCC_LIBRARY)
    MiniGL_CloseMathLibrary();
#endif
#endif

    if (DOSBase) {
        struct Library *dos = (struct Library *)DOSBase;
        DOSBase = 0;
        CloseLibrary(dos);
    }

    size = base->lib.lib_NegSize + base->lib.lib_PosSize;
    mem = (UBYTE *)base - base->lib.lib_NegSize;

    FreeMem(mem, size);

    return seg;
}

static ULONG LibReserved(void)
{
    return 0;
}

const APTR LibVectors[] = {
    (APTR)LibOpen,
    (APTR)LibClose,
    (APTR)LibExpunge,
    (APTR)LibReserved,

    /* -30: the only public API vector. All GL/MGL calls use this table. */
    (APTR)LibGetDispatchTable,

    (APTR)-1
};

/*
 * No autoinit data initializer table.
 * LibInit() initializes the struct Library fields itself.
 */
static const struct {
    ULONG size;
    const APTR *vectors;
    const ULONG *data;
    APTR init;
} InitTable = {
    sizeof(struct MiniGLLibrary),
    LibVectors,
    0,
    (APTR)LibInit
};

const struct Resident ROMTag = {
    RTC_MATCHWORD,
    (struct Resident *)&ROMTag,
    (APTR)(&ROMTag + 1),
    RTF_AUTOINIT,
    VERSION,
    NT_LIBRARY,
    0,
    (char *)LibName,
    (char *)LibId,
    (APTR)&InitTable
};