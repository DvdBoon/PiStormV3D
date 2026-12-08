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

/* A last close is deleting the contexts left behind (PiStorm3D build); the
 * close and expunge paths of every build test it. */
static BOOL s_freeing = FALSE;

#define LIBNAME "minigl.library"
#define VERSION 31
#define REVISION 0

static const char LibName[] = LIBNAME;
#ifdef PISTORM3D
#define MINIGL_CONTEXT_ID "several contexts"
#else
#define MINIGL_CONTEXT_ID "single-context direct"
#endif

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

#ifdef PISTORM3D
/*
 * SEVERAL PROGRAMS AT ONCE (the PiStorm3D build).
 *
 * The SDK's inline calls pass *currentContext to every GL function, from the
 * table LibGetDispatchTable handed the program, and the makers' inlines store
 * the new context there. One table for everyone made that one pointer for
 * everyone -- the backend's mini_CurrentContext -- so a second program's
 * create replaced the first one's context under it, and a program without a
 * context of its own (a refused or failed create, or one that had deleted its
 * own) drew into, and at its exit deleted, the running program's. Now, as in
 * RadeonGL's shell:
 *
 *   - every task that opens the library gets its OWN table, whose
 *     currentContext is its OWN slot (slot_ctx), always;
 *   - a table is DIRECT (a copy of the backend's own table: no lock, no work
 *     per call) only while it holds the one live context; every other table
 *     is WRAPPED: each slot goes through a generated wrapper
 *     (dispatch_wrappers.c, tools/gen_dispatch_wrappers.py) that holds the
 *     library lock for the call, makes the call's context the backend's
 *     mini_CurrentContext (GLU, GLUT and some backend paths read it) and runs
 *     the backend's mglv3d_ContextSwitch when another context ran last. A call
 *     that carries no live context (NULL, a stale pointer, a forgotten
 *     context) is not made. So a program alone pays nothing, and with two or
 *     more contexts every table is wrapped;
 *   - the makers, the delete and GLUT's window and game-mode makers are not
 *     wrapped: they take the lock themselves, for at most five seconds (a
 *     program that crashed inside the library holds it for good), and refuse
 *     rather than hang;
 *   - every context is recorded (rec_ctx) with the task that made it
 *     (rec_owner). The record says what a live context is; the owner matters
 *     only at that task's last close. Nothing is refused for being another
 *     task's: the context a call carries comes from the caller's own table,
 *     and a program may make and delete its context in different tasks.
 *
 * A task's LAST close FORGETS the contexts it made (a client that exits
 * without mglDeleteContext): nothing is torn down there, under Forbid, while
 * other programs may run, but they stay recorded as forgotten, and in the
 * slots of other tables that hold them: nothing runs on one any more, and when
 * the task that made it was not the one whose table holds it (a subtask that
 * opened the library itself), its program's own mglDeleteContext still frees
 * it. The LIBRARY's last close deletes every context still recorded (FreeLeft,
 * outside Forbid): before, they leaked until a reboot, a fullscreen one with
 * its screen in front. The closing task's own slot is emptied. Any other
 * close, a library probe's included, leaves the running programs alone. The switch back to the direct
 * table after such a close waits for the next call that takes the lock, since
 * a task suspended inside a locked call may be using the backend state the
 * switch changes.
 *
 * GLUT KEEPS ONE SET OF STATE for the whole library, and its main loop and
 * teardown run outside the lock on mini_CurrentContext. So a GLUT program
 * runs alone, as it always had to: its window (or game mode) is refused while
 * another context lives, and another program's context is refused while the
 * GLUT context lives; while it lives, GLUT's state setters and its main loop
 * are only the GLUT program's own. MGLMainLoop is called outside the lock (it
 * runs the program's whole loop) and takes it around its own flushes through
 * the backend's mglv3d_LoopGuard; MGLUnlockDisplay is called outside it too,
 * so a program can release a bitmap lock another program's locked call is
 * waiting for.
 *
 * Not covered: calls without a context argument (GLU, GLUT drawing, the
 * mglChoose* setters) take the calling task's context -- its own table's, or
 * for a task without one, the context of its last call (a drawing subtask) --
 * and are skipped when it has none; the mglChoose* requests are library-wide
 * (they apply to the next context made, and a delete resets them). A
 * suspended program that never closed the library keeps its contexts live
 * (and a GLUT one keeps every other program's create refused) until reboot.
 * Before a second context is made the maker waits until the first context's
 * task has come through a wrapper -- half a second at most, since a program
 * making no GL call is in none; a direct call still running after that would
 * overlap. The two that can run long are waited for: mglResizeContext takes
 * the lock in direct mode too (Shell_MGLResizeContext); glCallList, called
 * far more often, takes none in direct mode but counts itself
 * (s_direct_lists), and whoever takes the lock waits for it (LockBounded).
 */
static struct SignalSemaphore ctx_lock;       /* the library lock */

#define OPENERS 32
static struct Task *opener[OPENERS];
static UWORD opens[OPENERS];

#define CONTEXTS 32
static GLcontext rec_ctx[CONTEXTS];
static struct Task *rec_owner[CONTEXTS];
static BOOL rec_live[CONTEXTS];               /* FALSE: forgotten at its task's last close */
static GLcontext s_left[CONTEXTS];            /* the last close's list for FreeLeft (TakeLeft) */
static int s_ncontexts = 0;                   /* live contexts */
static GLcontext s_glut_ctx = (GLcontext)0;   /* the GLUT context, while it lives */
static MGLDispatchTable s_wrapped;            /* the wrappers; makers and delete the shell's own */
static MGLDispatchTable *table[OPENERS];      /* each task's own table */
static BOOL direct[OPENERS];                  /* that table is a copy of the backend's */
static GLcontext slot_ctx[OPENERS];           /* each table's current context */
static GLcontext s_running = (GLcontext)0;    /* whose state the backend's globals hold */
static BOOL s_multi = FALSE;                  /* two or more live contexts: all wrapped */
static BOOL s_single_due = FALSE;             /* back to direct at the next locked call */
static BOOL s_retable_due = FALSE;            /* a subtask's create: retable at the next locked call */
static struct Task * volatile s_wait_task = 0; /* BeforeMake waits for this task's entry */
static volatile WORD s_direct_lists = 0;      /* direct glCallLists running (Shell_GLCallList) */
static struct Task * volatile s_list_waiter = 0; /* a plain task waiting for them (WaitDirectList) */
static ULONG s_list_sigmask = 0;              /* its signal */

/* The context of each task's last call, for calls without a context argument
 * from a task that has no table of its own (a program's drawing subtask). */
#define TASKCACHE 8
static struct Task *cache_task[TASKCACHE];
static GLcontext cache_ctx[TASKCACHE];
static int cache_next = 0;

extern void mglv3d_ContextSwitch(GLcontext from, GLcontext to);
extern int (*mglv3d_LoopGuard)(GLcontext context, int enter);
extern void Sh_FillWrapped(MGLDispatchTable *t);

static int RecFind(GLcontext c)
{
    int k;

    if (c == (GLcontext)0)
        return -1;
    for (k = 0; k < CONTEXTS; k++)
        if (rec_ctx[k] == c)
            return k;
    return -1;
}

static BOOL IsLive(GLcontext c)
{
    int k = RecFind(c);

    return (BOOL)(k >= 0 && rec_live[k]);
}

/* The calling task's opener slot, or OPENERS. */
static ULONG TaskSlot(struct Task *me)
{
    ULONG i;

    for (i = 0; i < OPENERS; i++)
        if (opener[i] == me)
            break;
    return i;
}

/* Under the lock: remember the context of this task's call. */
static void CacheNote(struct Task *me, GLcontext c)
{
    int n;

    for (n = 0; n < TASKCACHE; n++)
        if (cache_task[n] == me) {
            cache_ctx[n] = c;
            return;
        }
    cache_task[cache_next] = me;
    cache_ctx[cache_next] = c;
    cache_next = (cache_next + 1) % TASKCACHE;
}

/* The one live context, or NULL. */
static GLcontext OneLive(void)
{
    GLcontext one = (GLcontext)0;
    int k;

    for (k = 0; k < CONTEXTS; k++)
        if (rec_ctx[k] != (GLcontext)0 && rec_live[k])
            one = rec_ctx[k];
    return one;
}

/* Under Forbid: every table to the form the library stands at -- direct only
 * for the table that holds the one live context, wrapped for the rest. */
static void Retable(void)
{
    GLcontext one = s_multi ? (GLcontext)0 : OneLive();
    BOOL want;
    ULONG i;

    for (i = 0; i < OPENERS; i++) {
        if (table[i] == 0)
            continue;
        want = (BOOL)(one != (GLcontext)0 && slot_ctx[i] == one);
        if (want == direct[i])
            continue;
        CopyMem((APTR)(want ? &MiniGLDispatchTable : &s_wrapped), (APTR)table[i],
                sizeof(MGLDispatchTable));
        table[i]->currentContext = &slot_ctx[i];
        direct[i] = want;
    }
}

/* Under the lock: two or more contexts from now on, every table wrapped. */
static void GoMulti(void)
{
    Forbid();
    s_multi = TRUE;
    Retable();
    Permit();
}

/* Under the lock: back to the direct table if one live context is left (or
 * none), and the backend's state made that context's. */
static void SingleIfOne(void)
{
    GLcontext one;

    s_single_due = FALSE;
    if (!s_multi || s_ncontexts > 1)
        return;
    /* The backend's state first, while every table is still wrapped (nobody
     * is in the backend but this task), and only then the direct table. */
    one = OneLive();
    if (one != (GLcontext)0 && s_running != one) {
        mglv3d_ContextSwitch(s_running, one);
        s_running = one;
    }
    Forbid();
    s_multi = FALSE;
    mini_CurrentContext = one;
    Retable();
    Permit();
}

/* Under the lock: make c the running context, switching the backend's
 * per-context state when another context ran last. FALSE when c is no live
 * context: then nothing is switched. */
static BOOL MakeRunning(GLcontext c)
{
    if (!IsLive(c))
        return FALSE;
    if (c != s_running) {
        mglv3d_ContextSwitch(s_running, c);
        s_running = c;
    }
    mini_CurrentContext = c;
    return TRUE;
}

static void EnterLock(void)
{
    struct Task *me = FindTask(NULL);

    if (s_wait_task != 0 && me == s_wait_task)
        s_wait_task = 0;                 /* BeforeMake: that task is out of its direct call */
    ObtainSemaphore(&ctx_lock);
    if (s_single_due)
        SingleIfOne();
    if (s_retable_due) {
        s_retable_due = FALSE;
        Forbid();
        Retable();
        Permit();
    }
}

/* The wrappers' entry for a slot with a context argument: TRUE when the call
 * is to be made. */
int Sh_Enter(GLcontext c)
{
    EnterLock();
    if (!MakeRunning(c))
        return FALSE;
    CacheNote(FindTask(NULL), c);
    return TRUE;
}

/* The same for the few slots that accept NULL for a context (glGetString,
 * mglTexMemStat): NULL is called through, a stale pointer is not. */
int Sh_EnterNullOk(GLcontext c)
{
    EnterLock();
    if (c == (GLcontext)0)
        return TRUE;
    if (!MakeRunning(c))
        return FALSE;
    CacheNote(FindTask(NULL), c);
    return TRUE;
}

/* The calling task's context for slots without a context argument: its own
 * table's slot, or for a task without one the context of its last call. */
static GLcontext TaskContext(void)
{
    struct Task *me = FindTask(NULL);
    GLcontext c = (GLcontext)0;
    ULONG i;
    int n;

    Forbid();
    i = TaskSlot(me);
    if (i < OPENERS && table[i] != 0)
        c = slot_ctx[i];
    if (c == (GLcontext)0)
        for (n = 0; n < TASKCACHE; n++)
            if (cache_task[n] == me)
                c = cache_ctx[n];
    Permit();
    return c;
}

/* The wrappers' entry for a slot without a context argument (GLU, GLUT,
 * mglChoose*): TRUE when the calling task's context is live and running --
 * the slots that draw or change a context are skipped otherwise. */
int Sh_EnterTask(void)
{
    EnterLock();
    return MakeRunning(TaskContext());
}

/* The wrappers' entry for GLUT's state setters (glutInit, the callback and
 * window-size setters ...): GLUT's state is the library's, so while a GLUT
 * context lives only its own program may change it. */
int Sh_EnterGlut(void)
{
    GLcontext c;

    EnterLock();
    if (s_glut_ctx == (GLcontext)0)
        return TRUE;
    c = TaskContext();
    return (BOOL)(c == s_glut_ctx);
}

/* For the slots called outside the lock that take a context (MGLMainLoop,
 * MGLUnlockDisplay): is it a live one? */
int Sh_IsLive(GLcontext c)
{
    BOOL live;

    Forbid();
    live = IsLive(c);
    Permit();
    return live;
}

/* For mglExit, which only ends a context's main loop: any recorded context,
 * live or forgotten (a loop on a forgotten context can still be ended). */
int Sh_EnterRecorded(GLcontext c)
{
    EnterLock();
    return (BOOL)(RecFind(c) >= 0);
}

void Sh_Leave(void)
{
    ReleaseSemaphore(&ctx_lock);
}

extern GLboolean MGLResizeContext(GLcontext context, GLsizei width, GLsizei height);
extern void GLCallList(GLcontext context, GLuint list);

/* The two direct calls that can run long are waited for by a second
 * program's create, which waits only half a second for any other direct call
 * to end (BeforeMake). mglResizeContext closes and opens the screen and takes
 * the lock in direct mode too. In the wrapped table the wrapper takes the
 * lock first (it nests). */
GLboolean Shell_MGLResizeContext(GLcontext context, GLsizei width, GLsizei height)
{
    GLboolean r = (GLboolean)0;
    if (Sh_Enter(context))
        r = MGLResizeContext(context, width, height);
    Sh_Leave();
    return r;
}

/* The count of direct glCallLists, changed by ONE read-modify-write
 * instruction: on one 68k CPU an addq/subq to memory cannot be split by a
 * task switch, so the hot path needs no Forbid (two Forbid/Permit pairs cost
 * 0.4 us a call, as much as the lock they replace). Inline assembly, so the
 * compiler cannot make a move/add/move of it; other compilers use Forbid. */
#if defined(__GNUC__) && defined(__mc68000__)
#define DIRECT_LISTS_INC() __asm__ __volatile__ ("addq.w #1,%0" : "+m" (s_direct_lists) : : "memory", "cc")
#define DIRECT_LISTS_DEC() __asm__ __volatile__ ("subq.w #1,%0" : "+m" (s_direct_lists) : : "memory", "cc")
#else
#define DIRECT_LISTS_INC() do { Forbid(); s_direct_lists++; Permit(); } while (0)
#define DIRECT_LISTS_DEC() do { Forbid(); s_direct_lists--; Permit(); } while (0)
#endif

/* A direct glCallList is over; the last one wakes a plain task waiting for
 * them (WaitDirectList). The waiter is tested again under Forbid, where it
 * registers and leaves, so no Signal reaches one that has gone. */
static void DirectListDone(void)
{
    DIRECT_LISTS_DEC();
    if (s_direct_lists == 0 && s_list_waiter != 0) {
        Forbid();
        if (s_direct_lists == 0 && s_list_waiter != 0)
            Signal(s_list_waiter, s_list_sigmask);
        Permit();
    }
}

/* glCallList can replay a large list, but is also called thousands of times
 * a frame for small ones, where the lock and its bookkeeping cost six times
 * the call. In direct mode -- the one context, its own program's table, no
 * table change due -- it takes no lock: it counts itself and then looks
 * whether anyone holds the lock. A maker (or a delete, or the last
 * close's clean-up) takes the lock first and then waits for the count to
 * reach 0 (WaitDirectList). Count-then-look against lock-then-look: one of
 * the two always sees the other, so a list either runs to its end before the
 * maker goes on or sees the lock taken and goes the locked way, behind it.
 * A count, not a flag: another task's glCallList ending must not clear a long
 * list's mark. Anything else (several contexts, a table change due, the lock
 * held) goes the locked way, as before. */
void Shell_GLCallList(GLcontext context, GLuint list)
{
    DIRECT_LISTS_INC();
    if (*(volatile WORD *)&ctx_lock.ss_NestCount == 0 &&
        !*(volatile BOOL *)&s_multi && !*(volatile BOOL *)&s_single_due &&
        !*(volatile BOOL *)&s_retable_due) {
        GLCallList(context, list);
        DirectListDone();
        return;
    }
    DirectListDone();
    if (Sh_Enter(context))
        GLCallList(context, list);
    Sh_Leave();
}

/* mglv3d_LoopGuard: the lock around MGLMainLoop's own flushes; entering
 * answers whether the context is still live (the flush is skipped if not). */
static int Sh_LoopGuard(GLcontext context, int enter)
{
    if (enter)
        return Sh_Enter(context);
    Sh_Leave();
    return 0;
}

/* Under the lock just taken: direct glCallLists that started before are
 * still running (Shell_GLCallList) -- wait for them. A process polls, five
 * seconds at most as for the lock itself, then is refused. A plain task
 * cannot Delay: it sleeps on a signal the last list sends (DirectListDone),
 * without a bound, as it waited on the lock before; never under Forbid. FALSE:
 * refused, the lock released again. */
static BOOL WaitDirectList(BOOL process)
{
    int n;
    BYTE sig;

    if (s_direct_lists == 0)
        return TRUE;
    if (process) {
        for (n = 0; s_direct_lists != 0; n++) {
            if (n >= 250) {
                dbg_puts("[minigl.library] a direct glCallList still runs after five seconds -- refused");
                dbg_newline();
                ReleaseSemaphore(&ctx_lock);
                return FALSE;
            }
            Delay(1);
        }
        return TRUE;
    }
    sig = AllocSignal(-1);
    if (sig < 0) {
        ReleaseSemaphore(&ctx_lock);
        return FALSE;
    }
    s_list_sigmask = 1UL << sig;
    SetSignal(0, s_list_sigmask);
    Forbid();
    s_list_waiter = FindTask(NULL);      /* the lock is ours: the only waiter */
    Permit();
    while (s_direct_lists != 0)
        Wait(s_list_sigmask);
    Forbid();
    s_list_waiter = 0;
    Permit();
    FreeSignal(sig);
    return TRUE;
}

/* The makers' and the delete's lock: five seconds at most, then refuse. A
 * plain task (Delay needs a process) waits as any wrapper does. Either way
 * direct glCallLists still running are waited for (WaitDirectList). */
static BOOL LockBounded(void)
{
    struct Task *me = FindTask(NULL);
    int n;

    if (me->tc_Node.ln_Type != NT_PROCESS) {
        ObtainSemaphore(&ctx_lock);
        return WaitDirectList(FALSE);
    }
    for (n = 0; n < 250; n++) {
        if (AttemptSemaphore(&ctx_lock))
            return WaitDirectList(TRUE);
        Delay(1);
    }
    dbg_puts("[minigl.library] the library lock is held for good (a program crashed in it?) -- refused");
    dbg_newline();
    return FALSE;
}

/* Under the lock. A full list reuses a forgotten context's entry (it can then
 * no longer be deleted: it leaks, as it would have anyway). */
static BOOL Record(GLcontext c, struct Task *me)
{
    int k = RecFind((GLcontext)0), j;

    if (k < 0)
        for (j = 0; j < CONTEXTS && k < 0; j++)
            if (!rec_live[j])
                k = j;
    if (k < 0)
        return FALSE;
    Forbid();
    s_left[k] = (GLcontext)0;            /* a new context is never one FreeLeft was given */
    rec_ctx[k] = c;
    rec_owner[k] = me;
    rec_live[k] = TRUE;
    s_ncontexts++;
    if (s_ncontexts == 1 && !s_multi)
        mini_CurrentContext = c;         /* the one context: GLU and GLUT read it */
    Permit();
    return TRUE;
}

/* Under Forbid: no slot, no cache entry and no shared pointer keeps c. */
static void Drop(GLcontext c)
{
    ULONG i;
    int n;

    if (mini_CurrentContext == c)
        mini_CurrentContext = (GLcontext)0;
    if (s_glut_ctx == c)
        s_glut_ctx = (GLcontext)0;
    for (i = 0; i < OPENERS; i++)
        if (slot_ctx[i] == c)
            slot_ctx[i] = (GLcontext)0;
    for (n = 0; n < TASKCACHE; n++)
        if (cache_ctx[n] == c) {
            cache_task[n] = 0;
            cache_ctx[n] = (GLcontext)0;
        }
}

/* Under the lock, after the backend deleted rec_ctx[k]: gone for good. */
static void Unrecord(int k)
{
    GLcontext c = rec_ctx[k];

    Forbid();
    if (s_running == c)
        s_running = (GLcontext)0;        /* its state went with it */
    Drop(c);
    if (rec_live[k] && s_ncontexts > 0)
        s_ncontexts--;
    rec_ctx[k] = (GLcontext)0;
    rec_owner[k] = 0;
    rec_live[k] = FALSE;
    s_left[k] = (GLcontext)0;            /* gone: a later context at the same address is not it */
    Retable();
    Permit();
}

/* Under Forbid (LibClose): rec_ctx[k]'s task has gone. Not live any more, so
 * no call runs on it; the other tables' slots that hold it keep it (they go
 * wrapped at the caller's Retable), so its program's own mglDeleteContext --
 * from another task -- can still free it. The backend's state is left alone (if
 * it was running, the next switch saves it into the context, which stays
 * allocated). */
static void Forget(int k)
{
    GLcontext c = rec_ctx[k];
    int n;

    if (!rec_live[k])
        return;
    rec_live[k] = FALSE;
    if (s_ncontexts > 0)
        s_ncontexts--;
    if (mini_CurrentContext == c)
        mini_CurrentContext = (GLcontext)0;
    if (s_glut_ctx == c)
        s_glut_ctx = (GLcontext)0;
    for (n = 0; n < TASKCACHE; n++)
        if (cache_ctx[n] == c) {
            cache_task[n] = 0;
            cache_ctx[n] = (GLcontext)0;
        }
}

/* Under the lock, before a context is made. A SECOND live context switches
 * every table to the wrapped form; the task of the first one may be in the
 * middle of a direct call, so the maker waits until that task has come
 * through a wrapper (it blocks there on the lock this task holds), half a
 * second at most. Then the running context's state is saved and the
 * backend's globals left empty for the new one: the backend's create works
 * on them. */
static void BeforeMake(struct Task *me)
{
    int k, n;

    if (s_ncontexts > 0 && !s_multi) {
        k = RecFind(OneLive());
        GoMulti();
        if (k >= 0 && rec_owner[k] != me && me->tc_Node.ln_Type == NT_PROCESS) {
            s_wait_task = rec_owner[k];
            for (n = 0; n < 25 && s_wait_task != 0; n++)
                Delay(1);
            s_wait_task = 0;
        }
    }
    if (s_running != (GLcontext)0) {
        mglv3d_ContextSwitch(s_running, (GLcontext)0);
        s_running = (GLcontext)0;
    }
}

/* Under the lock, after a create: the new context is the running one (the
 * backend's globals hold its fresh state) and its maker's table holds it. */
static void AfterMake(GLcontext c, struct Task *me)
{
    ULONG i;

    if (s_running == (GLcontext)0)
        s_running = c;
    Forbid();
    i = TaskSlot(me);
    if (i < OPENERS && table[i] != 0)
        slot_ctx[i] = c;
    s_retable_due = TRUE;                /* the inline stores it in its program's table */
    Retable();
    Permit();
}

extern void *MGLCreateContext(int offx, int offy, int w, int h);
extern void *MGLCreateContextFromID(GLint ID, GLint *w, GLint *h);
extern void *MGLCreateContextFromWindow(struct Window *window);
extern void *MGLCreateContextFromBitMap(struct BitMap *bitmap);
extern void MGLDeleteContext(GLcontext context);
extern int GLUTCreateWindow(const char *title);
extern int GLUTEnterGameMode(void);
extern void GLUTLeaveGameMode(void);
extern void GLUTMainLoop(void);

/* The makers: a new context is recorded as the caller's. A full record list,
 * a live GLUT context or a lock held for good refuses the create (NULL). */
#define MAKE(call)                                        \
    struct Task *me = FindTask(NULL);                     \
    void *c = 0;                                          \
    if (!LockBounded())                                   \
        return 0;                                         \
    if (s_glut_ctx == (GLcontext)0) {                     \
        BeforeMake(me);                                   \
        c = call;                                         \
        if (c && Record((GLcontext)c, me))                \
            AfterMake((GLcontext)c, me);                  \
        else if (c) {                                     \
            MGLDeleteContext((GLcontext)c);               \
            c = 0;                                        \
        }                                                 \
        SingleIfOne();                                    \
    }                                                     \
    ReleaseSemaphore(&ctx_lock);                          \
    return c

void *Shell_MGLCreateContext(int offx, int offy, int w, int h)
{
    MAKE(MGLCreateContext(offx, offy, w, h));
}

void *Shell_MGLCreateContextFromID(GLint ID, GLint *w, GLint *h)
{
    MAKE(MGLCreateContextFromID(ID, w, h));
}

void *Shell_MGLCreateContextFromWindow(struct Window *window)
{
    MAKE(MGLCreateContextFromWindow(window));
}

void *Shell_MGLCreateContextFromBitMap(struct BitMap *bitmap)
{
    MAKE(MGLCreateContextFromBitMap(bitmap));
}

/* Under the lock: rec_ctx[k], live or forgotten, is deleted as the running
 * one. single: back to the direct table afterwards if one context is left
 * (FreeLeft does that once, after all of its deletes). */
static void DeleteRecorded(int k, BOOL single)
{
    GLcontext context = rec_ctx[k];

    /* A forgotten context while one live context runs DIRECT: wrap first
     * (and wait for that program to leave its direct call), so the switch
     * below does not change the state under it. */
    if (!rec_live[k] && s_ncontexts > 0 && !s_multi)
        BeforeMake(FindTask(NULL));
    if (context != s_running) {
        mglv3d_ContextSwitch(s_running, context);
        s_running = context;
    }
    mini_CurrentContext = context;
    MGLDeleteContext(context);
    Unrecord(k);
    if (single)
        SingleIfOne();
}

/* A recorded context, live or forgotten, is deleted as the running one; any
 * other pointer is no context and is left alone. */
void Shell_MGLDeleteContext(GLcontext context)
{
    int k;

    if (context == (GLcontext)0 || !LockBounded())
        return;
    k = RecFind(context);
    if (k >= 0 && !rec_live[k] && s_glut_ctx != (GLcontext)0)
        k = -1;                          /* GLUT's teardown runs outside the lock: leave it be (it leaks) */
    if (k >= 0)
        DeleteRecorded(k, TRUE);
    ReleaseSemaphore(&ctx_lock);
}

/* LibClose at the library's last close, OUTSIDE Forbid (the open count held
 * up, see there): the contexts still recorded are deleted -- one forgotten at
 * its task's last close, or one made by a task that never opened the library
 * itself (a subtask through its program's table). Nobody can draw with them
 * any more, and each kept its display: a fullscreen one its screen, in front
 * of Workbench with a blank pointer, until a reboot. They leak, as before,
 * while a GLUT context lives (its teardown runs outside the lock) or when the
 * lock cannot be had (a program crashed in it; a plain task, which cannot
 * wait for it, only tries once -- and gives up as well while a direct
 * glCallList runs, which a crashed list would make for ever). A process
 * waits five seconds for either (LockBounded). A maker that still draws after its program
 * closed the library is not waited for: its code goes with its program, and a
 * test of the maker's Task pointer cannot tell -- the next process takes a
 * dead one's address at once (measured: the launcher's next command), so it
 * would keep exactly the contexts this is for.
 * A dead maker's fullscreen context may still have a flip in flight, whose
 * reply goes to the maker's port, and the delete waits for it there: three
 * ticks first, so that the reply is in. The live ones go first: a forgotten
 * one then waits for no live one's maker to leave a direct call
 * (BeforeMake), and the direct table comes back once, at the end. */
static void FreeLeft(void)
{
    struct Task *me = FindTask(NULL);
    BOOL process = (BOOL)(me->tc_Node.ln_Type == NT_PROCESS);
    BOOL foreign = FALSE;
    int k, pass;

    if (process ? !LockBounded() : !AttemptSemaphore(&ctx_lock))
        return;
    if (!process && s_direct_lists != 0) {
        ReleaseSemaphore(&ctx_lock);
        return;
    }
    if (s_glut_ctx == (GLcontext)0) {
        for (k = 0; k < CONTEXTS; k++)
            if (s_left[k] != (GLcontext)0 && rec_ctx[k] == s_left[k] && rec_owner[k] != me)
                foreign = TRUE;
        if (foreign && process)
            Delay(3);
        for (pass = 0; pass < 2; pass++)
            for (k = 0; k < CONTEXTS; k++)
                if (s_left[k] != (GLcontext)0 && rec_ctx[k] == s_left[k]
                    && rec_live[k] == (BOOL)(pass == 0))
                    DeleteRecorded(k, FALSE);
        SingleIfOne();
    }
    ReleaseSemaphore(&ctx_lock);
}

/* Under Forbid, at the last close: the contexts recorded now are the ones
 * left -- a program that opens the library while FreeLeft waits for the lock
 * may make one of its own, and that one is not freed (Record and Unrecord
 * clear an entry that changes). FALSE: none. */
static BOOL TakeLeft(void)
{
    BOOL any = FALSE;
    int k;

    for (k = 0; k < CONTEXTS; k++) {
        s_left[k] = rec_ctx[k];
        if (rec_ctx[k] != (GLcontext)0)
            any = TRUE;
    }
    return any;
}

/* GLUT makes its context inside the backend and keeps it in the backend's
 * mini_CurrentContext; its inline does not store it in the table, so the
 * shell does. Only with no other context alive (see above). */
static int GlutMade(int r, GLcontext before, struct Task *me)
{
    GLcontext c = mini_CurrentContext;

    if (r && c != (GLcontext)0 && c != before && Record(c, me)) {
        s_glut_ctx = c;
        AfterMake(c, me);
    }
    return r;
}

int Shell_GLUTCreateWindow(const char *title)
{
    struct Task *me = FindTask(NULL);
    GLcontext before;
    int r = 0;

    if (!LockBounded())
        return 0;
    before = mini_CurrentContext;
    if (s_ncontexts == 0) {
        BeforeMake(me);
        r = GlutMade(GLUTCreateWindow(title), before, me);
    }
    ReleaseSemaphore(&ctx_lock);
    return r;
}

int Shell_GLUTEnterGameMode(void)
{
    struct Task *me = FindTask(NULL);
    GLcontext before;
    int r = 0;

    if (!LockBounded())
        return 0;
    before = mini_CurrentContext;
    if (s_ncontexts == 0) {
        BeforeMake(me);
        r = GlutMade(GLUTEnterGameMode(), before, me);
    }
    ReleaseSemaphore(&ctx_lock);
    return r;
}

/* After a GLUT call that may have deleted the GLUT context inside the backend
 * (its teardown deletes it and clears mini_CurrentContext). The GLUT context
 * is the only one alive, so the shared pointer is reliable here. */
static void GlutGoneIfCleared(void)
{
    int k;

    ObtainSemaphore(&ctx_lock);
    if (s_glut_ctx != (GLcontext)0 && mini_CurrentContext != s_glut_ctx) {
        k = RecFind(s_glut_ctx);
        if (k >= 0)
            Unrecord(k);
        s_glut_ctx = (GLcontext)0;
    }
    ReleaseSemaphore(&ctx_lock);
}

void Shell_GLUTLeaveGameMode(void)
{
    GLUTLeaveGameMode();
    GlutGoneIfCleared();
}

/* Not under the lock: the main loop is the whole program, and it runs alone.
 * Only the GLUT context's own program runs it: GLUT's state is the library's,
 * so a second GLUT program -- its glutInit skipped, its window refused --
 * would otherwise pass GLUT's "is there a window" test on the first one's
 * state and run the first program's loop in its own task. */
void Shell_GLUTMainLoop(void)
{
    BOOL mine;

    Forbid();
    mine = (BOOL)(s_glut_ctx != (GLcontext)0 && TaskContext() == s_glut_ctx);
    Permit();
    if (!mine)
        return;
    GLUTMainLoop();
    GlutGoneIfCleared();
}

/* LibClose, under Forbid: the task's last close. Its contexts are forgotten
 * and its table goes back to the wrapped form with an empty slot (stray calls
 * through it are then skipped); the table itself is kept for the next opener
 * and freed at expunge. The backend's state is not touched here, so the
 * switch back to the direct table is left to the next locked call. */
static void ForgetTask(struct Task *me, ULONG i)
{
    int k, n;

    for (k = 0; k < CONTEXTS; k++)
        if (rec_ctx[k] != (GLcontext)0 && rec_owner[k] == me)
            Forget(k);
    for (n = 0; n < TASKCACHE; n++)
        if (cache_task[n] == me) {
            cache_task[n] = 0;
            cache_ctx[n] = (GLcontext)0;
        }
    if (i < OPENERS && table[i] != 0)
        slot_ctx[i] = (GLcontext)0;
    Retable();                           /* no table stays direct on a forgotten context */
    if (s_multi && s_ncontexts <= 1)
        s_single_due = TRUE;
}

/* The calling task's own table, wrapped with an empty slot until a create
 * puts a context in it; NULL for a task beyond OPENERS or without memory for
 * one (MiniGLOpen then fails cleanly). */
static const MGLDispatchTable *LibGetDispatchTable(void)
{
    struct Task *me = FindTask(NULL);
    MGLDispatchTable *t = 0;
    ULONG i;

    Forbid();
    i = TaskSlot(me);
    if (i < OPENERS) {
        t = table[i];
        if (t == 0) {
            t = (MGLDispatchTable *)AllocVec(sizeof(MGLDispatchTable), MEMF_ANY);
            if (t != 0) {
                CopyMem((APTR)&s_wrapped, (APTR)t, sizeof(MGLDispatchTable));
                slot_ctx[i] = (GLcontext)0;
                t->currentContext = &slot_ctx[i];
                direct[i] = FALSE;
                table[i] = t;
            }
        }
    }
    Permit();
    return t;
}
#else
/*
 * WHOSE THE ONE CONTEXT IS (the classic build). The library has one current
 * context for every client: the dispatch table's currentContext points at the
 * backend's global mini_CurrentContext, and LibClose clears it only when
 * nobody has the library open any more.
 */
static GLcontext ctx_made = (GLcontext)0;
static struct Task *ctx_owner = 0;

#define OPENERS 32
static struct Task *opener[OPENERS];
static UWORD opens[OPENERS];

static const MGLDispatchTable *LibGetDispatchTable(void)
{
    return &MiniGLDispatchTable;
}
#endif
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
    InitSemaphore(&ctx_lock);
    /* LibOpen runs MGLInit once and LibExpunge MGLTerm: nothing inside the
     * backend may terminate for the library (GLUT's teardown, glut.c). */
    {
        extern GLboolean mglv3d_SharedLibrary;

        mglv3d_SharedLibrary = GL_TRUE;
    }
    /* The wrapped table; the makers, the delete and GLUT's window and
     * game-mode makers are the shell's own (MiniGLDispatchTable's), which
     * lock for themselves. The direct form is MiniGLDispatchTable itself. */
    CopyMem((APTR)&MiniGLDispatchTable, (APTR)&s_wrapped, sizeof(MGLDispatchTable));
    Sh_FillWrapped(&s_wrapped);
    s_wrapped.MGLCreateContext           = MiniGLDispatchTable.MGLCreateContext;
    s_wrapped.MGLCreateContextFromID     = MiniGLDispatchTable.MGLCreateContextFromID;
    s_wrapped.MGLCreateContextFromWindow = MiniGLDispatchTable.MGLCreateContextFromWindow;
    s_wrapped.MGLCreateContextFromBitMap = MiniGLDispatchTable.MGLCreateContextFromBitMap;
    s_wrapped.MGLDeleteContext           = MiniGLDispatchTable.MGLDeleteContext;
    s_wrapped.GLUTCreateWindow           = MiniGLDispatchTable.GLUTCreateWindow;
    s_wrapped.GLUTEnterGameMode          = MiniGLDispatchTable.GLUTEnterGameMode;
    mglv3d_LoopGuard = Sh_LoopGuard;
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

#ifdef PISTORM3D
    dbg_puts("[minigl.library] context mode: a table per task, wrapped unless it holds the one context");
#else
    dbg_puts("[minigl.library] context mode: global-direct");
#endif
    dbg_newline();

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

    /* Per-task opens (LibOpen and LibClose run under Forbid). A task beyond
     * the table is not counted, so its first close counts as its last. */
    {
        struct Task *me = FindTask(NULL);
        ULONG i, free_slot = OPENERS;

        for (i = 0; i < OPENERS; i++) {
            if (opener[i] == me)
                break;
            if (opener[i] == 0 && free_slot == OPENERS)
                free_slot = i;
        }
        if (i == OPENERS)
            i = free_slot;
        if (i < OPENERS) {
#ifdef PISTORM3D
            if (opener[i] != me) {       /* a new task here (maybe at a dead one's address) */
                int n;

                for (n = 0; n < TASKCACHE; n++)
                    if (cache_task[n] == me) {
                        cache_task[n] = 0;
                        cache_ctx[n] = (GLcontext)0;
                    }
            }
#endif
            opener[i] = me;
            opens[i]++;
        }
    }

    base->lib.lib_OpenCnt++;
    base->lib.lib_Flags &= (UBYTE)~LIBF_DELEXP;

    return base;
}

static BPTR LibClose(
    MINIGL_REGARG("a6", struct MiniGLLibrary *, base))
{
    BPTR seg = 0;

    struct Task *me = FindTask(NULL);
    BOOL last = TRUE;
    ULONG i;

    if (base->lib.lib_OpenCnt)
        base->lib.lib_OpenCnt--;

    for (i = 0; i < OPENERS; i++) {
        if (opener[i] == me) {
            if (opens[i] > 1) {
                opens[i]--;
                last = FALSE;
            } else {
                opens[i] = 0;
                opener[i] = 0;
            }
            break;
        }
    }

#ifdef PISTORM3D
    /* The task's last close forgets its contexts and empties its table (see
     * "SEVERAL PROGRAMS AT ONCE"); any other close, a library probe's
     * included, leaves the running programs alone. With nobody left nothing
     * is live any more. */
    if (last)
        ForgetTask(me, i);
    /* The library's last close: what is left is deleted (TakeLeft, FreeLeft).
     * The delete waits (the GPU, CloseScreen), so it runs outside Forbid,
     * with the open count held up meanwhile: an expunge (a low-memory one,
     * from any task) only marks the library, and no other task's close is
     * the last one. A program that opens the library in between keeps its
     * own contexts, and its open skips the forgetting below. */
    /* Only inside exec's own Forbid (TDNestCnt 0, interrupts on): a caller
     * that holds Forbid itself -- another library's expunge in a low-memory
     * handler, say -- must not have it broken, and then they leak as before.
     * A second last close while one is deleting (a program that closes the
     * library twice) neither deletes nor forgets nor expunges: the first one
     * does all of that when it is done. */
    if (base->lib.lib_OpenCnt == 0 && !s_freeing
        && SysBase->TDNestCnt == 0 && SysBase->IDNestCnt < 0 && TakeLeft()) {
        s_freeing = TRUE;
        base->lib.lib_OpenCnt++;
        Permit();
        FreeLeft();
        Forbid();
        if (base->lib.lib_OpenCnt)
            base->lib.lib_OpenCnt--;
        s_freeing = FALSE;
    }
    if (base->lib.lib_OpenCnt == 0 && !s_freeing) {
        int k;

        for (k = 0; k < CONTEXTS; k++)
            if (rec_ctx[k] != (GLcontext)0)
                Forget(k);
        mini_CurrentContext = (GLcontext)0;
        s_multi = FALSE;
        s_single_due = FALSE;
        Retable();
    }
#else
    /* Single-current-context library: do not retain a stale backend
     * context once nobody has the library open. */
    if ((last && ctx_owner == me) || base->lib.lib_OpenCnt == 0) {
        mini_CurrentContext = (GLcontext)0;
        ctx_made = (GLcontext)0;
        ctx_owner = 0;
    }
#endif

    if (!base->lib.lib_OpenCnt && !s_freeing &&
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

    if (base->lib.lib_OpenCnt || s_freeing) {
        base->lib.lib_Flags |= LIBF_DELEXP;
        return 0;
    }

    seg = base->segList;

    Remove((struct Node *)base);

    mini_CurrentContext = (GLcontext)0;

#ifdef PISTORM3D
    {
        ULONG i;

        for (i = 0; i < OPENERS; i++)
            if (table[i] != 0) {
                FreeVec(table[i]);
                table[i] = 0;
            }
    }
#endif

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