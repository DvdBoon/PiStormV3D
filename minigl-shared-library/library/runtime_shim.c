/* Minimal freestanding runtime for minigl.library.
 *
 * PiStorm3D's current libmgl.a was built as application code and therefore
 * references a small libc surface. Pulling a normal program C runtime into a
 * resident Amiga library also pulls startup/exit state, which is incorrect.
 * These implementations cover rendering-critical allocation and memory
 * operations. Console/file stdio is deliberately reduced; rebuild libmgl.a
 * without debug stdio later for a production release.
 */
#include <exec/types.h>
#include <exec/memory.h>
#include <proto/exec.h>
#include <dos/dos.h>
#include <proto/dos.h>
#include <stdarg.h>
#include <stddef.h>
#include "debug_output.h"

extern struct DosLibrary *DOSBase;

struct MiniGLAllocHeader
{
    ULONG total;
};

typedef void FILE;

#if 1
char *strncpy(char *dest, const char *src, size_t n)
{
    char *result = dest;

    while (n != 0 && *src != '\0')
    {
        *dest++ = *src++;
        --n;
    }

    while (n != 0)
    {
        *dest++ = '\0';
        --n;
    }

    return result;
}
#endif

void *malloc(size_t size)
{
    struct MiniGLAllocHeader *h;
    ULONG total;
    if (!size) size = 1;
    if (size > 0x7ffffff0UL) return 0;
    total = (ULONG)size + (ULONG)sizeof(*h);
    h = (struct MiniGLAllocHeader *)AllocMem(total, MEMF_PUBLIC);
    if (!h) return 0;
    h->total = total;
    return (void *)(h + 1);
}

void free(void *ptr)
{
    struct MiniGLAllocHeader *h;
    if (!ptr) return;
    h = ((struct MiniGLAllocHeader *)ptr) - 1;
    FreeMem(h, h->total);
}

void *calloc(size_t count, size_t size)
{
    size_t total;
    void *p;
    if (count && size > ((size_t)-1) / count) return 0;
    total = count * size;
    p = malloc(total);
    if (p) {
        unsigned char *d = (unsigned char *)p;
        size_t i;
        for (i = 0; i < total; ++i) d[i] = 0;
    }
    return p;
}

void *memcpy(void *dst, const void *src, size_t n)
{
    unsigned char *d = (unsigned char *)dst;
    const unsigned char *s = (const unsigned char *)src;
    while (n--) *d++ = *s++;
    return dst;
}

void *memmove(void *dst, const void *src, size_t n)
{
    unsigned char *d = (unsigned char *)dst;
    const unsigned char *s = (const unsigned char *)src;
    if (d < s) while (n--) *d++ = *s++;
    else if (d > s) { d += n; s += n; while (n--) *--d = *--s; }
    return dst;
}

void *memset(void *dst, int value, size_t n)
{
    unsigned char *d = (unsigned char *)dst;
    while (n--) *d++ = (unsigned char)value;
    return dst;
}

/*
 * NO CONSOLE STDIO AT ALL. There is deliberately no printf, fprintf, puts,
 * putchar or vsprintf here any more, and the driver references none.
 *
 * A reduced printf was the wrong shape twice over: it wrote to the CALLING
 * PROCESS's console, which a resident library has no business doing unbidden
 * and which a fullscreen game covers anyway, and it discarded its arguments,
 * so every caller's "%s" and "%ld" printed literally. The driver's own
 * diagnostics go through E() and D() instead -- kprintf, which formats
 * properly through RawDoFmt -- so the surface these replaced is gone rather
 * than reimplemented.
 *
 * If a link ever fails for one of those five names, the fix is to convert that
 * call site to E() or D(), NOT to put a stub back.
 */

/* REAL FILES, on dos.library. A FILE * here IS the BPTR Open() returned --
 * there is no buffering and no FILE struct, and nothing in the driver needs
 * either. These three must do real work: MGLWriteShotPPM checks fopen for NULL
 * and returns quietly, so a stub that always failed made every library
 * client's mglWriteShotPPM a silent no-op while the static builds, which have
 * clib2, wrote their screenshots normally. */
FILE *fopen(const char *name, const char *mode)
{
    LONG dosmode = MODE_NEWFILE;

    if (!DOSBase || !name) return 0;

    /* Only the driver calls this, and only to write, but honour a read mode
     * rather than silently truncate a file someone meant to open. */
    if (mode && (mode[0] == 'r')) dosmode = MODE_OLDFILE;

    return (FILE *)Open((STRPTR)name, dosmode);
}

int fclose(FILE *stream)
{
    if (!DOSBase || !stream) return -1;
    Close((BPTR)stream);
    return 0;
}

size_t fwrite(const void *ptr, size_t size, size_t count, FILE *stream)
{
    LONG total;

    if (!DOSBase || !stream || !ptr || !size || !count) return 0;

    total = (LONG)((ULONG)size * (ULONG)count);
    if (total <= 0) return 0;

    /* Whole items only, as fwrite is defined: a short Write means the caller
     * got fewer than it asked for, and the driver treats that as failure. */
    if (Write((BPTR)stream, (APTR)ptr, total) != total) return 0;

    return count;
}

/* ==========================================================================
 * ADDED 2026-09-27 for 28.0, when display lists and GLUT moved into the driver
 * and brought four CRT calls with them into a -nostdlib -nodefaultlibs library.
 * ========================================================================== */

/* dlist.c grows its list array with this. malloc/free/memcpy above are all it
 * needs; the header carries the block's total so the old size is recoverable. */
void *realloc(void *ptr, size_t size)
{
    struct MiniGLAllocHeader *h;
    void  *nu;
    size_t old;

    if (!ptr)  return malloc(size);
    if (!size) { free(ptr); return 0; }

    h   = ((struct MiniGLAllocHeader *)ptr) - 1;
    old = (size_t)h->total - sizeof(*h);
    if (size <= old) return ptr;          /* shrinking in place is allowed */

    nu = malloc(size);
    if (!nu) return 0;                    /* the original survives, as C requires */
    memcpy(nu, ptr, old);
    free(ptr);
    return nu;
}

/*
 * GLUT's game-mode string parser wants this. Hand-rolled rather than pulled from
 * a CRT for the same reason atoi is avoided in shared code here: the library
 * ones drag in locale tables. Base 10 only, which is all the caller passes.
 */
long strtol(const char *nptr, char **endptr, int base)
{
    const char *p = nptr;
    long        v = 0;
    int         neg = 0;

    (void)base;
    while (*p == ' ' || *p == '\t') p++;
    if (*p == '-') { neg = 1; p++; }
    else if (*p == '+') p++;

    while (*p >= '0' && *p <= '9')
    {
        v = v * 10 + (*p - '0');
        p++;
    }
    if (endptr) *endptr = (char *)p;
    return neg ? -v : v;
}

/*
 * atexit and exit, and BOTH ARE COMPROMISED IN A LIBRARY. Read this before
 * relying on either.
 *
 * A shared library has no CRT of its own and cannot reach the application's, so
 * a handler registered here is NOT registered with whatever will actually tear
 * the program down, and exit() cannot terminate the host process at all.
 *
 * What this means in practice, stated rather than hidden:
 *
 *   - An application that lets GLUTMainLoop RETURN is fully cleaned up. That
 *     path does not depend on atexit: GLUTMainLoop calls the cleanup itself on
 *     the way out (see gl/src/glut.c), which is why its own comment says a
 *     well-behaved application needs no atexit.
 *
 *   - An application that calls exit() from a keyboard callback -- normal GLUT
 *     style, and what glxsglut does -- is only cleaned up in the STATIC ARCHIVE
 *     build, where the application's own atexit is the one that runs. Against
 *     the library it would leave the screen open.
 *
 * So the handler is kept and run from exit() below, which covers an exit() call
 * that reaches THIS shim, and the honest gap is an application whose own CRT
 * exit runs instead. A library build of a GLUT application should return from
 * GLUTMainLoop rather than call exit.
 */
static void (*s_atexit_handler)(void);

int atexit(void (*func)(void))
{
    s_atexit_handler = func;
    return 0;
}

void exit(int code)
{
    (void)code;
    if (s_atexit_handler)
    {
        void (*h)(void) = s_atexit_handler;
        s_atexit_handler = 0;
        h();
    }
    /* Nothing else is possible: there is no process to end from here. The caller
     * expected never to come back, so returning is wrong too -- but it is the
     * only option, and the cleanup above has at least released the display. */
}
