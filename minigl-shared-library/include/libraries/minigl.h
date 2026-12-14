#ifndef LIBRARIES_MINIGL_H
#define LIBRARIES_MINIGL_H
#include <exec/libraries.h>

#ifdef __cplusplus
extern "C"
{
#endif

#define MINIGLNAME "minigl.library"

/*
 * The minimum library version a client accepts, passed to OpenLibrary: a
 * library below 31 is refused there.
 *
 * The MGLDispatchTable of <libraries/minigl_dispatch.h> has 275 slots.
 * MiniGLOpen (minigl_open.c) refuses a library whose table is smaller or whose
 * dispatch ABI is not 5, so a client built against it needs a library with all
 * 275 slots.
 *
 * A client can define MINIGL_VERSION on its compile line.
 */
#ifndef MINIGL_VERSION
#define MINIGL_VERSION 31
#endif

/*
 * Inside the extern "C" above because a C++ client resolves this against the
 * C-compiled minigl_base.o in the import lib; mangled, it would not link.
 * MiniGLOpen and MiniGLClose are NOT declared here -- <clib/minigl_protos.h>
 * already does, and <proto/minigl.h> is the umbrella that pulls in both.
 */
extern struct Library *MiniGLBase;

#ifdef __cplusplus
}
#endif

#endif
