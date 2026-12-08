#include <stddef.h>
#include <libraries/minigl_dispatch.h>

/* The released ABI uses 32-bit fields and pointers. Slot numbers are 1-based. */
#define CHECK_SLOT(member, slot) \
    _Static_assert(offsetof(MGLDispatchTable, member) == 20 + 4 * ((slot) - 1), #member)

_Static_assert(MINIGL_DISPATCH_ABI_VERSION == 5, "ABI 5 clients must still open the library");
CHECK_SLOT(GLActiveTextureARB, 1);
CHECK_SLOT(GLGenBuffers, 206);
CHECK_SLOT(GLUnmapBuffer, 214);
CHECK_SLOT(GLTexParameterf, 215);
CHECK_SLOT(GLIsRenderbuffer, 216);
CHECK_SLOT(GLGenerateMipmap, 232);
CHECK_SLOT(GLTexParameterfv, 233);
CHECK_SLOT(GLTexParameteriv, 234);
CHECK_SLOT(GLGetTexParameterfv, 235);
CHECK_SLOT(GLGetTexParameteriv, 236);
_Static_assert(sizeof(MGLDispatchTable) == 964, "236 dispatch slots");
