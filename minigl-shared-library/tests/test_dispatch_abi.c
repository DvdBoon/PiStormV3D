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
CHECK_SLOT(GLWeightbvARB, 237);
CHECK_SLOT(GLWeightsvARB, 238);
CHECK_SLOT(GLWeightivARB, 239);
CHECK_SLOT(GLWeightfvARB, 240);
CHECK_SLOT(GLWeightdvARB, 241);
CHECK_SLOT(GLWeightubvARB, 242);
CHECK_SLOT(GLWeightusvARB, 243);
CHECK_SLOT(GLWeightuivARB, 244);
CHECK_SLOT(GLWeightPointerARB, 245);
CHECK_SLOT(GLVertexBlendARB, 246);
CHECK_SLOT(GLCurrentPaletteMatrixARB, 247);
CHECK_SLOT(GLMatrixIndexubvARB, 248);
CHECK_SLOT(GLMatrixIndexusvARB, 249);
CHECK_SLOT(GLMatrixIndexuivARB, 250);
CHECK_SLOT(GLMatrixIndexPointerARB, 251);
CHECK_SLOT(GLStencilFunc, 252);
CHECK_SLOT(GLStencilOp, 253);
CHECK_SLOT(GLStencilMask, 254);
CHECK_SLOT(GLClearStencil, 255);
CHECK_SLOT(GLAccum, 256);
CHECK_SLOT(GLClearAccum, 257);
CHECK_SLOT(GLDrawRangeElements, 258);
CHECK_SLOT(GLColorSubTable, 259);
CHECK_SLOT(GLGetColorTable, 260);
CHECK_SLOT(GLGetColorTableParameteriv, 261);
CHECK_SLOT(GLGetColorTableParameterfv, 262);
CHECK_SLOT(GLRasterPos4f, 263);
CHECK_SLOT(GLDrawPixels, 264);
CHECK_SLOT(GLBitmap, 265);
CHECK_SLOT(GLPixelZoom, 266);
CHECK_SLOT(GLCompressedTexImage2D, 267);
CHECK_SLOT(GLCompressedTexSubImage2D, 268);
CHECK_SLOT(GLTexImage3D, 269);
CHECK_SLOT(GLTexSubImage3D, 270);
CHECK_SLOT(GLClipPlane, 271);
CHECK_SLOT(GLGetClipPlane, 272);
CHECK_SLOT(GLLogicOp, 273);
CHECK_SLOT(GLPolygonStipple, 274);
CHECK_SLOT(GLGetPolygonStipple, 275);
_Static_assert(sizeof(MGLDispatchTable) == 1120, "275 dispatch slots");
