#ifndef MINIGL_TEXTURE_PARAMETER_H
#define MINIGL_TEXTURE_PARAMETER_H

#include <stdint.h>
#include <mgl/gl.h>

static void Dispatch_GLTexParameterf(GLcontext context, GLenum target, GLenum pname, GLfloat param)
{
    /* The supported parameters take enum values. Check the IEEE binary32
     * representation before casting: -ffast-math on the classic build
     * makes a floating-point NaN check unreliable. Allow -2^31 but not +2^31. */
    const union { GLfloat value; uint32_t bits; } raw = { param };
    if ((raw.bits & 0x7fffffffU) >= 0x4f000000U && raw.bits != 0xcf000000U) {
        GLFlagError(context, 1, GL_INVALID_ENUM);
        return;
    }
    GLTexParameteri(context, target, pname, (GLint)param);
}

#endif
