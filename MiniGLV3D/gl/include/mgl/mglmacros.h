/*
(C) 2025-2026 Dennis van der Boon

This header defines nothing. It exists so that files including it after
gl.h compile; gl.h already defines glBegin, glEnd, the glColor, glVertex
and glTexCoord families, glMultiTexCoordARB, glEnableClientState,
glDisableClientState, glArrayElement and glPointSize as macros forwarding
to the real GL functions (glBegin -> GLBegin, glVertex3fv -> GLVertex3fv
and so on), and those definitions stay in force.
*/

#ifndef MGL_MACROS_H
#define MGL_MACROS_H

#endif
