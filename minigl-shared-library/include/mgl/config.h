
/*
 * (C) 1999 by Hyperion
 * All rights reserved
 *
 * This file is part of the MiniGL library project
 * See the file Licence.txt for more details
 *
 */

#ifndef __GLCONFIG_H
#define __GLCONFIG_H


/* This define enables clamping glColor functions
** (only the lazy programmer needs this overhead :))
*/

#define CLAMP_COLORS 1

/* NO USE_MGLAPI OR NO_MGLMACROS SWITCH HERE. This tree carries no inline
** alternative to gl.h's gl* macros and defines neither name as a
** configuration choice.
**
** USE_MGLAPI itself is load-bearing, but only as a suppression: <libraries/
** minigl_dispatch.h> defines it around its own includes so gl.h's gl* macro
** block is hidden and its dispatch wrappers define those names instead. The
** CLIENT copy of this header is kept in step with this file, copied over from
** it rather than maintained separately. See gl.h.
*/


// Stack sizes of the different matrix stacks

#define MODELVIEW_STACK_SIZE    40
#define PROJECTION_STACK_SIZE  5
/* GL 1.1 requires at least 2 for the texture matrix stack. */
#define TEXTURE_STACK_SIZE     10

// Define this to make mglLockMode available
#define AUTOMATIC_LOCKING_ENABLE 1

// Left undefined, gl.h declares MGLDebugLevel and the mglSetDebugLevel() macro
#define NLOGGING 1

// Define if you don't want debugging
#define GLNDEBUG 1

// Define if you don't want glGetError functionality. Left undefined:
// every check records its error for glGetError. Defining it silences
// the reports only -- each call site stops on its own.
// #define GL_NOERRORCHECK 1


#define NCGXDEBUG 1

// Bounds a clip polygon (MGLPolygon.verts), draw.c's color-batch slots and
// the chunk size of vertex-array draws (vertexarray.c, vertexelements.c)
#define MGL_MAXVERTS 1024

#endif





